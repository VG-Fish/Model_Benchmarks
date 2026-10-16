"""Fork-server sandbox that runs short SymPy/math snippets for the `python_sympy` MCP server.

Importing SymPy takes about 0.5 s, too slow to pay on every tool call. So this process (the
"zygote") imports SymPy once, then forks one child per request. Each child, before it runs the
snippet, applies its limits:
  * rlimits: CPU seconds, address space (+mem_mb over the zygote), no file writes (FSIZE=0),
    no new processes or threads (NPROC=0), no core dumps;
  * an audit hook that blocks sockets, subprocesses, exec/spawn/fork/kill, ctypes, file
    deletion/renaming and any open() for writing;
  * the snippet runs with a whitelisted set of builtins and imports, and the AST is checked for
    dunder names/attributes, so `().__class__.__subclasses__()` style escapes do not parse;
  * stdin/stdout are /dev/null; printed output is captured in memory and capped.
Every child starts from the same zygote state with fixed seeds and PYTHONHASHSEED=0, so the
same snippet returns the same text. Memory addresses in output are masked for the same reason.

Protocol (one JSON object per line):  request {"id", "code", "timeout_s", "mem_mb"} on stdin,
reply {"id", "ok", "output"} on stdout. The zygote prints {"ready": true} once warmed up.
The zygote must be started with a clean environment (see sympy_server.zygote_env).
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import re
import select
import signal
import sys
import time

MAX_OUTPUT = 4000
MAX_CODE = 8000
MAX_PARALLEL = 16
ALLOWED_MODULES = {"math", "cmath", "sympy", "mpmath", "fractions", "decimal", "statistics",
                   "itertools", "functools", "operator", "collections", "numbers", "numpy"}
SAFE_BUILTINS = [
    "abs", "all", "any", "bin", "bool", "chr", "complex", "dict", "divmod", "enumerate",
    "filter", "float", "format", "frozenset", "hash", "hex", "int", "isinstance", "issubclass",
    "iter", "len", "list", "map", "max", "min", "next", "oct", "ord", "pow", "print", "range",
    "repr", "reversed", "round", "set", "slice", "sorted", "str", "sum", "tuple", "zip",
    "ArithmeticError", "AssertionError", "Exception", "IndexError", "KeyError",
    "NotImplementedError", "OverflowError", "RuntimeError", "StopIteration", "TypeError",
    "ValueError", "ZeroDivisionError", "True", "False", "None",
]
BLOCKED_EVENT_PREFIXES = (
    "socket.", "subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.fork",
    "os.forkpty", "os.kill", "os.killpg", "os.remove", "os.unlink", "os.rename", "os.replace",
    "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.truncate", "os.symlink", "os.link",
    "os.putenv", "os.unsetenv", "os.setuid", "os.setgid", "shutil.", "ctypes.", "pty.",
    "urllib.", "http.", "ftplib.", "smtplib.", "webbrowser.", "sqlite3.", "mmap.",
    "sys.addaudithook", "sys.settrace", "sys.setprofile", "resource.setrlimit",
)
# Reading files and listing directories stay allowed: SymPy's lazy imports need both.
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_ADDR_RE = re.compile(r"0x[0-9a-fA-F]{6,}")


class SandboxViolation(Exception):
    pass


def _audit(event: str, args: tuple) -> None:
    if event.startswith(BLOCKED_EVENT_PREFIXES):
        raise SandboxViolation(f"blocked operation: {event}")
    if event == "open":
        mode, flags = (args[1] if len(args) > 1 else None), (args[2] if len(args) > 2 else 0)
        if (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags & _WRITE_FLAGS):
            raise SandboxViolation("blocked operation: writing files")


def _restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0 or name.split(".")[0] not in ALLOWED_MODULES:
        raise ImportError(f"import of '{name}' is not allowed; allowed: "
                          + ", ".join(sorted(ALLOWED_MODULES)))
    return __import__(name, globals, locals, fromlist, level)


def check_ast(tree: ast.AST) -> None:
    """Reject dunder access and imports outside the whitelist before anything runs."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise SandboxViolation(f"access to private attribute '{node.attr}' is not allowed")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise SandboxViolation(f"name '{node.id}' is not allowed")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for m in mods:
                if getattr(node, "level", 0) or m.split(".")[0] not in ALLOWED_MODULES:
                    raise SandboxViolation(f"import of '{m}' is not allowed; allowed: "
                                           + ", ".join(sorted(ALLOWED_MODULES)))
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await)):
            raise SandboxViolation(f"{type(node).__name__} is not allowed")


class _CappedIO(io.StringIO):
    def __init__(self, cap: int) -> None:
        super().__init__()
        self.cap, self.n, self.truncated = cap, 0, False

    def write(self, s: str) -> int:
        if self.n < self.cap:
            room = self.cap - self.n
            super().write(s[:room])
            if len(s) > room:
                self.truncated = True
        else:
            self.truncated = True
        self.n += len(s)
        return len(s)


def _clean(text: str) -> str:
    return _ADDR_RE.sub("0x?", text)


# ---- zygote state (built once, before any fork) ----
BASE_NS: dict = {}


def warm_up() -> None:
    import cmath
    import fractions
    import math

    import sympy
    BASE_NS.update({k: getattr(sympy, k) for k in sympy.__all__})
    BASE_NS.update(sympy=sympy, sp=sympy, math=math, cmath=cmath, Fraction=fractions.Fraction)
    with contextlib.suppress(Exception):
        import numpy
        BASE_NS.update(numpy=numpy, np=numpy)
    # Exercise common paths so lazy imports happen here, not in every child.
    x = sympy.Symbol("x")
    sympy.solve(x**2 - 2, x)
    sympy.simplify(sympy.sin(x) ** 2 + sympy.cos(x) ** 2)
    sympy.integrate(sympy.exp(-x), (x, 0, sympy.oo))
    sympy.N(sympy.pi, 15)
    str(sympy.Matrix([[1, 2], [3, 4]]).inv())
    sympy.sympify("x**2 + 1")
    with contextlib.suppress(Exception):
        sympy.laplace_transform(sympy.exp(-x), x, sympy.Symbol("s"))


def _seed() -> None:
    import random
    random.seed(0)
    with contextlib.suppress(Exception):
        import sympy.core.random as sr
        sr.seed(0)
    with contextlib.suppress(Exception):
        import numpy
        numpy.random.seed(0)


def _apply_limits(timeout_s: float, mem_mb: int) -> None:
    import resource
    cpu = max(1, int(timeout_s + 0.999))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
    vsz = _virtual_memory_bytes()
    lim = vsz + mem_mb * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))


def _virtual_memory_bytes() -> int:
    """Current address space, including the shared-library mappings on macOS."""
    if sys.platform != "darwin":
        with open("/proc/self/statm") as f:
            return int(f.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
    import ctypes

    class TaskInfo(ctypes.Structure):
        _fields_ = [("virtual_size", ctypes.c_uint64), ("resident_size", ctypes.c_uint64),
                    ("resident_size_max", ctypes.c_uint64), ("user_time", ctypes.c_int * 2),
                    ("system_time", ctypes.c_int * 2), ("policy", ctypes.c_int),
                    ("suspend_count", ctypes.c_int)]

    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    lib.mach_task_self.restype = ctypes.c_uint
    info = TaskInfo()
    count = ctypes.c_uint(ctypes.sizeof(info) // ctypes.sizeof(ctypes.c_int))
    if lib.task_info(lib.mach_task_self(), 20, ctypes.byref(info), ctypes.byref(count)) != 0:
        raise RuntimeError("cannot measure sandbox address space")
    return info.virtual_size


def run_snippet(code: str, timeout_s: float, mem_mb: int) -> dict:
    """Runs inside the forked child. Returns {"ok", "output"}."""
    out = _CappedIO(MAX_OUTPUT)
    try:
        if len(code) > MAX_CODE:
            raise SandboxViolation(f"code too long (limit {MAX_CODE} characters)")
        tree = ast.parse(code, filename="<snippet>", mode="exec")
        check_ast(tree)
        last = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last = ast.Expression(tree.body.pop().value)
        body = compile(tree, "<snippet>", "exec")
        tail = compile(last, "<snippet>", "eval") if last is not None else None
        import builtins
        bi = {k: getattr(builtins, k) for k in SAFE_BUILTINS if hasattr(builtins, k)}
        bi["__import__"] = _restricted_import
        ns = dict(BASE_NS)
        ns["__builtins__"] = bi
        ns["__name__"] = "__snippet__"
        _apply_limits(timeout_s, mem_mb)
        _seed()
        sys.addaudithook(_audit)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            exec(body, ns)
            if tail is not None:
                val = eval(tail, ns)
                if val is not None:
                    print(val)
        ok, err = True, ""
    except SandboxViolation as e:
        ok, err = False, f"SandboxError: {e}"
    except MemoryError:
        ok, err = False, f"MemoryError: memory limit ({mem_mb} MB) exceeded"
    except SyntaxError as e:
        ok, err = False, f"SyntaxError at line {e.lineno}: {e.msg}"
    except BaseException as e:  # noqa: BLE001 - every failure is reported to the model
        line = None
        tb = e.__traceback__
        while tb is not None:
            if tb.tb_frame.f_code.co_filename == "<snippet>":
                line = tb.tb_lineno
            tb = tb.tb_next
        where = f" (line {line})" if line else ""
        ok, err = False, f"{type(e).__name__}{where}: {e}"
    text = out.getvalue()
    if out.truncated:
        text += f"\n...[output truncated at {MAX_OUTPUT} characters]"
    if err:
        text = (text.rstrip("\n") + "\n" if text.strip() else "") + "Error: " + err
    return {"ok": ok, "output": _clean(text.rstrip("\n"))}


def _child(code: str, timeout_s: float, mem_mb: int, wfd: int) -> None:
    try:
        os.setsid()
        null = os.open(os.devnull, os.O_RDWR)
        os.dup2(null, 0)
        os.dup2(null, 1)
        res = run_snippet(code, timeout_s, mem_mb)
        data = json.dumps(res).encode()
    except BaseException as e:  # noqa: BLE001
        data = json.dumps({"ok": False, "output": f"Error: sandbox failure: {type(e).__name__}"}).encode()
    try:
        view = memoryview(data)
        while view:
            n = os.write(wfd, view)
            view = view[n:]
    finally:
        os._exit(0)


def _reply(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def serve() -> None:
    warm_up()
    _reply({"ready": True})
    stdin = sys.stdin.fileno()
    buf = b""
    kids: dict[int, dict] = {}  # read fd -> {pid, id, deadline, chunks, timeout_s}
    eof = False
    while not (eof and not kids):
        now = time.monotonic()
        wait = min((k["deadline"] for k in kids.values()), default=now + 3600) - now
        rlist = list(kids)
        if not eof and len(kids) < MAX_PARALLEL:
            rlist.append(stdin)
        ready, _, _ = select.select(rlist, [], [], max(0.0, wait))
        for fd in ready:
            if fd == stdin:
                chunk = os.read(stdin, 65536)
                if not chunk:
                    eof = True
                    continue
                buf += chunk
                while b"\n" in buf and len(kids) < MAX_PARALLEL:
                    line, buf = buf.split(b"\n", 1)
                    if line.strip():
                        _spawn(json.loads(line), kids)
                continue
            k = kids[fd]
            chunk = os.read(fd, 65536)
            if chunk:
                k["chunks"].append(chunk)
                continue
            os.close(fd)
            del kids[fd]
            _, status = os.waitpid(k["pid"], 0)
            _reply(_finish(k, status))
        # requests buffered while all slots were busy
        while b"\n" in buf and len(kids) < MAX_PARALLEL:
            line, buf = buf.split(b"\n", 1)
            if line.strip():
                _spawn(json.loads(line), kids)
        now = time.monotonic()
        for fd in [fd for fd, k in kids.items() if k["deadline"] <= now]:
            k = kids.pop(fd)
            _terminate_child(k["pid"])
            os.close(fd)
            _reply({"id": k["id"], "ok": False,
                    "output": f"Error: TimeoutError: the code ran longer than {k['timeout_s']:g} s"})


def _terminate_child(pid: int) -> int:
    """Reap a child that may already have exited when its wall-time deadline fires."""
    reaped, status = os.waitpid(pid, os.WNOHANG)
    if reaped:
        return status
    # A CPU-limit signal can kill the child between waitpid and killpg. macOS
    # returns EPERM for that dead process group; the individual PID is still ours.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)
    return os.waitpid(pid, 0)[1]


def _spawn(req: dict, kids: dict) -> None:
    timeout_s = float(req.get("timeout_s", 10))
    mem_mb = int(req.get("mem_mb", 1024))
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        _child(str(req.get("code", "")), timeout_s, mem_mb, w)
    os.close(w)
    kids[r] = {"pid": pid, "id": req.get("id"), "deadline": time.monotonic() + timeout_s,
               "chunks": [], "timeout_s": timeout_s}


def _finish(k: dict, status: int) -> dict:
    raw = b"".join(k["chunks"])
    if raw:
        try:
            res = json.loads(raw)
            return {"id": k["id"], "ok": bool(res["ok"]), "output": res["output"]}
        except (ValueError, KeyError):
            pass
    if os.WIFSIGNALED(status) and os.WTERMSIG(status) in (signal.SIGXCPU, signal.SIGKILL):
        msg = f"Error: TimeoutError: CPU time limit ({k['timeout_s']:g} s) exceeded"
    else:
        msg = "Error: the sandboxed process died without output (memory limit or crash)"
    return {"id": k["id"], "ok": False, "output": msg}


if __name__ == "__main__":
    serve()
