"""MCP server `python_sympy`: run a short SymPy/math snippet in a sandboxed child process.

One tool, `run_python`. Snippets run in children forked from a warm SymPy process
(sweep/tools/sandbox.py) with a time limit, a memory limit, no file writes, no network, no new
processes and a whitelist of imports. The same snippet always returns the same text.

Run as an MCP stdio server:  python -m sweep.tools.sympy_server
Env: SANDBOX_TIMEOUT_S (default 10), SANDBOX_MEM_MB (default 1024).
"""
from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import os
import sys
from pathlib import Path
from typing import Annotated

from pydantic import Field

SANDBOX = Path(__file__).with_name("sandbox.py")
TIMEOUT_S = float(os.environ.get("SANDBOX_TIMEOUT_S", "10"))
MEM_MB = int(os.environ.get("SANDBOX_MEM_MB", "1024"))

DESCRIPTION = (
    "Run a short Python 3 snippet for algebra and exact math with SymPy: solve equations, "
    "simplify, expand, factor, derivatives, integrals, limits, Laplace transforms, matrices, "
    "systems of equations. `from sympy import *` and `import math` are already done. "
    "Print what you need; if the last line is an expression, its value is printed. Returns "
    "the printed text. Use N(expr) or expr.evalf() for decimal numbers. Limits: "
    f"{TIMEOUT_S:g} s, no files, no network; only these imports work: math, cmath, sympy, "
    "fractions, decimal, statistics, itertools, functools, numpy. For plain arithmetic the "
    "calculate tool is simpler."
)
CODE_HELP = (
    "Python code, e.g. \"s = symbols('s'); H = 1/(s**2 + 2*s + 5); print(apart(H, s))\" or "
    "\"V = symbols('V'); print(solve(Eq((12 - V)/4.7e3, V/10e3 + V/22e3), V))\"."
)


def zygote_env() -> dict[str, str]:
    """A clean environment: fixed hash seed, single-threaded BLAS, no inherited secrets."""
    return {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "MPMATH_NOGMPY": "1",
    }


class Zygote:
    """Client side of sandbox.py's line protocol; many calls may be in flight at once."""

    def __init__(self) -> None:
        self.proc: asyncio.subprocess.Process | None = None
        self.pending: dict[int, asyncio.Future] = {}
        self.ids = itertools.count(1)
        self.lock = asyncio.Lock()
        self.reader: asyncio.Task | None = None

    async def start(self) -> None:
        async with self.lock:
            if self.proc is not None and self.proc.returncode is None:
                return
            self.proc = await asyncio.create_subprocess_exec(
                sys.executable, "-s", "-B", "-P", str(SANDBOX),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                env=zygote_env(), cwd="/", limit=1 << 22)
            line = await self.proc.stdout.readline()
            if not line or not json.loads(line).get("ready"):
                raise RuntimeError("sandbox zygote failed to start")
            self.reader = asyncio.create_task(self._read(self.proc))

    async def _read(self, proc: asyncio.subprocess.Process) -> None:
        while True:
            line = await proc.stdout.readline()
            if not line:
                break
            msg = json.loads(line)
            fut = self.pending.pop(msg.get("id"), None)
            if fut is not None and not fut.done():
                fut.set_result(msg)
        for fut in self.pending.values():  # zygote died: fail everything in flight
            if not fut.done():
                fut.set_result({"ok": False, "output": "Error: sandbox process exited"})
        self.pending.clear()

    async def run(self, code: str, timeout_s: float = TIMEOUT_S, mem_mb: int = MEM_MB) -> dict:
        await self.start()
        rid = next(self.ids)
        fut = asyncio.get_running_loop().create_future()
        self.pending[rid] = fut
        req = {"id": rid, "code": code, "timeout_s": timeout_s, "mem_mb": mem_mb}
        self.proc.stdin.write((json.dumps(req) + "\n").encode())
        await self.proc.stdin.drain()
        # The zygote enforces the limit; the outer wait only guards against a stuck zygote.
        return await asyncio.wait_for(fut, timeout_s + 30)

    async def close(self) -> None:
        if self.proc is not None and self.proc.returncode is None:
            with contextlib.suppress(Exception):
                self.proc.stdin.close()
            try:
                await asyncio.wait_for(self.proc.wait(), 5)
            except asyncio.TimeoutError:
                self.proc.kill()
        if self.reader is not None:
            self.reader.cancel()


ZYGOTE = Zygote()


@contextlib.asynccontextmanager
async def _lifespan(_server):
    await ZYGOTE.start()  # warm before the MCP handshake completes, so call 1 is fast
    try:
        yield {}
    finally:
        await ZYGOTE.close()


def build_server():
    from sweep.tools._mcp_compat import error_result, make_server

    server = make_server("python_sympy", "Sandboxed SymPy snippets.", lifespan=_lifespan)

    @server.tool(name="run_python", description=DESCRIPTION, structured_output=False)
    async def run_python(code: Annotated[str, Field(description=CODE_HELP)]) -> str:
        res = await ZYGOTE.run(code)
        if not res["ok"]:
            return error_result(res["output"])
        return res["output"] or "(no output; use print() to show values)"

    return server


def main() -> None:
    build_server().run("stdio")


if __name__ == "__main__":
    main()
