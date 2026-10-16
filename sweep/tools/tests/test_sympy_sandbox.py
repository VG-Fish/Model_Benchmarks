"""python_sympy sandbox through the real zygote process: results, determinism and limits."""
import asyncio
import time
import unittest

from sweep.tools.sandbox import SandboxViolation, _audit
from sweep.tools.sympy_server import Zygote


class SandboxTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.z = Zygote()
        await self.z.start()

    async def asyncTearDown(self):
        await self.z.close()

    async def run_code(self, code, **kw):
        return await self.z.run(code, **kw)

    async def test_sympy_works(self):
        r = await self.run_code("x = symbols('x')\nprint(solve(x**2 - 4, x))")
        self.assertEqual(r, {"id": r["id"], "ok": True, "output": "[-2, 2]"})
        r = await self.run_code("s = symbols('s'); apart(1/(s**2 + 3*s + 2), s)")
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["output"], "-1/(s + 2) + 1/(s + 1)")
        r = await self.run_code("N(1/(2*pi*sqrt(Rational(22, 10**4) * Rational(33, 10**8))), 8)")
        self.assertTrue(r["ok"], r)
        r = await self.run_code("import math\nprint(round(math.log10(2), 6))")
        self.assertEqual(r["output"], "0.30103")
        r = await self.run_code("f = Function('f'); t = symbols('t')\n"
                                "print(dsolve(f(t).diff(t) + f(t), f(t)))")
        self.assertTrue(r["ok"], r)
        r = await self.run_code("import numpy as np\nprint(np.linalg.solve([[2, 1], [1, 3]], [3, 5]))")
        self.assertTrue(r["ok"], r)

    async def test_deterministic(self):
        codes = ["a, b, c = symbols('a b c'); print({a, b, c, a*b})",
                 "print(hash('abc'))",
                 "import random\nprint(random.random())" ,
                 "print(sympify('x**3 - 1').factor())",
                 "print(Function('g'))",
                 "print(lambda: 1)"]
        first = [await self.run_code(c) for c in codes]
        z2 = Zygote()  # a fresh zygote, as in a second run
        await z2.start()
        try:
            second = [await z2.run(c) for c in codes]
        finally:
            await z2.close()
        for a, b in zip(first, second):
            self.assertEqual((a["ok"], a["output"]), (b["ok"], b["output"]))
        self.assertNotRegex(first[-1]["output"], r"0x[0-9a-f]{6,}")

    async def test_concurrent_calls(self):
        codes = [f"print(factorial({n}))" for n in range(20)]
        t0 = time.perf_counter()
        res = await asyncio.gather(*(self.run_code(c) for c in codes))
        self.assertEqual([r["output"] for r in res], [str(__import__("math").factorial(n))
                                                       for n in range(20)])
        self.assertLess(time.perf_counter() - t0, 10)

    async def test_fast_after_warmup(self):
        t0 = time.perf_counter()
        r = await self.run_code("print(simplify(sin(x)**2 + cos(x)**2))".replace("x", "pi/5"))
        self.assertTrue(r["ok"], r)
        self.assertLess(time.perf_counter() - t0, 2.0)

    async def test_timeout(self):
        t0 = time.perf_counter()
        r = await self.run_code("while True:\n    pass", timeout_s=2)
        self.assertFalse(r["ok"])
        self.assertIn("TimeoutError", r["output"])
        self.assertLess(time.perf_counter() - t0, 6)

    async def test_memory_limit(self):
        r = await self.run_code("x = [0] * (10**9)\nprint(len(x))", mem_mb=256)
        self.assertFalse(r["ok"])
        self.assertIn("MemoryError", r["output"])

    async def test_output_cap_and_errors(self):
        r = await self.run_code("for i in range(5000):\n    print(i)")
        self.assertTrue(r["ok"])
        self.assertIn("output truncated", r["output"])
        self.assertLess(len(r["output"]), 4200)
        r = await self.run_code("print(1)\n1/0")
        self.assertEqual(r["output"], "1\nError: ZeroDivisionError (line 2): division by zero")
        r = await self.run_code("print(")
        self.assertIn("SyntaxError", r["output"])
        r = await self.run_code("print(undefined_name)")
        self.assertIn("NameError (line 1)", r["output"])

    async def test_blocked(self):
        cases = {
            "import os": "import of 'os' is not allowed",
            "import subprocess": "not allowed",
            "from socket import socket": "not allowed",
            "().__class__.__bases__": "private attribute",
            "__import__('os')": "not allowed",
            "open('/tmp/sandbox_write_test', 'w')": "NameError",
            "exec('1')": "NameError",
            "getattr(1, 'real')": "NameError",
            "import sympy.utilities.misc as p\np.os.system('true')": "blocked operation: os.system",
            "import sympy.utilities.misc as p\np.os.fork()": "blocked operation",
            "import sympy.utilities.misc as p\n"
            "p.os.open('/tmp/sandbox_write_test', p.os.O_WRONLY | p.os.O_CREAT)": "writing files",
            "import sympy.utilities.misc as p\np.os.remove('/tmp/nothing')": "blocked operation",
        }
        for code, frag in cases.items():
            r = await self.run_code(code)
            self.assertFalse(r["ok"], code)
            self.assertIn(frag, r["output"], code)

    def test_audit_hook_rules(self):
        for ev, args in [("socket.connect", ()), ("socket.__new__", ()),
                         ("subprocess.Popen", ()), ("ctypes.dlopen", ()),
                         ("open", ("/x", "w", 0)), ("open", ("/x", None, 577))]:
            with self.assertRaises(SandboxViolation, msg=ev):
                _audit(ev, args)
        _audit("open", ("/x", "r", 0))  # reads stay allowed (lazy imports)
        _audit("import", ("sympy",))


class ChildLifecycleTests(unittest.TestCase):
    def test_timeout_cleanup_reaps_already_exited_child(self):
        import subprocess
        import sys
        from pathlib import Path
        # A separate interpreter keeps fork outside pytest's mock HTTP threads.
        code = """
import os
from sweep.tools import sandbox
read_fd, write_fd = os.pipe()
pid = os.fork()
if pid == 0:
    os.close(read_fd)
    os.setsid()
    os._exit(0)
os.close(write_fd)
assert os.read(read_fd, 1) == b''
assert sandbox._terminate_child(pid) == 0
os.close(read_fd)
"""
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                                cwd=Path(__file__).resolve().parents[3], timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
