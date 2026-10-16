"""MCP server `calculator`: safe, deterministic arithmetic for engineering numbers.

One tool, `calculate`. The expression is parsed with `ast` and walked against a whitelist (no
`eval`): numbers, + - * / // % ** (and ^ as power), unary minus, calls to the functions below,
the constants pi, e and j, and `name = expr` assignments separated by newlines or ';'. All
numbers are floats or complex floats, so huge integers cannot blow up. Output is formatted to
12 significant digits, so the same call always returns the same text.

Run as an MCP stdio server:  python -m sweep.tools.calculator_server
"""
from __future__ import annotations

import ast
import cmath
import math
from typing import Annotated, Any, Callable

from pydantic import Field

MAX_CHARS = 2000
MAX_NODES = 1000
MAX_STATEMENTS = 50
MAX_FACTORIAL = 170
SIG_DIGITS = 12

DESCRIPTION = (
    "Evaluate arithmetic exactly and return the number. Use it for every numeric calculation "
    "instead of doing arithmetic in your head. Supports + - * / ** (or ^), parentheses, "
    "scientific notation (4.7e3, 22e-6), complex numbers with j (3+4j), constants pi and e, and "
    "functions sqrt, exp, ln, log10, log2, log(x, base), sin, cos, tan (radians), asin, acos, "
    "atan, atan2, sinh, cosh, tanh, degrees, radians, abs, round, floor, ceil, min, max, hypot, "
    "factorial, parallel(R1, R2, ...) for resistors in parallel, real, imag, conj, "
    "phase_deg(z) for a complex angle in degrees, and rect(magnitude, angle_deg) for a phasor. "
    "No units: write 4.7 kOhm as 4.7e3 and 22 uF as 22e-6. You can define variables on "
    "separate lines or with ';', e.g. 'R = 4.7e3; C = 22e-6; tau = R*C; 1/(2*pi*tau)'; "
    "every assigned value and the last result are returned."
)
EXPRESSION_HELP = (
    "The calculation, e.g. '1/(2*pi*3.3e3*47e-9)' or 'R = 4.7e3; C = 22e-6; R*C*ln(4)'."
)


class CalcError(ValueError):
    """A user-facing error with a deterministic message."""


Number = float | complex


def _real(x: Number, fname: str) -> float:
    if isinstance(x, complex):
        if x.imag != 0:
            raise CalcError(f"{fname}() needs a real number, got {format_number(x)}")
        return x.real
    return x


def _unary(real_fn: Callable, complex_fn: Callable | None = None) -> Callable:
    def f(x: Number) -> Number:
        if isinstance(x, complex) and complex_fn is not None:
            return complex_fn(x)
        return real_fn(x)
    return f


def _sqrt(x: Number) -> Number:
    if isinstance(x, complex) or x < 0:
        return cmath.sqrt(x)
    return math.sqrt(x)


def _log(x: Number, base: Number | None = None) -> Number:
    def ln(v: Number) -> Number:
        if isinstance(v, complex) or v < 0:
            return cmath.log(v)
        if v == 0:
            raise CalcError("log of zero")
        return math.log(v)
    if base is None:
        return ln(x)
    return ln(x) / ln(base)


def _log10(x: Number) -> Number:
    return _log(x, 10.0)


def _log2(x: Number) -> Number:
    return _log(x, 2.0)


def _parallel(*xs: Number) -> Number:
    if not xs:
        raise CalcError("parallel() needs at least one value")
    if any(x == 0 for x in xs):
        return 0.0
    s = sum(1 / x for x in xs)
    if s == 0:
        raise CalcError("parallel(): the conductances sum to zero")
    return 1 / s


def _factorial(x: Number) -> float:
    v = _real(x, "factorial")
    if v != int(v) or v < 0:
        raise CalcError("factorial() needs a non-negative whole number")
    if v > MAX_FACTORIAL:
        raise CalcError(f"factorial() argument is limited to {MAX_FACTORIAL}")
    return float(math.factorial(int(v)))


def _round(x: Number, nd: Number = 0) -> float:
    n = _real(nd, "round")
    if n != int(n):
        raise CalcError("round(x, n) needs a whole number n")
    return float(round(_real(x, "round"), int(n)))


def _rect(mag: Number, angle_deg: Number) -> complex:
    return cmath.rect(_real(mag, "rect"), math.radians(_real(angle_deg, "rect")))


def _minmax(fn: Callable) -> Callable:
    def f(*xs: Number) -> float:
        if not xs:
            raise CalcError(f"{fn.__name__}() needs at least one value")
        return fn(_real(x, fn.__name__) for x in xs)
    return f


def _real2(fn: Callable, name: str) -> Callable:
    def f(a: Number, b: Number) -> float:
        return fn(_real(a, name), _real(b, name))
    return f


def _real1(fn: Callable, name: str) -> Callable:
    def f(a: Number) -> float:
        return float(fn(_real(a, name)))
    return f


FUNCTIONS: dict[str, tuple[Callable, int, int]] = {  # name -> (fn, min args, max args)
    "sqrt": (_sqrt, 1, 1),
    "exp": (_unary(math.exp, cmath.exp), 1, 1),
    "ln": (_log, 1, 1),
    "log": (_log, 1, 2),
    "log10": (_log10, 1, 1),
    "log2": (_log2, 1, 1),
    "sin": (_unary(math.sin, cmath.sin), 1, 1),
    "cos": (_unary(math.cos, cmath.cos), 1, 1),
    "tan": (_unary(math.tan, cmath.tan), 1, 1),
    "asin": (_unary(math.asin, cmath.asin), 1, 1),
    "acos": (_unary(math.acos, cmath.acos), 1, 1),
    "atan": (_unary(math.atan, cmath.atan), 1, 1),
    "atan2": (_real2(math.atan2, "atan2"), 2, 2),
    "sinh": (_unary(math.sinh, cmath.sinh), 1, 1),
    "cosh": (_unary(math.cosh, cmath.cosh), 1, 1),
    "tanh": (_unary(math.tanh, cmath.tanh), 1, 1),
    "degrees": (_real1(math.degrees, "degrees"), 1, 1),
    "radians": (_real1(math.radians, "radians"), 1, 1),
    "abs": (lambda x: float(abs(x)), 1, 1),
    "round": (_round, 1, 2),
    "floor": (_real1(math.floor, "floor"), 1, 1),
    "ceil": (_real1(math.ceil, "ceil"), 1, 1),
    "min": (_minmax(min), 1, 100),
    "max": (_minmax(max), 1, 100),
    "hypot": (_real2(math.hypot, "hypot"), 2, 2),
    "factorial": (_factorial, 1, 1),
    "parallel": (_parallel, 1, 100),
    "real": (lambda z: float(z.real), 1, 1),
    "imag": (lambda z: float(z.imag), 1, 1),
    "conj": (lambda z: complex(z).conjugate(), 1, 1),
    "phase": (lambda z: cmath.phase(z), 1, 1),
    "phase_deg": (lambda z: math.degrees(cmath.phase(z)), 1, 1),
    "rect": (_rect, 2, 2),
}
CONSTANTS: dict[str, Number] = {"pi": math.pi, "e": math.e, "j": 1j}
RESERVED = set(FUNCTIONS) | set(CONSTANTS)

_BINOPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b,
}
_OPNAMES = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.FloorDiv: "//",
            ast.Mod: "%", ast.Pow: "**"}
_TRANSLATE = str.maketrans({"×": "*", "⋅": "*", "·": "*", "−": "-", "÷": "/", "π": "pi"})


def _normalize(text: str) -> str:
    """'^' means power (as small models write it); map common Unicode math symbols to ASCII."""
    return text.replace("^", "**").translate(_TRANSLATE)


def format_number(x: Number) -> str:
    """12 significant digits, no trailing zeros, -0 shown as 0; complex adds polar form."""
    def r(v: float) -> str:
        if math.isnan(v) or math.isinf(v):
            raise CalcError("the result is not a finite number (overflow or invalid operation)")
        s = format(v, f".{SIG_DIGITS}g")
        return "0" if s in ("0", "-0") else s
    if isinstance(x, complex):
        if x.imag == 0:
            return r(x.real)
        re_s, im = r(x.real), x.imag
        sign = "-" if im < 0 else "+"
        rect = f"{r(im)}j" if x.real == 0 else f"{re_s} {sign} {r(abs(im))}j"
        return f"{rect} (magnitude {r(abs(x))}, angle {r(math.degrees(cmath.phase(x)))} deg)"
    return r(float(x))


class _Evaluator:
    def __init__(self) -> None:
        self.vars: dict[str, Number] = {}

    def eval(self, node: ast.AST) -> Number:
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, bool) or not isinstance(v, (int, float, complex)):
                raise CalcError(f"only numbers are allowed, got {v!r}")
            if isinstance(v, int):
                try:
                    return float(v)
                except OverflowError:
                    raise CalcError("number too large") from None
            return v
        if isinstance(node, ast.Name):
            if node.id in self.vars:
                return self.vars[node.id]
            if node.id in CONSTANTS:
                return CONSTANTS[node.id]
            if node.id in FUNCTIONS:
                raise CalcError(f"{node.id} is a function; call it like {node.id}(x)")
            raise CalcError(f"unknown name '{node.id}'; assign it first, e.g. {node.id} = 5")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = self.eval(node.operand)
            return -v if isinstance(node.op, ast.USub) else +v
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            a, b = self.eval(node.left), self.eval(node.right)
            if isinstance(node.op, (ast.FloorDiv, ast.Mod)) and (
                    isinstance(a, complex) or isinstance(b, complex)):
                raise CalcError(f"'{_OPNAMES[type(node.op)]}' needs real numbers")
            try:
                out = _BINOPS[type(node.op)](a, b)
            except ZeroDivisionError:
                raise CalcError("division by zero") from None
            except OverflowError:
                raise CalcError("overflow: the result is too large") from None
            return out
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
                name = node.func.id if isinstance(node.func, ast.Name) else "this"
                raise CalcError(f"unknown function '{name}'")
            if node.keywords or any(isinstance(a, ast.Starred) for a in node.args):
                raise CalcError("functions take plain positional arguments only")
            fn, lo, hi = FUNCTIONS[node.func.id]
            if not lo <= len(node.args) <= hi:
                want = str(lo) if lo == hi else f"{lo} to {hi}"
                raise CalcError(f"{node.func.id}() takes {want} argument(s), got {len(node.args)}")
            args = [self.eval(a) for a in node.args]
            try:
                return fn(*args)
            except CalcError:
                raise
            except ZeroDivisionError:
                raise CalcError(f"division by zero in {node.func.id}()") from None
            except OverflowError:
                raise CalcError(f"overflow in {node.func.id}()") from None
            except (ValueError, TypeError):
                raise CalcError(f"math domain error in {node.func.id}()") from None
        raise CalcError(f"unsupported syntax: {type(node).__name__}")


def evaluate(expression: str) -> str:
    """Evaluate the calculator language; returns the formatted result text or raises CalcError."""
    if not isinstance(expression, str) or not expression.strip():
        raise CalcError("empty expression")
    if len(expression) > MAX_CHARS:
        raise CalcError(f"expression too long (limit {MAX_CHARS} characters)")
    src = _normalize(expression).strip()
    try:
        tree = ast.parse(src, mode="exec")
    except SyntaxError as e:
        raise CalcError(f"syntax error at line {e.lineno}, column {e.offset}: {e.msg}") from None
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise CalcError(f"expression too complex (limit {MAX_NODES} syntax nodes)")
    if not tree.body:
        raise CalcError("empty expression")
    if len(tree.body) > MAX_STATEMENTS:
        raise CalcError(f"too many statements (limit {MAX_STATEMENTS})")
    ev = _Evaluator()
    lines: list[str] = []
    last: Number | None = None
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                raise CalcError("assign one variable at a time, e.g. R = 4.7e3")
            name = stmt.targets[0].id
            if name in RESERVED or name.startswith("_"):
                raise CalcError(f"'{name}' is a reserved name; pick another variable name")
            val = ev.eval(stmt.value)
            ev.vars[name] = val
            lines.append(f"{name} = {format_number(val)}")
            last = None
        elif isinstance(stmt, ast.Expr):
            last = ev.eval(stmt.value)
            lines.append(format_number(last))
        else:
            raise CalcError(f"unsupported statement: {type(stmt).__name__}; "
                            "use expressions and 'name = expression' only")
    if len(lines) == 1:
        return lines[0]
    # Several statements: label bare expressions so each line reads 'name = value'.
    out = []
    for stmt, line in zip(tree.body, lines):
        out.append(line if isinstance(stmt, ast.Assign) else f"result = {line}")
    return "\n".join(out)


def build_server():
    from sweep.tools._mcp_compat import error_result, make_server

    server = make_server("calculator", "Deterministic engineering calculator.")

    @server.tool(name="calculate", description=DESCRIPTION, structured_output=False)
    def calculate(expression: Annotated[str, Field(description=EXPRESSION_HELP)]) -> str:
        try:
            return evaluate(expression)
        except CalcError as e:
            return error_result(f"Error: {e}")

    return server


def main() -> None:
    build_server().run("stdio")


if __name__ == "__main__":
    main()
