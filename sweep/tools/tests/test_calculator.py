"""Calculator server logic: values, formatting, determinism and rejected input."""
import math
import unittest

from sweep.tools.calculator_server import CalcError, evaluate, format_number


class CalculatorValues(unittest.TestCase):
    def test_engineering_values(self):
        self.assertEqual(evaluate("1/(2*pi*3.3e3*47e-9)"),
                         format_number(1 / (2 * math.pi * 3.3e3 * 47e-9)))
        self.assertEqual(evaluate("4.7e3*22e-6*ln(12/(12-9))"),
                         format_number(4.7e3 * 22e-6 * math.log(4)))
        self.assertEqual(evaluate("parallel(10e3, 22e3)"), format_number(1 / (1 / 10e3 + 1 / 22e3)))
        self.assertEqual(evaluate("20*log10(1 + 47/3.3)"), format_number(20 * math.log10(1 + 47 / 3.3)))
        self.assertEqual(evaluate("2^10"), "1024")
        self.assertEqual(evaluate("log(8, 2)"), "3")
        self.assertEqual(evaluate("sqrt(-4)"), "2j (magnitude 2, angle 90 deg)")
        self.assertEqual(evaluate("abs(40+30j)"), "50")
        self.assertEqual(evaluate("phase_deg(1+1j)"), "45")
        self.assertEqual(evaluate("(1+2j)*(1-2j)"), "5")
        self.assertEqual(evaluate("3 × 4 − 2"), "10")
        self.assertEqual(evaluate("-0.0"), "0")
        self.assertEqual(evaluate("factorial(5)"), "120")
        self.assertEqual(evaluate("round(2.71828, 2)"), "2.72")

    def test_complex_format(self):
        self.assertEqual(evaluate("3+4j"), "3 + 4j (magnitude 5, angle 53.1301023542 deg)")
        self.assertEqual(evaluate("rect(10, -30)"),
                         format_number(complex(10 * math.cos(math.radians(-30)),
                                               10 * math.sin(math.radians(-30)))))
        self.assertIn(" - ", evaluate("3-4j"))

    def test_assignments(self):
        out = evaluate("R = 4.7e3; C = 22e-6\ntau = R*C\n1/(2*pi*tau)")
        self.assertEqual(out.splitlines(), ["R = 4700", "C = 2.2e-05", "tau = 0.1034",
                                            "result = " + format_number(1 / (2 * math.pi * 0.1034))])

    def test_deterministic(self):
        exprs = ["1/3", "exp(1)", "sin(pi/7)*1e-9", "R=1;R/7", "rect(1, 33)"]
        first = [evaluate(e) for e in exprs]
        for _ in range(20):
            self.assertEqual([evaluate(e) for e in exprs], first)


class CalculatorRejects(unittest.TestCase):
    def assertRejects(self, expr, fragment):
        with self.assertRaises(CalcError) as cm:
            evaluate(expr)
        self.assertIn(fragment, str(cm.exception))

    def test_bad_input(self):
        self.assertRejects("", "empty")
        self.assertRejects("1/0", "division by zero")
        self.assertRejects("2 +", "syntax error")
        self.assertRejects("x + 1", "unknown name 'x'")
        self.assertRejects("foo(2)", "unknown function 'foo'")
        self.assertRejects("sqrt", "is a function")
        self.assertRejects("sqrt(1, 2)", "takes 1 argument")
        self.assertRejects("log(0)", "log of zero")
        self.assertRejects("asin(2)", "math domain error")
        self.assertRejects("10.0**400", "overflow")
        self.assertRejects("1e308*10", "not a finite number")
        self.assertRejects("factorial(1000)", "limited to 170")
        self.assertRejects("'abc'", "only numbers")
        self.assertRejects("True + 1", "only numbers")
        self.assertRejects("pi = 3", "reserved name")
        self.assertRejects("1" * 3000, "too long")
        self.assertRejects("+".join(["1"] * 600), "too complex")

    def test_no_python_escape(self):
        self.assertRejects("().__class__", "unsupported syntax")
        self.assertRejects("__import__('os')", "unknown function")
        self.assertRejects("import os", "unsupported statement")
        self.assertRejects("[1, 2]", "unsupported syntax")
        self.assertRejects("lambda: 1", "unsupported syntax")
        self.assertRejects("abs.__call__(1)", "unknown function")
        self.assertRejects("sqrt(x=4)", "positional")


if __name__ == "__main__":
    unittest.main()
