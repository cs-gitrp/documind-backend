"""Tests for the agent's AST-based calculator (no eval)."""

import math

import pytest

from services.calculator import safe_calculate


@pytest.mark.parametrize("expr, expected", [
    ("2 + 3 * 4", 14),
    ("(42 * 1.18)", 42 * 1.18),
    ("10 / 4", 2.5),
    ("10 // 4", 2),
    ("10 % 4", 2),
    ("-3 + +5", 2),
    ("2 ** 10", 1024),
    ("math.log(1000, 10)", math.log(1000, 10)),
    ("sqrt(16)", 4.0),
    ("math.sqrt(16) + pi", 4.0 + math.pi),
    ("round(3.14159, 2)", 3.14),
    ("max(1, 7, 3)", 7),
    ("abs(-2.5)", 2.5),
])
def test_allowed_expressions(expr, expected):
    assert safe_calculate(expr) == pytest.approx(expected)


@pytest.mark.parametrize("expr", [
    "__import__('os').system('echo hi')",
    "open('x')",
    "().__class__.__bases__[0]",
    "(lambda: 1)()",
    "[1, 2, 3]",
    "'a' * 3",
    "x + 1",
    "math.__dict__",
    "os.getcwd()",
    "True + 1",
    "max(*[1, 2])",
    "round(1.5, ndigits=1)",
])
def test_blocked_expressions(expr):
    with pytest.raises((ValueError, SyntaxError, TypeError)):
        safe_calculate(expr)


def test_huge_exponent_is_rejected_quickly():
    with pytest.raises(ValueError):
        safe_calculate("9 ** 9 ** 9")


def test_huge_factorial_is_rejected_quickly():
    assert safe_calculate("factorial(5)") == 120
    with pytest.raises(ValueError):
        safe_calculate("math.factorial(10 ** 7)")


def test_overlong_expression_is_rejected():
    with pytest.raises(ValueError):
        safe_calculate("1+" * 200 + "1")


def test_division_by_zero_raises():
    with pytest.raises(ZeroDivisionError):
        safe_calculate("1 / 0")
