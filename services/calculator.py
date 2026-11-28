"""
calculator.py — safe arithmetic for the agent's `calculate` tool.

Walks the expression's AST and allows only numbers, + - * / // % **, unary +/-,
math constants and math functions (as `sqrt(x)` or `math.sqrt(x)`). No eval(),
no names, attributes or calls outside that whitelist. Exponents and result
sizes are capped so `9**9**9` can't hang the server.
"""

import ast
import math
import operator

_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_MATH_NAMES = {k: v for k, v in vars(math).items() if not k.startswith("_")}
_SAFE_FUNCS = {**{k: v for k, v in _MATH_NAMES.items() if callable(v)},
               "abs": abs, "round": round, "min": min, "max": max}
_SAFE_CONSTS = {k: v for k, v in _MATH_NAMES.items() if isinstance(v, (int, float))}
_MAX_EXPR_LEN = 200
_MAX_EXPONENT = 1000
_MAX_MAGNITUDE = 1e100
_MAX_COMBINATORIC_ARG = 1000   # factorial/comb/perm get slow fast


def _capped(fn):
    def wrapper(*args):
        if any(abs(a) > _MAX_COMBINATORIC_ARG for a in args):
            raise ValueError(f"Argument too large for {fn.__name__}")
        return fn(*args)
    return wrapper


for _name in ("factorial", "comb", "perm"):
    if _name in _SAFE_FUNCS:
        _SAFE_FUNCS[_name] = _capped(_SAFE_FUNCS[_name])


def _resolve_func(node: ast.expr):
    # Allow bare names (sqrt) and math.<name> (math.sqrt), nothing else.
    if isinstance(node, ast.Name) and node.id in _SAFE_FUNCS:
        return _SAFE_FUNCS[node.id]
    if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
            and node.value.id == "math" and node.attr in _SAFE_FUNCS):
        return _SAFE_FUNCS[node.attr]
    raise ValueError("Function not allowed")


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
        return _SAFE_CONSTS[node.id]
    if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
            and node.value.id == "math" and node.attr in _SAFE_CONSTS):
        return _SAFE_CONSTS[node.attr]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError("Exponent too large")
        result = _BIN_OPS[type(node.op)](left, right)
        if isinstance(result, (int, float)) and abs(result) > _MAX_MAGNITUDE:
            raise ValueError("Result too large")
        return result
    if isinstance(node, ast.Call) and not node.keywords:
        fn = _resolve_func(node.func)
        return fn(*[_eval_node(a) for a in node.args])
    raise ValueError(f"Unsupported expression: {type(node).__name__}")


def safe_calculate(expression: str) -> float:
    """Evaluate a math expression using only numbers, operators and math functions."""
    if len(expression) > _MAX_EXPR_LEN:
        raise ValueError("Expression too long")
    return _eval_node(ast.parse(expression.strip(), mode="eval"))


