"""Bounded, standard-library verifier for LaTeX math benchmark answers.

Compare answer structures first. Parse only their scalar leaves, then evaluate
the same expression trees on constants or deterministic rational samples.
"""

from __future__ import annotations

import cmath
import math
import re
import time
from collections.abc import Callable, Iterator
from decimal import Decimal
from fractions import Fraction
from functools import cache
from itertools import product
from random import Random
from typing import Any, NamedTuple

_MAX_BITS = 4096
_MAX_INPUT = 4096
_MAX_DEPTH = 64
_MAX_NODES = 400
_REL_TOL = Fraction(1, 1_000_000)
_ABS_TOL = 1e-9


def _words(names: str) -> frozenset[str]:
    return frozenset(names.split())


_UNWRAP = _words(
    """
    text textbf textit textrm textsf texttt mathrm mathbf mathit mathcal mathbb
    mathfrak mathsf mathtt operatorname mbox hbox boxed fbox boldsymbol bm
    underline hat tilde vec pmod pod
    """
)
_SPACING = _words(
    """
    left right big Big bigg Bigg bigl bigr Bigl Bigr biggl biggr Biggl Biggr
    quad qquad enspace thinspace medspace thickspace displaystyle textstyle
    scriptstyle scriptscriptstyle limits nolimits ! , ; :
    """
)
_GREEK = _words(
    """
    alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa
    lambda mu nu xi rho sigma tau upsilon phi varphi chi psi omega
    """
)
_TEXT_ANSWERS = _words(
    """
    yes no true false none null undefined indeterminate impossible infinite infinity
    finite diverges divergent converges convergent increasing decreasing constant
    linear quadratic exponential parallel perpendicular convex concave rational
    irrational prime composite symmetric asymmetric continuous discontinuous
    differentiable bounded unbounded open closed unique greater less larger smaller
    maximum minimum ok na even odd both neither all always never sometimes valid
    invalid equal positive negative zero north south east west left right monday
    tuesday wednesday thursday friday saturday sunday january february march april
    may june july august september october november december
    """
)

_SYMBOLS = str.maketrans(
    {
        "−": "-",
        "–": "-",
        "—": "-",
        "×": "*",
        "·": "*",
        "÷": "/",
        "π": r"\pi ",
        "∞": r"\infty ",
        "√": r"\sqrt",
    }
)
_COMMAND = re.compile(r"\\([a-zA-Z]+|.)")
_ALIASES = {
    "dfrac": r"\frac",
    "tfrac": r"\frac",
    "cfrac": r"\frac",
    "dbinom": r"\binom",
    "tbinom": r"\binom",
    "le": "≤",
    "leq": "≤",
    "leqslant": "≤",
    "ge": "≥",
    "geq": "≥",
    "geqslant": "≥",
    "neq": r"\ne",
    "in": "∈",
    "pm": "±",
    "cup": "∪",
    "cdot": "*",
    "times": "*",
    "ast": "*",
    "div": "/",
    "langle": "(",
    "rangle": ")",
    "lvert": "⟪",
    "rvert": "⟫",
    "lfloor": "⌊",
    "rfloor": "⌋",
    "lceil": "⌈",
    "rceil": "⌉",
    "%": "%",
    "$": "",
    " ": " ",
    "&": "",
    "_": "",
}
_UNIT_WORDS = (
    r"(?:degrees?|deg|radians?|rad|meters?|metres?|centimeters?|centimetres?|"
    r"millimeters?|millimetres?|kilometers?|kilometres?|cm|mm|km|kg|mg|lb|lbs|oz|"
    r"feet|ft|inches?|miles?|mi|mph|km/h|m/s|"
    r"seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?|"
    r"dollars?|cents?|percent|"
    r"units?|square\s+units?|cubic\s+units?|sq\.?\s*units?)"
)
_UNIT_POWER = r"(?:\s*\^\s*(?:\{[23]\}|[23]))?\s*$"
_TEXT_UNIT = re.compile(
    r"(?<=[0-9)}\]|%°])(?:\s|\\[,;:!]|\\quad|\\qquad)*"
    rf"\\(?:text|mathrm|mbox|operatorname)\s*\{{\s*(?:{_UNIT_WORDS}|m|g|s|in)\.?\s*\}}{_UNIT_POWER}",
    re.IGNORECASE,
)
_BARE_UNIT = re.compile(rf"(?<!\s)\s+{_UNIT_WORDS}\.?{_UNIT_POWER}", re.IGNORECASE)


def _commands(s: str, depth: int = 0) -> str:
    """Unwrap nested styles while preserving escaped braces and matrix row breaks."""
    if depth > _MAX_DEPTH:
        raise ValueError("deeply nested styles")
    parts = []
    pos = 0
    while match := _COMMAND.search(s, pos):
        parts.append(s[pos : match.start()])
        cmd = match[1]
        pos = match.end()
        if cmd in _SPACING:
            parts.append(" ")
        elif cmd in _UNWRAP or cmd in {"phantom", "hspace", "vspace"}:
            parts.append(" ")
            while pos < len(s) and s[pos].isspace():
                pos += 1
            if not s.startswith("{", pos):
                continue
            start = pos + 1
            level = 1
            for pos in range(start, len(s)):
                level += (s[pos] == "{") - (s[pos] == "}")
                if not level:
                    break
            else:
                raise ValueError("unclosed style")
            if cmd in _UNWRAP:
                parts.extend((_commands(s[start:pos], depth + 1), " "))
            pos += 1
        else:
            parts.append(_ALIASES.get(cmd, match[0]))
    parts.append(s[pos:])
    return "".join(parts)


def _strip_delimiters(s: str) -> str:
    s = s.strip()
    while s:
        if len(s) >= 2 and s[0] == s[-1] == "$":
            s = s[1:-1].strip()
        elif (s[:2], s[-2:]) in ((r"\(", r"\)"), (r"\[", r"\]")):
            s = s[2:-2].strip()
        else:
            break
    return s.rstrip(".").strip()


def _wrapped(s: str) -> bool:
    """The outer group must span the entire string, including half-open intervals."""
    depth = 0
    for i, c in enumerate(s):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                return i == len(s) - 1
    return False


def _normalize(s: str) -> str:
    s = _strip_delimiters(s).translate(_SYMBOLS)
    if "\\" in s:
        s = _TEXT_UNIT.sub("", s)
        s = re.sub(r"\^\s*(?:\{\s*\\circ\s*\}|\\circ)", "°", s)
        s = re.sub(r",\s*\\!\s*(?=\d{3}(?!\d))", ",", s)
        s = _commands(s)
        s = re.sub(r"\\frac\s*([0-9a-zA-Z])([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
        s = re.sub(r"\\sqrt([0-9a-zA-Z])", r"\\sqrt{\1}", s)
    s = s.replace("$", "").replace("<=", "≤").replace(">=", "≥").strip()
    for _ in range(_MAX_DEPTH):
        if not (s.startswith("{") and s.endswith("}") and _wrapped(s)):
            break
        s = s[1:-1].strip()
    return _BARE_UNIT.sub("", s).strip()


# The final alternative consumes *every* other non-space character. Unknown
# punctuation must reach the parser rather than silently disappear.
_TOKEN = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|\\?[a-zA-Z]+|\S")
_CONSTANTS = {
    "pi": math.pi,
    "e": math.e,
    "i": 1j,
    "inf": math.inf,
    "infty": math.inf,
    "infinity": math.inf,
}
_CMATH = {
    "sin": cmath.sin,
    "cos": cmath.cos,
    "tan": cmath.tan,
    "asin": cmath.asin,
    "acos": cmath.acos,
    "atan": cmath.atan,
    "arcsin": cmath.asin,
    "arccos": cmath.acos,
    "arctan": cmath.atan,
    "sinh": cmath.sinh,
    "cosh": cmath.cosh,
    "tanh": cmath.tanh,
    "ln": cmath.log,
    "log": cmath.log10,
    "lg": cmath.log10,
    "exp": cmath.exp,
    "sqrt": cmath.sqrt,
}
_RECIPROCAL = {"sec": cmath.cos, "csc": cmath.sin, "cot": cmath.tan}
_FUNCTIONS = _CMATH.keys() | _RECIPROCAL.keys() | {"abs", "floor", "ceil"}
_ARG_STOPS = (_FUNCTIONS - {"sqrt", "abs", "floor", "ceil"}) | {"*", "/"}
_CLOSERS = {"(": ")", "[": "]", "{": "}", "|": "|", "⟪": "⟫", "⌊": "⌋", "⌈": "⌉"}
_GROUP_OP = {"|": "abs", "⟪": "abs", "⌊": "floor", "⌈": "ceil"}

# Leaves are ("num", Fraction, spelling), ("var", name) or ("const", name).
# All other nodes are (operator, *operands). Keep % and ° as operators
# so only a marker on the whole answer can be treated as a unit annotation.
_Expr = tuple[Any, ...]


def _tokens(s: str) -> Iterator[str]:
    for token in _TOKEN.findall(s):
        if token.startswith("\\"):
            name = token[1:]
            if (
                name in _GREEK
                or name in _CONSTANTS
                or (name in _FUNCTIONS and name != "sqrt")
            ):
                token = name
        elif token.isalpha() and token not in _FUNCTIONS and token not in _CONSTANTS:
            if token.lower() in _TEXT_ANSWERS or token == "nan":
                raise ValueError("word answer")
            yield from token  # xy means x times y
            continue
        yield token


class _Parser:
    """Recursive descent: sum → product → signed power → postfix → atom."""

    def __init__(self, s: str):
        self.tokens = _tokens(s)
        self.token = next(self.tokens, "")
        self.remaining = _MAX_NODES
        self.bar_depth = 0

    def take(self, expected: str | None = None) -> str:
        token = self.token
        self.remaining -= 1
        if (
            self.remaining < 0
            or not token
            or (expected is not None and token != expected)
        ):
            raise ValueError("missing or unexpected token")
        self.token = next(self.tokens, "")
        return token

    def parse(self) -> _Expr:
        expr = self.sum(0)
        if self.token:
            raise ValueError("trailing token")
        return expr

    def sum(self, depth: int) -> _Expr:
        terms = [self.product(depth)]
        while self.token in ("+", "-"):
            sign = self.take()
            term = self.product(depth)
            terms.append(("neg", term) if sign == "-" else term)
        return ("+", *terms) if len(terms) > 1 else terms[0]

    def product(self, depth: int, *, argument: bool = False) -> _Expr:
        left = self.factor(depth)
        while self.token not in ("", "+", "-", ")", "]", "}", "⟫", "⌋", "⌉"):
            first = self.token
            if first == "|" and self.bar_depth:
                break
            # sin 2x absorbs the implicit product, but sin x cos x and sin x / 2 stop at x.
            if argument and first in _ARG_STOPS:
                break
            op = self.take() if first in ("*", "/") else "*"
            right = self.factor(depth)
            if first == r"\frac" and not argument:
                # A signed integer followed by a numeric fraction is a mixed number.
                whole = left[1] if left[0] == "neg" else left
                if (
                    whole[0] == "num"
                    and whole[1].denominator == 1
                    and right[0] == "/"
                    and all(n[0] == "num" and n[1] > 0 for n in right[1:])
                ):
                    mixed = ("+", whole, right)
                    left = ("neg", mixed) if left[0] == "neg" else mixed
                    continue
            left = (op, left, right)
        return left

    def factor(self, depth: int) -> _Expr:
        if depth > _MAX_DEPTH:
            raise ValueError("expression too deep")
        if self.token in ("+", "-"):
            sign = self.take()
            expr = self.factor(depth + 1)
            return ("neg", expr) if sign == "-" else expr
        base = self.atom(depth)
        while self.token in ("!", "%", "°"):
            op = self.take()
            if op == self.token == "!":
                op += self.take()
                if self.token == "!":
                    raise ValueError("unsupported multifactorial")
            depth += 1
            if depth > _MAX_DEPTH:
                raise ValueError("too many postfix operators")
            base = (op, base)
        if self.token == "^":
            self.take()
            return ("^", base, self.factor(depth + 1))
        return base

    def atom(self, depth: int) -> _Expr:
        if depth > _MAX_DEPTH:
            raise ValueError("expression too deep")
        token = self.take()
        if token[0].isdigit() or token.startswith("."):
            number = Decimal(token)
            _, digits, exponent = number.as_tuple()
            # Bound the exponent *before* Fraction constructs 10**exponent.
            if (
                not isinstance(exponent, int)
                or 4 * (len(digits) + abs(exponent)) > _MAX_BITS
            ):
                raise ValueError("oversized numeric literal")
            return ("num", Fraction(number), token)
        if token in _CLOSERS:
            self.bar_depth += token == "|"
            inner = self.sum(depth + 1)
            self.take(_CLOSERS[token])
            self.bar_depth -= token == "|"
            return (_GROUP_OP[token], inner) if token in _GROUP_OP else inner
        if token in (r"\frac", r"\binom"):
            op = "/" if token == r"\frac" else "binom"
            return (op, self.atom(depth + 1), self.atom(depth + 1))
        if token == r"\sqrt":
            if self.token == "[":
                degree = self.atom(depth + 1)
                return (
                    "^",
                    self.atom(depth + 1),
                    ("/", ("num", Fraction(1), "1"), degree),
                )
            return ("sqrt", self.atom(depth + 1))
        if token in _CONSTANTS:
            return ("const", token)
        if token in _FUNCTIONS:
            return self.function(token, depth + 1)
        if token in _GREEK or (len(token) == 1 and token.isalpha()):
            if self.token == "_":
                self.take()
                if self.token == "{":
                    self.take()
                    parts = []
                    while self.token != "}":
                        parts.append(self.take())
                    self.take()
                    token += "_" + "".join(parts)
                else:
                    token += "_" + self.take()
            return ("var", token)
        raise ValueError(f"unsupported token {token!r}")

    def function(self, name: str, depth: int) -> _Expr:
        base = power = None
        if name in ("log", "lg", "ln") and self.token == "_":
            self.take()
            base = self.atom(depth)
        if self.token == "^":
            self.take()
            power = self.atom(depth)
        arg = (
            self.atom(depth)
            if self.token in ("(", "{")
            else self.product(depth, argument=True)
        )
        call = ("logbase", arg, base) if base else (name, arg)
        if not power:
            return call
        if (
            name in ("sin", "cos", "tan")
            and power[0] == "neg"
            and power[1][:2] == ("num", 1)
        ):
            return ("a" + name, arg)
        return ("^", call, power)


_Number = Fraction | complex
_Env = dict[str, Fraction]


class _Value(NamedTuple):
    """Keep real sums as fractions, even when adding an imaginary term.

    Track how much of the real part came from approximate operations. Only that
    part gets a relative tolerance: in A + 10^30 - A it cancels along with A.
    """

    real: Fraction | float
    imag: float = 0
    approx: Fraction | float = 0
    atol: float = 0

    @property
    def number(self) -> _Number:
        return complex(self.real, self.imag) if self.imag else self.real

    @property
    def inexact(self) -> bool:
        return bool(self.approx or self.imag or self.atol)

    def __neg__(self) -> _Value:
        return _Value(-self.real, -self.imag, -self.approx, self.atol)

    def close(self, other: _Value, extra: Fraction | float = 0) -> bool:
        if self.real == other.real and self.imag == other.imag:
            return True
        tol = max(self.atol, other.atol, extra)
        if self.approx != other.approx or self.imag != other.imag:
            scale = max(
                abs(self.approx), abs(other.approx), abs(self.imag), abs(other.imag)
            )
            # Cap the allowance after cancellation against exact terms too.
            size = max(abs(self.real), abs(other.real), abs(self.imag), abs(other.imag))
            tol = max(tol, min(scale * _REL_TOL, max(_ABS_TOL, size * _REL_TOL)))
        if not tol:
            return False
        delta = self.real - other.real
        if self.imag == other.imag:
            return abs(delta) <= tol
        return math.hypot(delta, self.imag - other.imag) <= tol


def _bits(x: Fraction) -> int:
    return max(x.numerator.bit_length(), x.denominator.bit_length())


def _power(x: _Number, y: _Number) -> _Number:
    if abs(y.real) > 1000 or abs(y.imag) > 1000:
        raise ValueError("exponent too large")
    if isinstance(x, Fraction) and isinstance(y, Fraction):
        if y.denominator == 1:
            if _bits(x) * abs(y.numerator) <= _MAX_BITS:
                return x**y.numerator
            # A probe raised to a high power can exceed the fraction budget
            # even when the quotient is modest. Never accept underflow as zero.
            result = float(x) ** y.numerator
            if not result:
                raise ValueError("power underflow")
            return result
        # Real odd roots, including decimal approximations of small rational powers.
        if x < 0:
            q = y.limit_denominator(1000)
            if q.denominator % 2 and abs(y - q) < 1e-11:
                magnitude = float(-x) ** float(y)
                return -magnitude if q.numerator % 2 else magnitude
    return complex(x) ** complex(y)


def _integer(x: _Number, low: int, high: int) -> int:
    if abs(x.imag) > _ABS_TOL or not low <= x.real <= high:
        raise ValueError("out of domain")
    n = round(x.real)
    if abs(x.real - n) > _ABS_TOL:
        raise ValueError("expected integer")
    return n


def _evaluate(node: _Expr, env: _Env, deadline: float) -> _Value:
    """Evaluate every operand, including cancelled terms. Domain errors invalidate a probe."""
    if time.monotonic() > deadline:
        raise TimeoutError
    op = node[0]
    if op == "num":
        return _Value(node[1])
    if op == "var":
        return _Value(env[node[1]])
    if op == "const":
        constant = _CONSTANTS[node[1]]
        if constant == math.inf:
            return _Value(math.inf)
        if constant == 1j:
            return _Value(Fraction(0), 1)
        real = Fraction(constant.real)
        return _Value(real, approx=real)
    if op == "+":
        real: Fraction | float = Fraction(0)
        imaginary = []
        approx: Fraction | float = 0
        atol = 0.0
        for term in node[1:]:
            part = _evaluate(term, env, deadline)
            real += part.real
            imaginary.append(part.imag)
            if part.approx:
                approx += part.approx
            atol = max(atol, part.atol)
            if isinstance(real, Fraction) and _bits(real) > _MAX_BITS:
                raise ValueError("sum too large")
        if isinstance(real, float) and math.isnan(real):
            raise ValueError("undefined sum of infinities")
        return _Value(real, math.fsum(imaginary), approx, atol)

    left = _evaluate(node[1], env, deadline)
    if op == "neg":
        return -left
    if op == "%":
        return _Value(
            left.real / 100, left.imag / 100, left.approx / 100, left.atol / 100
        )
    x = left.number
    # Allow roundoff near zeros of transcendental functions (e.g. 2 sin(pi)).
    atol = _ABS_TOL if op in _CMATH and op != "sqrt" else 0
    if op == "abs":
        if isinstance(x, Fraction):
            return -left if x < 0 else left
        value = abs(x)
    elif op in ("floor", "ceil"):
        if abs(x.imag) > _ABS_TOL:
            raise ValueError("non-real operand")
        return _Value(
            Fraction(math.floor(x.real) if op == "floor" else math.ceil(x.real))
        )
    elif op == "!!":
        return _Value(Fraction(math.prod(range(_integer(x, -1, 800), 1, -2))))
    elif op == "!":
        if (
            abs(x.imag) <= _ABS_TOL
            and 0 <= x.real <= 170
            and abs(x.real - round(x.real)) > _ABS_TOL
        ):
            value = math.gamma(x.real + 1)
        else:
            return _Value(Fraction(math.factorial(_integer(x, 0, 400))))
    elif op == "°":
        value = x * Fraction(math.pi) / 180
    elif op in _RECIPROCAL:
        value = 1 / _RECIPROCAL[op](complex(x))
    elif len(node) == 2:
        value = _CMATH[op](complex(x))
    else:
        right = _evaluate(node[2], env, deadline)
        y = right.number
        atol = max(left.atol, right.atol)
        if op == "binom":
            n = _integer(x, 0, 4096)
            return _Value(Fraction(math.comb(n, _integer(y, 0, n))))
        if op == "logbase":
            value = cmath.log(complex(x), complex(y))
        elif op == "^":
            value = _power(x, y)
        elif op == "*":
            value = x * y
        else:
            value = x / y
        if isinstance(value, Fraction):
            if _bits(value) > _MAX_BITS:
                raise ValueError("result too large")
            if not left.inexact and not right.inexact:
                return _Value(value)
            if op == "*" and not right.inexact:
                return _Value(value, approx=left.approx * y.real, atol=atol)
            if op == "*" and not left.inexact:
                return _Value(value, approx=right.approx * x.real, atol=atol)
            if op == "/" and not right.inexact:
                return _Value(value, approx=left.approx / y.real, atol=atol)

    if not isinstance(value, Fraction) and not cmath.isfinite(value):
        raise ValueError("non-finite result")
    real = Fraction(value.real)
    return _Value(real, value.imag, real, atol)


def _rounding(node: _Expr) -> Fraction | int:
    """Half a last place for standalone decimals, never for a compound expression."""
    if node[0] == "neg":
        node = node[1]
    scale = 1
    if node[0] == "%" or (node[0] == "/" and node[2] == ("num", 100, "100")):
        scale = 100
        node = node[1]
        if node[0] == "neg":
            node = node[1]
    if node[0] != "num" or node[2].isdigit():
        return 0
    _, digits, exponent = Decimal(node[2]).as_tuple()
    if "e" in node[2].lower() and len(digits) < 6:
        return 0
    if isinstance(exponent, int) and -30 <= exponent <= -6:
        return Fraction(1, 2 * scale * 10**-exponent)
    return 0


def _leaves(*nodes: _Expr) -> Iterator[_Expr]:
    stack = list(nodes)
    while stack:
        node = stack.pop()
        if node[0] in ("num", "var", "const"):
            yield node
        else:
            stack.extend(node[1:])


def _probes(names: list[str], anchors: set[float]) -> Iterator[_Env]:
    """Sample both signs independently, straddling the largest literal thresholds."""
    rng = Random(0x5A17C3E1)
    # Vary the denominator so floor(1000x) cannot agree with 1000x on a fixed grid.
    primes = (
        10007,
        10009,
        10037,
        10039,
        10061,
        10067,
        10069,
        10079,
        10091,
        10093,
        10099,
        10103,
    )
    for step in range(24):
        scale = (0.7, 3, 12, 40, 150)[step // 2 % 5]
        d = primes[step % len(primes)]
        yield {
            name: Fraction(
                round(d * scale * rng.uniform(0.23, 1.4))
                * (-1 if step % 2 and rng.getrandbits(1) else 1),
                d,
            )
            for name in names
        }
    for anchor in sorted(anchors, reverse=True)[:8]:
        for offset in (0.63, -0.63, 1.37, -1.37):
            # Include the opposite point too so each variable crosses both ±anchor.
            d = rng.choice(primes)
            point = {
                name: Fraction(
                    round((anchor + offset + rng.uniform(-0.1, 0.1)) * d)
                    * rng.choice((-1, 1)),
                    d,
                )
                for name in names
            }
            yield point
            yield {name: -x for name, x in point.items()}


def _samples(
    a: _Expr,
    b: _Expr,
    names: list[str],
    leaves: list[_Expr],
    deadline: float,
    *,
    inequality: bool,
) -> Iterator[tuple[_Value, _Value]]:
    anchors = {float(n[1]) for n in leaves if n[0] == "num" and 1 <= n[1] <= 1e6}
    explicit_i = ("const", "i") in leaves
    off_domain = []
    real = 0
    for env in _probes(names, anchors):
        try:
            x = _evaluate(a, env, deadline)
            y = _evaluate(b, env, deadline)
        except (ValueError, ArithmeticError):
            continue
        xi, yi = abs(x.imag) > _ABS_TOL, abs(y.imag) > _ABS_TOL
        if inequality and (xi or yi):
            continue
        if not explicit_i and xi and yi:
            off_domain.append((x, y))
            continue
        if not xi and not yi:
            real += 1
        yield x, y
    # Prefer the real domain across branch cuts (sqrt(x³) vs x^(3/2)),
    # but still compare genuinely complex formulas written without i (sqrt(-1)x).
    if real < 4:
        yield from off_domain


def _equivalent(a: _Expr, b: _Expr, deadline: float, relation: str = "") -> bool:
    """Compare values, or differences up to a nonzero (positive for inequalities) scale."""
    leaves = list(_leaves(a, b))
    names = sorted({n[1] for n in leaves if n[0] == "var"})
    if not names:
        x = _evaluate(a, {}, deadline)
        y = _evaluate(b, {}, deadline)
        rounding = 0
        if not (x.inexact or y.inexact) and x.real and y.real:
            rounding = max(_rounding(a), _rounding(b))
        if x.close(y, rounding):
            return True
        return relation == "=" and x.close(-y)

    decimal = any(n[0] == "num" and not n[2].isdigit() for n in leaves)
    inequality = relation in (">", "≥")
    ratio = None
    matched = zeros = 0
    for x, y in _samples(a, b, names, leaves, deadline, inequality=inequality):
        if not relation:
            tol = 0
            if decimal and not (x.inexact or y.inexact):
                tol = _REL_TOL * max(abs(x.real), abs(y.real))
            if not x.close(y, tol):
                return False
        elif not x.number or not y.number:
            if x.number != y.number:
                return False
            zeros += 1
            continue
        else:
            current = x.number / y.number
            if not current or (inequality and current.real <= 0):
                return False
            if isinstance(current, complex) and not cmath.isfinite(current):
                return False
            if ratio is None:
                ratio = current
            elif current != ratio and (
                not (x.inexact or y.inexact or (decimal and not inequality))
                or abs(current - ratio) > _REL_TOL * max(abs(current), abs(ratio))
            ):
                return False
        matched += 1
    return matched >= 4 or (not matched and zeros >= 4)


_MEMBERSHIP = re.compile(
    rf"^((?:[a-zA-Z]|\\(?:{'|'.join(sorted(_GREEK))}))(?:_(?:\{{[a-zA-Z0-9]+\}}|[a-zA-Z0-9]))?)\s*∈\s*"
)
_BASE = re.compile(r"([+-]?\d+)_(?:\{(\d+)\}|(\d+))")
_MATRIX = re.compile(r"\\begin\{((?:[pbBvV]|small)?matrix)\}(.*)\\end\{\1\}", re.DOTALL)
_ROW_SPACING = re.compile(
    r"^\[\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s*(?:pt|pc|in|bp|cm|mm|dd|cc|sp|em|ex|mu)\s*\]\s*",
    re.IGNORECASE,
)
_THOUSANDS = re.compile(r"(?<!\d)\d{1,3}(?:,\d{3})+(?!\d)")
_GROUPED_NUMBER = re.compile(r"(?<![\d.])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!\d)")
_ZERO_PADDED = re.compile(r"(?<![\d.])\d{1,3}(?:,\d{3})*,0\d{2}(?!\d)")
_RELATIONS = "=<>≤≥"


def _top_level(s: str, separators: str) -> Iterator[int]:
    depth = 0
    for i, char in enumerate(s):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif not depth and char in separators:
            yield i


def _split(s: str, sep: str) -> list[str]:
    if sep not in s:
        return [s.strip()]
    parts = []
    start = 0
    for i in _top_level(s, sep):
        parts.append(s[start:i].strip())
        start = i + 1
    parts.append(s[start:].strip())
    return parts


def _matrix(s: str) -> tuple[str, int, list[str]]:
    match = _MATRIX.fullmatch(s)
    if not match or r"\begin{" in match[2]:
        raise ValueError("invalid or nested matrix")
    kind = {"vmatrix": "det", "Vmatrix": "norm"}.get(match[1], "matrix")
    rows = match[2].strip().removesuffix(r"\\").split(r"\\")
    cells = []
    width = 0
    for i, row in enumerate(rows):
        if i:
            row = _ROW_SPACING.sub("", row.strip())
        columns = _split(row, "&")
        if not all(columns) or (i and len(columns) != width):
            raise ValueError("invalid matrix row")
        width = len(columns)
        cells.extend(columns)
    return kind, width, cells


def _items(s: str) -> tuple[str, list[str]]:
    """Distinguish ordered tuples/intervals from sets, lists and bare numbers."""
    is_set = s.startswith(r"\{") and s.endswith(r"\}")
    if is_set or (s[0] in "([" and s[-1] in ")]" and "," in s and _wrapped(s)):
        inner = (s[2:-2] if is_set else s[1:-1]).strip()
        # In (1,234) the comma separates items. In (1,234, 5) or (1,000,2,345)
        # a spaced separator or zero-padded group signals digit grouping.
        if _ZERO_PADDED.search(inner) or any(
            inner[i + 1 : i + 2].isspace() for i in _top_level(inner, ",")
        ):
            inner = _GROUPED_NUMBER.sub(lambda m: m[0].replace(",", ""), inner)
        parts = _split(inner, ",") if inner else []
        if is_set:
            return "set", parts
        if len(parts) > 1:
            return s[0] + s[-1], parts
    if "," in s:
        s = _THOUSANDS.sub(lambda m: m[0].replace(",", ""), s)
        parts = _split(s, ",")
        if len(parts) > 1:
            return "list", parts
    return ("pm" if "±" in s else "scalar"), [s]


_Compare = Callable[[str, str], bool]


def _unique(items: list[str], compare: _Compare) -> list[str]:
    """Expand ± inside grouped arithmetic as well as at the top level."""
    result = []
    for item in items:
        parts = item.split("±")
        if len(parts) > 4:
            raise ValueError("too many plus-minus branches")
        for signs in product((" + ", " - "), repeat=len(parts) - 1):
            variant = (
                parts[0] + "".join(sign + p for sign, p in zip(signs, parts[1:]))
            ).strip()
            if not any(compare(variant, other) for other in result):
                result.append(variant)
    return result


def _unordered(a: list[str], b: list[str], compare: _Compare, deadline: float) -> bool:
    """Find a one-to-one match. Overlapping rounding tolerances rule out greedy matching."""
    if len(a) != len(b):
        return False
    owner: dict[int, int] = {}

    @cache
    def neighbors(i: int) -> list[int]:
        return [j for j, item in enumerate(b) if compare(a[i], item)]

    def assign(i: int, seen: set[int]) -> bool:
        if time.monotonic() > deadline:
            raise TimeoutError
        for j in neighbors(i):
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or assign(owner[j], seen):
                owner[j] = i
                return True
        return False

    return all(assign(i, set()) for i in range(len(a)))


_Relation = tuple[str, _Expr, _Expr]


def _relations(s: str) -> list[_Relation]:
    """Parse each operand once, orienting inequalities in the same direction."""
    positions = list(_top_level(s, _RELATIONS))
    if not positions or (len(positions) > 1 and "=" in s):
        raise ValueError("expected an equation or inequality chain")
    left = _Parser(s[: positions[0]]).parse()
    result = []
    for i, end in zip(positions, positions[1:] + [len(s)]):
        right = _Parser(s[i + 1 : end]).parse()
        op = s[i]
        if op in "<≤":
            result.append((">" if op == "<" else "≥", right, left))
        else:
            result.append((op, left, right))
        left = right
    return result


def _same_relation(a: _Relation, b: _Relation, deadline: float) -> bool:
    op, x, y = a
    other, u, v = b
    if op != other:
        return False
    # Preserve rounding on individual operands before forming differences. For
    # symbolic inequalities require a positive scale even for tiny coefficients.
    if op == "=" or not any(n[0] == "var" for n in _leaves(x, y, u, v)):
        if _equivalent(x, u, deadline) and _equivalent(y, v, deadline):
            return True
        if op == "=" and _equivalent(x, v, deadline) and _equivalent(y, u, deadline):
            return True
    return _equivalent(("+", x, ("neg", y)), ("+", u, ("neg", v)), deadline, op)


def _unmarked(node: _Expr, marker: str) -> _Expr | None:
    if node[0] == "neg":
        inner = _unmarked(node[1], marker)
        return ("neg", inner) if inner else None
    if node[0] == marker and node[1][0] != marker:
        return node[1]
    return None


def _compare(a: str, b: str, deadline: float, depth: int = 0) -> bool:
    if time.monotonic() > deadline:
        raise TimeoutError
    if depth > _MAX_DEPTH or not a or not b:
        return False
    # Comparing tokens rather than removing spaces keeps 2 e + 3 distinct from 2e+3.
    if a == b or (
        "," not in a  # Space after a comma may distinguish lists from grouped digits.
        and "".join(a.split()) == "".join(b.split())
        and _TOKEN.findall(a) == _TOKEN.findall(b)
    ):
        return True

    def compare(left: str, right: str) -> bool:
        # Invalid pairings must not abort an unordered match with other candidates.
        try:
            return _compare(left, right, deadline, depth + 1)
        except (ValueError, ArithmeticError):
            return False

    if "∈" in a or "∈" in b:
        ma, mb = _MEMBERSHIP.match(a), _MEMBERSHIP.match(b)
        if (
            ma
            and mb
            and ma[1].strip("}").replace("{", "") != mb[1].strip("}").replace("{", "")
        ):
            return False
        if ma or mb:
            return compare(a[ma.end() :] if ma else a, b[mb.end() :] if mb else b)

    if a.startswith(r"\begin{") or b.startswith(r"\begin{"):
        kind, width, cells = _matrix(a)
        other, cols, items = _matrix(b)
        return (kind, width, len(cells)) == (other, cols, len(items)) and all(
            compare(x, y) for x, y in zip(cells, items)
        )
    if "∪" in a or "∪" in b:
        left, right = _split(a, "∪"), _split(b, "∪")
        if len(left) > 1 or len(right) > 1:
            return _unordered(left, right, compare, deadline)

    ka, left = _items(a)
    kb, right = _items(b)
    if ka != "scalar" or kb != "scalar":
        if ka[0] in "([" or kb[0] in "([":
            return (
                ka == kb
                and len(left) == len(right)
                and all(compare(x, y) for x, y in zip(left, right))
            )
        expand = "±" in a or "±" in b
        if "scalar" in (ka, kb) and (not expand or "set" in (ka, kb)):
            return False
        if "set" in (ka, kb) or expand:
            left, right = _unique(left, compare), _unique(right, compare)
        elif len(left) == len(right) and all(
            compare(x, y) for x, y in zip(left, right)
        ):
            return True
        return _unordered(left, right, compare, deadline)

    a, b = left[0], right[0]
    if any(op in a or op in b for op in _RELATIONS):
        # A single assignment can stand in for its value (x = 5 vs 5).
        if ("=" in a) != ("=" in b):
            equation, value = (a, b) if "=" in a else (b, a)
            if re.fullmatch(r"[a-zA-Z]\s*=[^=<>≤≥]+", equation) and not any(
                op in value for op in _RELATIONS
            ):
                return compare(equation.partition("=")[2].strip(), value)
            return False
        g, p = _relations(a), _relations(b)
        if len(g) != len(p):
            return False
        return all(_same_relation(x, y, deadline) for x, y in zip(g, p)) or (
            len(g) > 1
            and all(_same_relation(x, y, deadline) for x, y in zip(g, reversed(p)))
        )

    # For “write 555 in base 5”, accepting decimal equivalents would reward copying 555.
    ba, bb = _BASE.fullmatch(a), _BASE.fullmatch(b)
    if ba or bb:
        return (
            ba is not None
            and bb is not None
            and (ba[2] or ba[3]) == (bb[2] or bb[3])
            and len(ba[1]) <= 100
            and len(bb[1]) <= 100
            and int(ba[1]) == int(bb[1])
        )
    try:
        x = _Parser(a).parse()
        y = _Parser(b).parse()
        if _equivalent(x, y, deadline):
            return True
        for marker in ("%", "°"):
            if a.endswith(marker) != b.endswith(marker):
                marked, bare = (x, y) if a.endswith(marker) else (y, x)
                inner = _unmarked(marked, marker)
                if inner and _equivalent(inner, bare, deadline):
                    return True
    except (ValueError, ArithmeticError):
        return False
    return False


def compare_math_answers(
    gold: str, prediction: str, *, timeout_seconds: int = 5
) -> bool:
    """Compare two extracted math answer strings for mathematical equivalence."""
    if max(len(gold), len(prediction)) > _MAX_INPUT:
        return False
    deadline = time.monotonic() + max(0.1, float(timeout_seconds))
    try:
        a = _normalize(gold)
        b = a if prediction == gold else _normalize(prediction)
    except ValueError:
        a, b = _strip_delimiters(gold), _strip_delimiters(prediction)
        return bool(a) and _TOKEN.findall(a) == _TOKEN.findall(b)
    try:
        if _compare(a, b, deadline):
            return True
    except (RecursionError, TimeoutError, ValueError, ArithmeticError):
        return False

    # Case-fold prose only. A prediction cannot turn a variable into prose by
    # wrapping it in a text command, and sin x must remain distinct from sin X.
    words = a.lower().split()
    if (
        len(words) >= 2
        and words == b.lower().split()
        and all(w.isalpha() for w in words)
        and any(len(w) >= 4 for w in words)
        and not any(w in _FUNCTIONS or w in _GREEK for w in words)
    ):
        return True
    text = "".join(words)
    return (
        text.isalpha()
        and text == "".join(b.lower().split())
        and (
            text in _TEXT_ANSWERS
            or bool(re.search(r"\\(?:text|textrm|textbf|textit|mbox)\s*\{", gold))
        )
    )
