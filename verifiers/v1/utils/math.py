"""Self-contained pure-Python LaTeX math parser and equivalence verifier.

Covers standard math benchmark answers without external CAS dependencies:
- Exact arbitrary-precision `Fraction` evaluation for rational/integer arithmetic
- Deterministic signed multi-point complex evaluation for irrational & symbolic expressions
- LaTeX normalization (fractions, shorthand `\\frac12`/`\\sqrt2`, mixed numbers, roots,
  exponents, trig/inverse-trig, logs, factorials, binomials, floor/ceil/abs, degree markers,
  percentages, currencies, recognized unit annotations)
- Structural comparisons: matrices/vectors, intervals, `\\cup` unions, sets, tuples, `\\pm` pairs,
  comma lists, base-subscripted integers, membership prefixes, inequalities, and equations
  (including constant scalar multiples)
"""

from __future__ import annotations

import cmath
import math
import re
import time
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any

_MATH_MAX_EXACT_BITS = 4096
_MATH_MAX_INPUT = 4096
_MATH_MAX_DEPTH = 64
_MATH_MAX_NODES = 400
_MATH_PROBE_SEED = 0x5A17C3E1
_MATH_PROBE_POINTS = 12
_MATH_REL_TOL = 1e-6
_MATH_ABS_TOL = 1e-9

# Display / styling commands whose argument should be unwrapped directly.
_UNWRAP_CMDS = frozenset(
    {
        "text",
        "textbf",
        "textit",
        "textrm",
        "textsf",
        "texttt",
        "mathrm",
        "mathbf",
        "mathit",
        "mathcal",
        "mathbb",
        "mathfrak",
        "mathsf",
        "mathtt",
        "operatorname",
        "mbox",
        "hbox",
        "boxed",
        "fbox",
        "boldsymbol",
        "bm",
        "underline",
        "hat",
        "tilde",
        "vec",
        "pmod",
        "pod",
    }
)

# Spacing / sizing commands to drop completely.
_DROP_CMDS = frozenset(
    {
        "left",
        "right",
        "big",
        "Big",
        "bigg",
        "Bigg",
        "bigl",
        "bigr",
        "Bigl",
        "Bigr",
        "biggl",
        "biggr",
        "Biggl",
        "Biggr",
        "quad",
        "qquad",
        "enspace",
        "thinspace",
        "medspace",
        "thickspace",
        "hspace",
        "vspace",
        "phantom",
        "displaystyle",
        "textstyle",
        "scriptstyle",
        "scriptscriptstyle",
        "limits",
        "nolimits",
        "!",
        ",",
        ";",
        ":",
        " ",
    }
)

_CONST_NAMES: dict[str, complex] = {
    "pi": complex(math.pi),
    "e": complex(math.e),
    "i": 1j,
    "infty": complex(math.inf),
    "inf": complex(math.inf),
    "infinity": complex(math.inf),
}

_UNARY_FUNCS: dict[str, str] = {
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "cot": "cot",
    "sec": "sec",
    "csc": "csc",
    "arcsin": "asin",
    "arccos": "acos",
    "arctan": "atan",
    "asin": "asin",
    "acos": "acos",
    "atan": "atan",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "ln": "ln",
    "log": "log10",
    "lg": "log10",
    "exp": "exp",
    "sqrt": "sqrt",
    "abs": "abs",
    "floor": "floor",
    "ceil": "ceil",
}

_GREEK_VARS = frozenset(
    {
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "varepsilon",
        "zeta",
        "eta",
        "theta",
        "vartheta",
        "iota",
        "kappa",
        "lambda",
        "mu",
        "nu",
        "xi",
        "rho",
        "sigma",
        "tau",
        "upsilon",
        "phi",
        "varphi",
        "chi",
        "psi",
        "omega",
    }
)

_NON_MUL_CMDS = frozenset({"pm", "mp", "le", "ge", "ne", "cup", "rfloor", "rceil"})
_TRIG_LOG_FUNCS = frozenset(
    {
        "sin",
        "cos",
        "tan",
        "cot",
        "sec",
        "csc",
        "asin",
        "acos",
        "atan",
        "sinh",
        "cosh",
        "tanh",
        "ln",
        "log10",
        "exp",
    }
)
_TEXT_ANSWER_WORDS = frozenset(
    {
        "yes",
        "no",
        "true",
        "false",
        "none",
        "null",
        "undefined",
        "indeterminate",
        "impossible",
        "infinite",
        "infinity",
        "finite",
        "diverges",
        "divergent",
        "converges",
        "convergent",
        "increasing",
        "decreasing",
        "constant",
        "linear",
        "quadratic",
        "exponential",
        "parallel",
        "perpendicular",
        "convex",
        "concave",
        "rational",
        "irrational",
        "prime",
        "composite",
        "symmetric",
        "asymmetric",
        "continuous",
        "discontinuous",
        "differentiable",
        "bounded",
        "unbounded",
        "open",
        "closed",
        "unique",
        "greater",
        "less",
        "larger",
        "smaller",
        "maximum",
        "minimum",
        "ok",
        "na",
        "even",
        "odd",
        "both",
        "neither",
        "all",
        "always",
        "never",
        "sometimes",
        "valid",
        "invalid",
        "equal",
        "positive",
        "negative",
        "zero",
        "north",
        "south",
        "east",
        "west",
        "left",
        "right",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    }
)
_PM_CMD_RE = re.compile(r"\\pm(?![a-zA-Z])")
_CONTAINER_THOUSANDS_RE = re.compile(r"(?<![\d.])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!\d)")
_ZERO_PADDED_THOUSANDS_RE = re.compile(r"(?<![\d.])\d{1,3}(?:,\d{3})*,0\d{2}(?!\d)")

_UNIT_WORDS = (
    r"(?:degrees?|deg|radians?|rad|meters?|metres?|centimeters?|centimetres?|"
    r"millimeters?|millimetres?|kilometers?|kilometres?|cm|mm|km|kg|mg|lb|lbs|oz|"
    r"feet|ft|inches?|miles?|mi|mph|km/h|m/s|"
    r"seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?|"
    r"dollars?|cents?|percent|"
    r"units?|square\s+units?|cubic\s+units?|sq\.?\s*units?)"
)
_TEXT_UNIT_WORDS = rf"(?:{_UNIT_WORDS}|m|g|s|in)"

_SHORTHAND_FRAC_RE = re.compile(r"\\frac\s*([0-9a-zA-Z])([0-9a-zA-Z])")
_SHORTHAND_SQRT_RE = re.compile(r"\\sqrt([0-9a-zA-Z])")
_THIN_SPACE_THOUSANDS_RE = re.compile(r",\s*\\!\s*(?=\d{3}(?!\d))")
_THOUSANDS_RE = re.compile(r"(?<!\d)(\d{1,3}(?:,\d{3})+)(?!\d)")
_CURRENCY_RE = re.compile(r"(?:\\\$|\$)")
_PERCENT_CMD_RE = re.compile(r"\\%")
_DEGREE_CMD_RE = re.compile(r"\^\s*\{\s*\\circ\s*\}|\^\s*\\circ")
_LEADING_EQ_RE = re.compile(r"^[a-zA-Z]\s*=\s*")
_GREEK_ALT = "|".join(sorted(_GREEK_VARS, key=len, reverse=True))
_LEADING_IN_RE = re.compile(
    rf"^((?:[a-zA-Z]|\\(?:{_GREEK_ALT})(?![a-zA-Z]))(?:_(?:\{{[a-zA-Z0-9]+\}}|[a-zA-Z0-9]))?)\s*\\in(?![a-zA-Z])\s*"
)
_BASE_SUBSCRIPT_RE = re.compile(r"^([+-]?\d+)_(?:\{(\d+)\}|(\d+))$")
_MATRIX_ENV_RE = re.compile(
    r"^\\begin\{((?:p|b|B|v|V|small)?matrix)\}(.*)\\end\{\1\}$",
    re.DOTALL,
)
_MATRIX_ROW_OPT_RE = re.compile(
    r"^\[\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s*(?:pt|pc|in|bp|cm|mm|dd|cc|sp|em|ex|mu)\s*\]\s*",
    re.IGNORECASE,
)
_TEXT_WRAPPER_RE = re.compile(r"\\(?:text|textrm|textbf|textit|mbox)\s*\{")
_TEXT_UNIT_SUFFIX_RE = re.compile(
    rf"(?<=[0-9)}}\]|%°])(?:\s|\\,|\\;|\\:|\\!|\\quad|\\qquad)*(?:\\text|\\mathrm|\\mbox|\\operatorname)\s*\{{\s*{_TEXT_UNIT_WORDS}\.?\s*\}}(?:\s*\^\s*(?:\{{[23]\}}|[23]))?\s*$",
    re.IGNORECASE,
)
_BARE_UNIT_SUFFIX_RE = re.compile(
    rf"\s+{_UNIT_WORDS}\.?(?:\s*\^\s*(?:\{{[23]\}}|[23]))?\s*$",
    re.IGNORECASE,
)

_Expr = tuple[Any, ...]


class _MathParseError(ValueError):
    """Raised when a LaTeX math expression cannot be parsed or evaluated."""


def _strip_tex_delimiters(text: str) -> str:
    s = text.strip()
    while True:
        prev = s
        if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
            s = s[2:-2].strip()
        elif s.startswith("$") and s.endswith("$") and len(s) >= 2:
            s = s[1:-1].strip()
        elif (
            s.startswith(r"\(")
            and s.endswith(r"\)")
            and len(s) >= 4
            or s.startswith(r"\[")
            and s.endswith(r"\]")
            and len(s) >= 4
        ):
            s = s[2:-2].strip()
        if s == prev:
            break
    return s.rstrip(".").strip()


def _unwrap_brace_group(text: str, pos: int) -> tuple[str, int]:
    """Read a `{...}` group starting at `pos` (where `text[pos] == '{'`)."""
    depth = 0
    for idx in range(pos, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[pos + 1 : idx], idx + 1
    raise _MathParseError("unclosed brace group")


def _normalize_latex(raw: str) -> str:
    s = _strip_tex_delimiters(raw)
    if not s or len(s) > _MATH_MAX_INPUT:
        raise _MathParseError("empty or oversized expression")

    # Replace unicode math symbols before scanning.
    s = (
        s.replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
        .replace("×", r"\cdot ")
        .replace("·", r"\cdot ")
        .replace("÷", "/")
        .replace("π", r"\pi ")
        .replace("∞", r"\infty ")
        .replace("√", r"\sqrt")
        .replace("≤", r"\le ")
        .replace("≥", r"\ge ")
        .replace("±", r"\pm ")
        .replace("∈", r"\in ")
    )

    # Strip recognized trailing unit annotations like `\text{ cm}` or ` meters`.
    s = _TEXT_UNIT_SUFFIX_RE.sub("", s).strip()
    s = _BARE_UNIT_SUFFIX_RE.sub("", s).strip()

    # Strip currency markers (`$50` or `\$50`) and normalize `\%` -> `%`.
    s = _CURRENCY_RE.sub("", s)
    s = _PERCENT_CMD_RE.sub("%", s)
    # Preserve degree markers as a postfix `°` operator so `\sin(90^\circ)` converts
    # to radians during evaluation rather than colliding with `\sin(90)`.
    s = _DEGREE_CMD_RE.sub("°", s)

    # Collapse negative-thin-space thousands separators (`10,\!080`, `11,\! 111`) -> `10,080`.
    s = _THIN_SPACE_THOUSANDS_RE.sub(",", s)

    # Normalize `\dfrac`, `\tfrac`, `\cfrac` -> `\frac`; `\dbinom`, `\tbinom` -> `\binom`
    # before shorthand expansion so `\dfrac9{19}` and `\dfrac 59` normalize cleanly.
    s = re.sub(r"\\(?:d|t|c)frac(?![a-zA-Z])", r"\\frac", s)
    s = re.sub(r"\\(?:d|t)binom(?![a-zA-Z])", r"\\binom", s)

    # Expand shorthand `\frac12` / `\frac 59` -> `\frac{1}{2}` and `\sqrt2` -> `\sqrt{2}`.
    s = _SHORTHAND_FRAC_RE.sub(r"\\frac{\1}{\2}", s)
    s = _SHORTHAND_SQRT_RE.sub(r"\\sqrt{\1}", s)

    # Normalize inequality command aliases (`\leq`/`\leqslant` -> `\le`, etc.).
    s = re.sub(r"\\(?:leq|leqslant)(?![a-zA-Z])", r"\\le", s)
    s = re.sub(r"\\(?:geq|geqslant)(?![a-zA-Z])", r"\\ge", s)
    s = re.sub(r"\\neq(?![a-zA-Z])", r"\\ne", s)

    # Replace `\cdot`, `\times`, `\ast` with `*` and `\div` with `/`.
    s = re.sub(r"\\(?:cdot|times|ast)(?![a-zA-Z])", " * ", s)
    s = re.sub(r"\\div(?![a-zA-Z])", " / ", s)

    # Normalize `\langle`/`\rangle` and keep `\lvert`/`\rvert` distinct so nested
    # absolute-value bars like `\lvert 2\lvert x \rvert \rvert` parse unambiguously.
    s = re.sub(r"\\lvert(?![a-zA-Z])", "⟪", s)
    s = re.sub(r"\\rvert(?![a-zA-Z])", "⟫", s)
    s = re.sub(r"\\langle(?![a-zA-Z])", "(", s)
    s = re.sub(r"\\rangle(?![a-zA-Z])", ")", s)

    s = _unwrap_and_drop_cmds(s).strip()
    while (
        len(s) >= 2
        and s[0] == "{"
        and s[-1] == "}"
        and not s.endswith(r"\}")
        and _is_single_wrapped(s)
    ):
        s = s[1:-1].strip()
    s = _BARE_UNIT_SUFFIX_RE.sub("", s).strip()
    return s


def _unwrap_and_drop_cmds(s: str, depth: int = 0) -> str:
    """Unwrap styling commands (`\\text{...}`, `\\mathrm{...}`, `\\boxed{...}`) and drop spacing/sizing."""
    if depth > _MATH_MAX_DEPTH:
        raise _MathParseError("too deeply nested")
    out: list[str] = []
    idx = 0
    n = len(s)
    while idx < n:
        ch = s[idx]
        if ch == "\\":
            if idx + 1 >= n:
                break
            nxt = s[idx + 1]
            if nxt == "\\":
                # Preserve LaTeX row breaks `\\` (e.g. inside matrix environments).
                out.append(r"\\")
                idx += 2
                continue
            if nxt in "{}$%&_":
                if nxt in "{}":
                    out.append("\\" + nxt)
                idx += 2
                continue
            if nxt in "!,;: ":
                out.append(" ")
                idx += 2
                continue
            end = idx + 1
            while end < n and s[end].isalpha():
                end += 1
            cmd = s[idx + 1 : end]
            if cmd in _DROP_CMDS:
                if cmd in {"hspace", "vspace", "phantom"}:
                    j = end
                    while j < n and s[j].isspace():
                        j += 1
                    if j < n and s[j] == "{":
                        _, j = _unwrap_brace_group(s, j)
                        idx = j
                        continue
                out.append(" ")
                idx = end
                continue
            if cmd in _UNWRAP_CMDS:
                j = end
                while j < n and s[j].isspace():
                    j += 1
                if j < n and s[j] == "{":
                    inner, j = _unwrap_brace_group(s, j)
                    out.append(" ")
                    out.append(_unwrap_and_drop_cmds(inner, depth + 1))
                    out.append(" ")
                    idx = j
                    continue
                out.append(" ")
                idx = end
                continue
            out.append("\\" + cmd)
            idx = end
            continue
        out.append(ch)
        idx += 1

    return "".join(out)


def _strip_thousands(s: str) -> str:
    """Strip thousands-separator commas (`1,234,567` -> `1234567`) on non-container expressions."""
    return _THOUSANDS_RE.sub(lambda m: m.group(1).replace(",", ""), s)


_WS_TOKEN_BOUNDARY_RE = re.compile(
    r"(?:\d\s+\d|[0-9.]\s+[eE]\s*[+-]?\s*\d|[0-9.][eE]\s+[+-]?\s*\d|[0-9.][eE][+-]\s+\d|[a-zA-Z]\s+[a-zA-Z])"
)


def _strip_ws(s: str) -> str:
    return re.sub(r"\s+", "", s)


def _same_normalized_text(a: str, b: str) -> bool:
    """Fast-path equality that rejects whitespace removals which would merge distinct tokens.

    For example, `2 e + 3` (`2 * e + 3`) must not collapse into `2e+3` (`2000`), and
    `s i n x` must not collapse into `sinx`.
    """
    if a == b:
        return True
    if _strip_ws(a) != _strip_ws(b):
        return False
    return not (_WS_TOKEN_BOUNDARY_RE.search(a) or _WS_TOKEN_BOUNDARY_RE.search(b))


class _Token:
    __slots__ = ("kind", "value")

    def __init__(self, kind: str, value: str) -> None:
        self.kind = kind
        self.value = value


def _tokenize_math(s: str) -> list[_Token]:
    tokens: list[_Token] = []
    idx = 0
    n = len(s)
    while idx < n:
        ch = s[idx]
        if ch.isspace():
            idx += 1
            continue
        if ch.isdigit() or (ch == "." and idx + 1 < n and s[idx + 1].isdigit()):
            start = idx
            seen_dot = ch == "."
            idx += 1
            while idx < n:
                c = s[idx]
                if c.isdigit():
                    idx += 1
                elif c == "." and not seen_dot:
                    seen_dot = True
                    idx += 1
                else:
                    break
            if idx < n and s[idx] in "eE":
                j = idx + 1
                if j < n and s[j] in "+-":
                    j += 1
                if j < n and s[j].isdigit():
                    while j < n and s[j].isdigit():
                        j += 1
                    idx = j
            tokens.append(_Token("NUM", s[start:idx]))
            continue
        if ch == "\\":
            if idx + 1 < n and s[idx + 1] in "{}":
                tokens.append(_Token("SETBRACE", s[idx + 1]))
                idx += 2
                continue
            end = idx + 1
            while end < n and s[end].isalpha():
                end += 1
            cmd = s[idx + 1 : end]
            if not cmd:
                raise _MathParseError(f"bare backslash at {idx}")
            tokens.append(_Token("CMD", cmd))
            idx = end
            continue
        if ch.isalpha():
            start = idx
            while idx < n and s[idx].isalpha():
                idx += 1
            word = s[start:idx]
            low = word.lower()
            if word in _UNARY_FUNCS or word in _CONST_NAMES or word in {"inf", "nan"}:
                tokens.append(_Token("WORD", word))
            elif low in _TEXT_ANSWER_WORDS:
                tokens.append(_Token("WORD", low))
            else:
                for letter in word:
                    tokens.append(_Token("VAR", letter))
            continue
        if ch in "+-*/^_(),[]{}|%!=":
            tokens.append(_Token(ch, ch))
            idx += 1
            continue
        if ch == "⟪":
            tokens.append(_Token("LBAR", "⟪"))
            idx += 1
            continue
        if ch == "⟫":
            tokens.append(_Token("RBAR", "⟫"))
            idx += 1
            continue
        if ch == "°":
            tokens.append(_Token("DEG", "°"))
            idx += 1
            continue
        raise _MathParseError(f"unexpected character {ch!r}")
    tokens.append(_Token("EOF", ""))
    return tokens


class _MathParser:
    def __init__(self, tokens: list[_Token], deadline: float) -> None:
        self.tokens = tokens
        self.pos = 0
        self.deadline = deadline
        self.nodes = 0
        self.abs_depth = 0

    def _tick(self, depth: int) -> None:
        if depth > _MATH_MAX_DEPTH:
            raise _MathParseError("expression too deeply nested")
        self.nodes += 1
        if self.nodes > _MATH_MAX_NODES:
            raise _MathParseError("expression too large")
        if time.monotonic() > self.deadline:
            raise _MathParseError("timeout")

    def peek(self, offset: int = 0) -> _Token:
        idx = self.pos + offset
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def consume(self, expected: str | None = None) -> _Token:
        tok = self.peek()
        if expected is not None and tok.kind != expected:
            raise _MathParseError(f"expected {expected!r}, got {tok.kind!r}")
        self.pos += 1
        return tok

    def parse(self) -> _Expr:
        expr = self.parse_add(0)
        if self.peek().kind != "EOF":
            raise _MathParseError(f"trailing token {self.peek().value!r}")
        return expr

    def parse_add(self, depth: int) -> _Expr:
        self._tick(depth)
        left = self.parse_mul(depth + 1)
        while self.peek().kind in ("+", "-"):
            self._tick(depth)
            op = self.consume().kind
            right = self.parse_mul(depth + 1)
            left = (op, left, right)
        return left

    def _starts_implicit_mul(self, tok: _Token) -> bool:
        if tok.kind in ("NUM", "VAR", "WORD", "(", "{", "[", "LBAR"):
            return True
        if tok.kind == "|":
            return self.abs_depth == 0
        return tok.kind == "CMD" and tok.value not in _NON_MUL_CMDS

    def _starts_func_arg_mul(self, tok: _Token) -> bool:
        if (
            tok.kind in ("WORD", "CMD")
            and _UNARY_FUNCS.get(tok.value, tok.value) in _TRIG_LOG_FUNCS
        ):
            return False
        return self._starts_implicit_mul(tok)

    def _parse_func_arg(self, depth: int) -> _Expr:
        """Parse an ungrouped function argument like `\\sin 2\\pi` or `\\cos 2x`.

        Groups implicit products (`2\\pi`, `2x`, `\\pi x`) while stopping before
        explicit `*`/`/` or another trig/log call (`\\sin x \\cos x`, `\\sin x / 2`).
        """
        self._tick(depth)
        left = self.parse_unary(depth + 1)
        while self._starts_func_arg_mul(self.peek()):
            self._tick(depth)
            right = self.parse_power(depth + 1)
            left = ("*", left, right)
        return left

    def parse_mul(self, depth: int) -> _Expr:
        self._tick(depth)
        left = self.parse_unary(depth + 1)
        while True:
            tok = self.peek()
            if tok.kind in ("*", "/"):
                self._tick(depth)
                op = self.consume().kind
                right = self.parse_unary(depth + 1)
                left = (op, left, right)
            elif self._starts_implicit_mul(tok):
                self._tick(depth)
                # Mixed numbers like `2 \frac{1}{3}` or `-2 \frac{1}{3}` mean `±(2 + 1/3)`
                # when a bare integer precedes a purely numeric positive fraction.
                if tok.kind == "CMD" and tok.value == "frac":
                    right = self.parse_power(depth + 1)
                    is_num_frac = (
                        right[0] == "/"
                        and right[1][0] == "num"
                        and right[2][0] == "num"
                        and right[1][1] > 0
                        and right[2][1] > 0
                    )
                    if is_num_frac and left[0] == "num" and left[1].is_integer():
                        left = ("+", left, right)
                    elif (
                        is_num_frac
                        and left[0] == "neg"
                        and left[1][0] == "num"
                        and left[1][1].is_integer()
                    ):
                        left = ("neg", ("+", left[1], right))
                    else:
                        left = ("*", left, right)
                else:
                    right = self.parse_power(depth + 1)
                    left = ("*", left, right)
            else:
                break
        return left

    def parse_unary(self, depth: int) -> _Expr:
        self._tick(depth)
        tok = self.peek()
        if tok.kind == "+":
            self.consume()
            return self.parse_unary(depth + 1)
        if tok.kind == "-":
            self.consume()
            return ("neg", self.parse_unary(depth + 1))
        return self.parse_power(depth + 1)

    def parse_power(self, depth: int) -> _Expr:
        self._tick(depth)
        base = self.parse_postfix(depth + 1)
        if self.peek().kind == "^":
            self.consume()
            exp = self.parse_unary(depth + 1)
            return ("^", base, exp)
        return base

    def parse_postfix(self, depth: int) -> _Expr:
        self._tick(depth)
        node = self.parse_atom(depth + 1)
        cur_depth = depth
        while True:
            tok = self.peek()
            if tok.kind == "!":
                cur_depth += 1
                self._tick(cur_depth)
                self.consume()
                if self.peek().kind == "!":
                    self.consume()
                    if self.peek().kind == "!":
                        raise _MathParseError("multifactorial not supported")
                    node = ("dfact", node)
                else:
                    node = ("fact", node)
            elif tok.kind == "%":
                cur_depth += 1
                self._tick(cur_depth)
                self.consume()
                node = ("/", node, ("num", 100.0, "100"))
            elif tok.kind == "DEG":
                cur_depth += 1
                self._tick(cur_depth)
                self.consume()
                node = ("*", node, ("/", ("const", "pi"), ("num", 180.0, "180")))
            else:
                break
        return node

    def _parse_group_or_atom(self, depth: int) -> _Expr:
        self._tick(depth)
        if self.peek().kind == "{":
            self.consume("{")
            inner = self.parse_add(depth + 1)
            self.consume("}")
            return inner
        return self.parse_atom(depth + 1)

    def _parse_func_call(self, fname: str, depth: int) -> _Expr:
        self._tick(depth)
        base_expr: _Expr | None = None
        if fname in {"log10", "ln"} and self.peek().kind == "_":
            self.consume("_")
            base_expr = self._parse_group_or_atom(depth + 1)

        power_expr: _Expr | None = None
        if self.peek().kind == "^":
            self.consume("^")
            power_expr = self._parse_group_or_atom(depth + 1)

        if self.peek().kind == "(":
            self.consume("(")
            arg = self.parse_add(depth + 1)
            self.consume(")")
        elif self.peek().kind == "{":
            self.consume("{")
            arg = self.parse_add(depth + 1)
            self.consume("}")
        else:
            arg = self._parse_func_arg(depth + 1)

        if base_expr is not None:
            call: _Expr = ("logbase", arg, base_expr)
        else:
            call = ("func", fname, arg)

        if power_expr is not None:
            if (
                fname in {"sin", "cos", "tan"}
                and power_expr[0] == "neg"
                and power_expr[1][0] == "num"
                and power_expr[1][1] == 1.0
            ):
                return ("func", "a" + fname, arg)
            return ("^", call, power_expr)
        return call

    def _parse_var_subscript(self, name: str) -> str:
        if self.peek().kind != "_":
            return name
        self.consume("_")
        if self.peek().kind == "{":
            self.consume("{")
            parts: list[str] = []
            while self.peek().kind not in ("}", "EOF"):
                parts.append(self.consume().value)
            self.consume("}")
            return f"{name}_{''.join(parts)}"
        return f"{name}_{self.consume().value}"

    def parse_atom(self, depth: int) -> _Expr:
        self._tick(depth)
        tok = self.peek()
        if tok.kind == "NUM":
            self.consume()
            return ("num", float(tok.value), tok.value)
        if tok.kind == "VAR":
            self.consume()
            name = self._parse_var_subscript(tok.value)
            if name in _CONST_NAMES:
                return ("const", name)
            return ("var", name)
        if tok.kind == "WORD":
            self.consume()
            if tok.value in _CONST_NAMES:
                return ("const", tok.value)
            if tok.value in _UNARY_FUNCS:
                return self._parse_func_call(_UNARY_FUNCS[tok.value], depth + 1)
            raise _MathParseError(f"unknown word {tok.value!r}")
        if tok.kind == "CMD":
            cmd = self.consume().value
            if cmd == "frac":
                num = self._parse_group_or_atom(depth + 1)
                den = self._parse_group_or_atom(depth + 1)
                return ("/", num, den)
            if cmd == "binom":
                n_expr = self._parse_group_or_atom(depth + 1)
                k_expr = self._parse_group_or_atom(depth + 1)
                return ("binom", n_expr, k_expr)
            if cmd == "sqrt":
                if self.peek().kind == "[":
                    self.consume("[")
                    root_n = self.parse_add(depth + 1)
                    self.consume("]")
                    rad = self._parse_group_or_atom(depth + 1)
                    return ("nthroot", rad, root_n)
                rad = self._parse_group_or_atom(depth + 1)
                return ("func", "sqrt", rad)
            if cmd == "lfloor":
                inner = self.parse_add(depth + 1)
                end_tok = self.consume("CMD")
                if end_tok.value != "rfloor":
                    raise _MathParseError("expected \\rfloor")
                return ("func", "floor", inner)
            if cmd == "lceil":
                inner = self.parse_add(depth + 1)
                end_tok = self.consume("CMD")
                if end_tok.value != "rceil":
                    raise _MathParseError("expected \\rceil")
                return ("func", "ceil", inner)
            if cmd in _CONST_NAMES:
                return ("const", cmd)
            if cmd in _UNARY_FUNCS:
                return self._parse_func_call(_UNARY_FUNCS[cmd], depth + 1)
            if cmd in _GREEK_VARS:
                return ("var", self._parse_var_subscript(cmd))
            raise _MathParseError(f"unsupported command \\{cmd}")
        if tok.kind == "(":
            self.consume("(")
            inner = self.parse_add(depth + 1)
            self.consume(")")
            return inner
        if tok.kind == "[":
            self.consume("[")
            inner = self.parse_add(depth + 1)
            self.consume("]")
            return inner
        if tok.kind == "{":
            self.consume("{")
            inner = self.parse_add(depth + 1)
            self.consume("}")
            return inner
        if tok.kind == "LBAR":
            self.consume("LBAR")
            inner = self.parse_add(depth + 1)
            self.consume("RBAR")
            return ("func", "abs", inner)
        if tok.kind == "|":
            self.consume("|")
            self.abs_depth += 1
            try:
                inner = self.parse_add(depth + 1)
                self.consume("|")
            finally:
                self.abs_depth -= 1
            return ("func", "abs", inner)
        raise _MathParseError(f"unexpected token {tok.kind!r} ({tok.value!r})")


def _collect_ast_info(node: _Expr, vars_out: set[str], nums_out: set[float]) -> bool:
    has_imag = False
    stack: list[_Expr] = [node]
    while stack:
        cur = stack.pop()
        tag = cur[0]
        if tag == "var":
            vars_out.add(cur[1])
        elif tag == "num":
            val = cur[1]
            if math.isfinite(val) and abs(val) <= 1e6:
                nums_out.add(abs(val))
        elif tag == "const" and cur[1] == "i":
            has_imag = True
        elif tag in ("neg", "fact", "dfact"):
            stack.append(cur[1])
        elif tag == "func":
            stack.append(cur[2])
        elif tag in ("+", "-", "*", "/", "^", "binom", "nthroot", "logbase"):
            stack.append(cur[1])
            stack.append(cur[2])
    return has_imag


def _double_factorial(n: int) -> int:
    res = 1
    for k in range(n, 1, -2):
        res *= k
    return res


def _eval_expr(node: _Expr, env: dict[str, complex], deadline: float) -> complex:
    if time.monotonic() > deadline:
        raise _MathParseError("evaluation timeout")
    tag = node[0]
    if tag == "num":
        if not math.isfinite(node[1]):
            raise _MathParseError("numeric literal out of float range")
        return complex(node[1])
    if tag == "const":
        return _CONST_NAMES[node[1]]
    if tag == "var":
        return env[node[1]]
    if tag == "neg":
        return -_eval_expr(node[1], env, deadline)
    if tag == "fact":
        val = _eval_expr(node[1], env, deadline)
        if abs(val.imag) > 1e-9 or val.real < 0 or val.real > 170:
            raise _MathParseError("factorial out of domain")
        rounded = round(val.real)
        if abs(val.real - rounded) > 1e-9:
            return complex(math.gamma(val.real + 1.0))
        return complex(float(math.factorial(rounded)))
    if tag == "dfact":
        val = _eval_expr(node[1], env, deadline)
        if abs(val.imag) > 1e-9 or val.real < -1 or val.real > 300:
            raise _MathParseError("double factorial out of domain")
        rounded = round(val.real)
        if abs(val.real - rounded) > 1e-9:
            raise _MathParseError("non-integer double factorial")
        return complex(float(_double_factorial(rounded)))
    if tag == "+":
        return _eval_expr(node[1], env, deadline) + _eval_expr(node[2], env, deadline)
    if tag == "-":
        return _eval_expr(node[1], env, deadline) - _eval_expr(node[2], env, deadline)
    if tag == "*":
        return _eval_expr(node[1], env, deadline) * _eval_expr(node[2], env, deadline)
    if tag == "/":
        num = _eval_expr(node[1], env, deadline)
        den = _eval_expr(node[2], env, deadline)
        if den == 0:
            raise _MathParseError("division by zero")
        return num / den
    if tag == "^":
        base = _eval_expr(node[1], env, deadline)
        exp = _eval_expr(node[2], env, deadline)
        if abs(exp.real) > 1000 or abs(exp.imag) > 1000:
            raise _MathParseError("exponent too large")
        if base == 0 and exp.real < 0:
            raise _MathParseError("zero to negative power")
        if abs(base.imag) < 1e-12 and abs(exp.imag) < 1e-12 and base.real < 0:
            frac = Fraction(exp.real).limit_denominator(1000)
            if abs(exp.real - float(frac)) < 1e-11 and frac.denominator % 2 == 1:
                mag = (-base.real) ** exp.real
                return complex(-mag if frac.numerator % 2 == 1 else mag)
        return base**exp
    if tag == "nthroot":
        rad = _eval_expr(node[1], env, deadline)
        root_n = _eval_expr(node[2], env, deadline)
        if root_n == 0:
            raise _MathParseError("zeroth root")
        if (
            abs(rad.imag) < 1e-12
            and abs(root_n.imag) < 1e-12
            and rad.real < 0
            and abs(root_n.real - round(root_n.real)) < 1e-12
            and round(root_n.real) % 2 == 1
        ):
            return complex(-((-rad.real) ** (1.0 / root_n.real)))
        return rad ** (1.0 / root_n)
    if tag == "binom":
        n_val = _eval_expr(node[1], env, deadline)
        k_val = _eval_expr(node[2], env, deadline)
        if (
            abs(n_val.imag) > 1e-9
            or abs(k_val.imag) > 1e-9
            or n_val.real > 170
            or k_val.real < 0
            or k_val.real > n_val.real
        ):
            raise _MathParseError("binom out of domain")
        ni, ki = round(n_val.real), round(k_val.real)
        if abs(n_val.real - ni) > 1e-9 or abs(k_val.real - ki) > 1e-9:
            raise _MathParseError("non-integer binom")
        return complex(float(math.comb(ni, ki)))
    if tag == "logbase":
        arg = _eval_expr(node[1], env, deadline)
        base = _eval_expr(node[2], env, deadline)
        if arg == 0 or base in (0, 1):
            raise _MathParseError("invalid log argument")
        return cmath.log(arg) / cmath.log(base)
    if tag == "func":
        fname = node[1]
        arg = _eval_expr(node[2], env, deadline)
        if fname == "sin":
            return cmath.sin(arg)
        if fname == "cos":
            return cmath.cos(arg)
        if fname == "tan":
            return cmath.tan(arg)
        if fname == "cot":
            t = cmath.tan(arg)
            if t == 0:
                raise _MathParseError("cot pole")
            return 1.0 / t
        if fname == "sec":
            c = cmath.cos(arg)
            if c == 0:
                raise _MathParseError("sec pole")
            return 1.0 / c
        if fname == "csc":
            s = cmath.sin(arg)
            if s == 0:
                raise _MathParseError("csc pole")
            return 1.0 / s
        if fname == "asin":
            return cmath.asin(arg)
        if fname == "acos":
            return cmath.acos(arg)
        if fname == "atan":
            return cmath.atan(arg)
        if fname == "sinh":
            return cmath.sinh(arg)
        if fname == "cosh":
            return cmath.cosh(arg)
        if fname == "tanh":
            return cmath.tanh(arg)
        if fname == "ln":
            if arg == 0:
                raise _MathParseError("ln(0)")
            return cmath.log(arg)
        if fname == "log10":
            if arg == 0:
                raise _MathParseError("log(0)")
            return cmath.log10(arg)
        if fname == "exp":
            if arg.real > 700:
                raise _MathParseError("exp overflow")
            return cmath.exp(arg)
        if fname == "sqrt":
            return cmath.sqrt(arg)
        if fname == "abs":
            return complex(abs(arg))
        if fname == "floor":
            if abs(arg.imag) > 1e-9:
                raise _MathParseError("complex floor")
            return complex(math.floor(arg.real))
        if fname == "ceil":
            if abs(arg.imag) > 1e-9:
                raise _MathParseError("complex ceil")
            return complex(math.ceil(arg.real))
    raise _MathParseError(f"cannot evaluate node {tag!r}")


def _complex_close(a: complex, b: complex) -> bool:
    if cmath.isnan(a) or cmath.isnan(b):
        return False
    if cmath.isinf(a) or cmath.isinf(b):
        return a == b
    try:
        return abs(a - b) <= max(_MATH_ABS_TOL, _MATH_REL_TOL * max(abs(a), abs(b)))
    except OverflowError:
        return False


def _parse_expr(norm: str, deadline: float) -> _Expr:
    tokens = _tokenize_math(_strip_thousands(norm))
    return _MathParser(tokens, deadline).parse()


def _exact_fits(val: Fraction) -> bool:
    return (
        val.numerator.bit_length() <= _MATH_MAX_EXACT_BITS
        and val.denominator.bit_length() <= _MATH_MAX_EXACT_BITS
    )


def _eval_exact(
    node: _Expr, deadline: float, env: dict[str, Fraction] | None = None
) -> Fraction | None:
    """Evaluate a pure rational expression with bounded exact precision, or return None."""
    if time.monotonic() > deadline:
        raise _MathParseError("evaluation timeout")
    tag = node[0]
    if tag == "var":
        if env is None or node[1] not in env:
            return None
        return env[node[1]]
    if tag == "num":
        try:
            decimal_value = Decimal(node[2])
        except (InvalidOperation, ValueError):
            return None
        _, digits, exponent = decimal_value.as_tuple()
        if (
            not isinstance(exponent, int)
            or 4 * (len(digits) + abs(exponent)) > _MATH_MAX_EXACT_BITS
        ):
            return None
        val = Fraction(decimal_value)
        return val if _exact_fits(val) else None
    if tag == "neg":
        val = _eval_exact(node[1], deadline, env)
        return None if val is None else -val
    if tag == "+":
        a, b = _eval_exact(node[1], deadline, env), _eval_exact(node[2], deadline, env)
        if a is None or b is None:
            return None
        res = a + b
        return res if _exact_fits(res) else None
    if tag == "-":
        a, b = _eval_exact(node[1], deadline, env), _eval_exact(node[2], deadline, env)
        if a is None or b is None:
            return None
        res = a - b
        return res if _exact_fits(res) else None
    if tag == "*":
        a, b = _eval_exact(node[1], deadline, env), _eval_exact(node[2], deadline, env)
        if a is None or b is None:
            return None
        res = a * b
        return res if _exact_fits(res) else None
    if tag == "/":
        a, b = _eval_exact(node[1], deadline, env), _eval_exact(node[2], deadline, env)
        if a is None or b is None:
            return None
        if b == 0:
            raise _MathParseError("division by zero")
        res = a / b
        return res if _exact_fits(res) else None
    if tag == "^":
        a, b = _eval_exact(node[1], deadline, env), _eval_exact(node[2], deadline, env)
        if a is None or b is None or b.denominator != 1 or abs(b.numerator) > 1000:
            return None
        if a == 0 and b.numerator < 0:
            raise _MathParseError("zero to negative power")
        exp = abs(b.numerator)
        if (
            max(a.numerator.bit_length(), a.denominator.bit_length()) * exp
            > _MATH_MAX_EXACT_BITS
        ):
            return None
        return a**b.numerator
    if tag == "fact":
        val = _eval_exact(node[1], deadline, env)
        if (
            val is None
            or val.denominator != 1
            or val.numerator < 0
            or val.numerator > 400
        ):
            return None
        return Fraction(math.factorial(val.numerator))
    if tag == "dfact":
        val = _eval_exact(node[1], deadline, env)
        if (
            val is None
            or val.denominator != 1
            or val.numerator < -1
            or val.numerator > 800
        ):
            return None
        res = Fraction(_double_factorial(val.numerator))
        return res if _exact_fits(res) else None
    if tag == "binom":
        nv, kv = (
            _eval_exact(node[1], deadline, env),
            _eval_exact(node[2], deadline, env),
        )
        if (
            nv is None
            or kv is None
            or nv.denominator != 1
            or kv.denominator != 1
            or nv.numerator > 4096
            or kv.numerator < 0
            or kv.numerator > nv.numerator
        ):
            return None
        res = Fraction(math.comb(nv.numerator, kv.numerator))
        return res if _exact_fits(res) else None
    if tag == "func" and node[1] in {"abs", "floor", "ceil"}:
        val = _eval_exact(node[2], deadline, env)
        if val is None:
            return None
        if node[1] == "abs":
            return abs(val)
        if node[1] == "floor":
            return Fraction(math.floor(val))
        return Fraction(math.ceil(val))
    return None


def _next_probe_value(
    state: int, *, negative: bool, scale: float
) -> tuple[int, complex]:
    state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
    frac = state / 0xFFFFFFFF
    mag = scale * (0.23 + frac * 1.17)
    return state, complex(-mag if negative else mag)


def _probe_envs(
    all_vars: list[str], literal_nums: set[float]
) -> list[dict[str, complex]]:
    """Build deterministic signed probes across multiple scales and around AST constants.

    Covers small/medium/large magnitudes as well as offsets straddling any numeric
    constants appearing in either expression so piecewise/branch-sensitive mismatches
    like `|x - 5|` vs `5 - x` or `\\lfloor x - 10 \\rfloor` are caught.
    """
    state = _MATH_PROBE_SEED
    scales = (0.7, 3.0, 12.0, 40.0, 150.0)
    envs: list[dict[str, complex]] = []

    # Multi-scale probes alternating all-positive and independently signed assignments.
    for step in range(_MATH_PROBE_POINTS * 2):
        scale = scales[(step // 2) % len(scales)]
        use_negative_pattern = step % 2 == 1
        env: dict[str, complex] = {}
        for var in all_vars:
            state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
            neg = use_negative_pattern and bool(state & 0x80000000)
            state, val = _next_probe_value(state, negative=neg, scale=scale)
            env[var] = val
        envs.append(env)

    # Boundary-straddling probes around numeric literals from both ASTs.
    # Prioritize the largest literals so large thresholds (e.g. `|x - 1000|`) are not
    # crowded out by smaller constants already covered by `scales`.
    anchors = sorted((n for n in literal_nums if n >= 1.0), reverse=True)[:8]
    for anchor in anchors:
        for offset in (0.63, -0.63, 1.37, -1.37):
            for sign in (1.0, -1.0):
                env = {}
                for var_idx, var in enumerate(all_vars):
                    state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
                    var_sign = -1.0 if (state & 0x80000000) else 1.0
                    jitter = 0.03 * ((state / 0xFFFFFFFF) + var_idx + 1)
                    env[var] = complex(sign * var_sign * (anchor + offset + jitter))
                envs.append(env)

    return envs


_EXACT_PROBE_DENOMS = (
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


def _probe_exact_envs(
    all_vars: list[str], literal_nums: set[float]
) -> list[dict[str, Fraction]]:
    """Convert probe environments into exact `Fraction` assignments with distinct prime denominators.

    Using distinct large prime denominators (`10007..10103`) avoids aligning with decimal
    lattices such as `1/1000`, so `\\lfloor 1000x \\rfloor` cannot match `1000x` across probes.
    """
    envs = _probe_envs(all_vars, literal_nums)
    result: list[dict[str, Fraction]] = []
    for step, env in enumerate(envs):
        denom = _EXACT_PROBE_DENOMS[step % len(_EXACT_PROBE_DENOMS)]
        result.append(
            {k: Fraction(round(v.real * denom), denom) for k, v in env.items()}
        )
    return result


def _ast_has_decimal_literal(node: _Expr) -> bool:
    stack: list[_Expr] = [node]
    while stack:
        cur = stack.pop()
        tag = cur[0]
        if tag == "num":
            raw = cur[2]
            if "." in raw or "e" in raw or "E" in raw:
                return True
        elif tag in ("neg", "fact", "dfact"):
            stack.append(cur[1])
        elif tag == "func":
            stack.append(cur[2])
        elif tag in ("+", "-", "*", "/", "^", "binom", "nthroot", "logbase"):
            stack.append(cur[1])
            stack.append(cur[2])
    return False


def _frac_to_num_node(val: Fraction) -> _Expr:
    if val.denominator == 1:
        num = val.numerator
        if num < 0:
            return ("neg", ("num", float(-num), str(-num)))
        return ("num", float(num), str(num))
    num = val.numerator
    den = val.denominator
    if num < 0:
        return (
            "neg",
            ("/", ("num", float(-num), str(-num)), ("num", float(den), str(den))),
        )
    return ("/", ("num", float(num), str(num)), ("num", float(den), str(den)))


def _simplify_exact_sums(node: _Expr, deadline: float) -> _Expr:
    """Fold exact rational subtrees and cancel exact additive constants across sums/differences.

    Preserves exact integer/rational differences inside mixed irrational expressions such as
    `(10000000000000001 + \\sqrt{2}) - 10000000000000000` -> `1 + \\sqrt{2}`, preventing float
    cancellation from dropping the unit difference before numerical evaluation.
    """
    tag = node[0]
    if tag in ("num", "const", "var"):
        return node
    if tag == "neg":
        inner = _simplify_exact_sums(node[1], deadline)
        val = _eval_exact(inner, deadline)
        if val is not None:
            return _frac_to_num_node(-val)
        return ("neg", inner)
    if tag in ("+", "-"):
        terms: list[tuple[int, _Expr]] = []
        stack: list[tuple[int, _Expr]] = [(1, node)]
        while stack:
            sgn, cur = stack.pop()
            if cur[0] == "+":
                stack.append((sgn, cur[2]))
                stack.append((sgn, cur[1]))
            elif cur[0] == "-":
                stack.append((-sgn, cur[2]))
                stack.append((sgn, cur[1]))
            elif cur[0] == "neg":
                stack.append((-sgn, cur[1]))
            else:
                terms.append((sgn, _simplify_exact_sums(cur, deadline)))
        exact_sum = Fraction(0)
        has_exact = False
        term_counts: dict[_Expr, int] = {}
        term_order: list[_Expr] = []
        for sgn, term in terms:
            val = _eval_exact(term, deadline)
            if val is not None:
                cand = exact_sum + (val if sgn > 0 else -val)
                if _exact_fits(cand):
                    exact_sum = cand
                    has_exact = True
                    continue
            if term not in term_counts:
                term_order.append(term)
                term_counts[term] = sgn
            else:
                term_counts[term] += sgn
        symbolic_terms: list[tuple[int, _Expr]] = []
        for term in term_order:
            cnt = term_counts[term]
            if cnt == 0:
                continue
            sgn = 1 if cnt > 0 else -1
            mag = abs(cnt)
            if mag == 1:
                symbolic_terms.append((sgn, term))
            else:
                symbolic_terms.append(
                    (sgn, ("*", _frac_to_num_node(Fraction(mag)), term))
                )
        rebuilt: _Expr | None = None
        for sgn, term in symbolic_terms:
            if rebuilt is None:
                rebuilt = term if sgn > 0 else ("neg", term)
            elif sgn > 0:
                rebuilt = ("+", rebuilt, term)
            else:
                rebuilt = ("-", rebuilt, term)
        if has_exact and (exact_sum != 0 or rebuilt is None):
            const_node = _frac_to_num_node(exact_sum)
            if rebuilt is None:
                rebuilt = const_node
            else:
                rebuilt = ("+", rebuilt, const_node)
        if rebuilt is None:
            return ("num", 0.0, "0")
        return rebuilt
    if tag == "func":
        return ("func", node[1], _simplify_exact_sums(node[2], deadline))
    if tag in ("fact", "dfact"):
        inner = _simplify_exact_sums(node[1], deadline)
        rebuilt_u: _Expr = (tag, inner)
        val = _eval_exact(rebuilt_u, deadline)
        return _frac_to_num_node(val) if val is not None else rebuilt_u
    if tag in ("*", "/", "^", "binom", "nthroot", "logbase"):
        left = _simplify_exact_sums(node[1], deadline)
        right = _simplify_exact_sums(node[2], deadline)
        rebuilt_b: _Expr = (tag, left, right)
        val = _eval_exact(rebuilt_b, deadline)
        return _frac_to_num_node(val) if val is not None else rebuilt_b
    return node


def _has_inexact_float_literal(node: _Expr) -> bool:
    """True when an AST contains an integer literal that loses precision when converted to float."""
    stack: list[_Expr] = [node]
    while stack:
        cur = stack.pop()
        tag = cur[0]
        if tag == "num":
            raw = cur[2]
            if raw.isdigit() and len(raw) >= 16:
                value = int(raw)
                try:
                    inexact = int(float(value)) != value
                except OverflowError:
                    inexact = True
                if inexact:
                    return True
        elif tag in ("neg", "fact", "dfact"):
            stack.append(cur[1])
        elif tag == "func":
            stack.append(cur[2])
        elif tag in ("+", "-", "*", "/", "^", "binom", "nthroot", "logbase"):
            stack.append(cur[1])
            stack.append(cur[2])
    return False


def _eval_additive_term_scale(node: _Expr, deadline: float) -> float:
    """Return the maximum magnitude among top-level additive terms in `node`."""
    terms: list[_Expr] = []
    stack: list[_Expr] = [node]
    while stack:
        cur = stack.pop()
        if cur[0] in ("+", "-"):
            stack.append(cur[1])
            stack.append(cur[2])
        elif cur[0] == "neg":
            stack.append(cur[1])
        else:
            terms.append(cur)
    scale = 0.0
    for term in terms:
        val = _eval_expr(term, {}, deadline)
        mag = abs(val)
        scale = max(scale, mag)
    return scale


def _probe_exact_ratio(
    ast_g: _Expr,
    ast_p: _Expr,
    all_vars: list[str],
    literal_nums: set[float],
    deadline: float,
    *,
    require_positive: bool,
    require_unit: bool = False,
    allow_rel_tol: bool = False,
) -> bool | None:
    """Exact `Fraction` ratio/equality check for rational symbolic expressions.

    Returns `True`/`False` when exact evaluation covers at least 4 probes without
    falling back to floats, or `None` when either AST uses non-rational operations
    (trig, logs, radicals, etc.) or overflows exact bit limits.

    When `allow_rel_tol=True` (for decimal literals like `0.3333333333x` vs `x/3`),
    exact `Fraction` values are compared with pure relative tolerance (`1e-6`) and
    zero absolute tolerance so tiny values (`1e-20*x` vs `-1e-20*x` or `0`) and large
    cancellations (`(x + 1e20) - 1e20` vs `0`) are never blurred together.
    """
    rel_tol = Fraction(1, 1_000_000)
    ratio: Fraction | None = None
    matched = 0
    zero_matched = 0
    for fenv in _probe_exact_envs(all_vars, literal_nums):
        try:
            eg = _eval_exact(ast_g, deadline, fenv)
            ep = _eval_exact(ast_p, deadline, fenv)
        except (
            _MathParseError,
            ValueError,
            OverflowError,
            ZeroDivisionError,
            RecursionError,
        ):
            continue
        if eg is None or ep is None:
            return None
        if require_unit:
            if eg != ep:
                if not allow_rel_tol:
                    return False
                scale = max(abs(eg), abs(ep))
                if scale == 0 or abs(eg - ep) > rel_tol * scale:
                    return False
            matched += 1
            continue
        if ep == 0:
            if eg != 0:
                return False
            zero_matched += 1
            continue
        if eg == 0:
            return False
        cur = eg / ep
        if require_positive and cur <= 0:
            return False
        if ratio is None:
            ratio = cur
        elif cur != ratio:
            return False
        matched += 1
    if matched >= 4:
        return True
    return not require_unit and ratio is None and zero_matched >= 4


def _standalone_decimal_half_ulp(node: _Expr) -> Fraction | None:
    """Return rounding half-ULP only when `node` is a standalone decimal literal (or `-num` / `num%`).

    Restricting to standalone literals prevents scaling or cancellation in compound expressions
    (e.g. `0.333333 / 1000000` vs `1e-9`) from leaking an unscaled tolerance to the whole result.
    - Fixed-point decimals with `6 <= frac_digits <= 30` (e.g. `0.333333`, `0.000033`) allow
      half-ULP `0.5 * 10^(-frac_digits)`.
    - Scientific-notation literals require at least 6 significant digits and `-30 <= exp <= -6`
      (e.g. `3.333333e-5`), keeping coarse values like `1e-8` vs `2e-8` or `1.4e-8` unequal.
    """
    cur = node
    if cur[0] == "neg":
        cur = cur[1]
    scale = Fraction(1)
    if cur[0] == "/" and cur[2] == ("num", 100.0, "100"):
        inner = cur[1]
        if inner[0] == "neg":
            inner = inner[1]
        if inner[0] == "num":
            cur = inner
            scale = Fraction(1, 100)
    if cur[0] != "num":
        return None
    raw = cur[2]
    if "." not in raw and "e" not in raw and "E" not in raw:
        return None
    mantissa, sep, _ = raw.lower().partition("e")
    if not sep:
        if "." not in mantissa:
            return None
        frac_digits = len(mantissa.split(".", 1)[1])
        if not (6 <= frac_digits <= 30):
            return None
        return Fraction(1, 2 * (10**frac_digits)) * scale
    sig_digits = len(mantissa.replace(".", "").lstrip("0"))
    if sig_digits < 6:
        return None
    try:
        exp = Decimal(raw).as_tuple().exponent
    except InvalidOperation:
        return None
    if not isinstance(exp, int) or not (-30 <= exp <= -6):
        return None
    return Fraction(1, 2 * (10 ** (-exp))) * scale


def _exprs_equivalent(a_norm: str, b_norm: str, deadline: float) -> bool:
    try:
        ast_a = _parse_expr(a_norm, deadline)
        ast_b = _parse_expr(b_norm, deadline)
    except (_MathParseError, ValueError, OverflowError, RecursionError):
        return False

    vars_a: set[str] = set()
    vars_b: set[str] = set()
    literal_nums: set[float] = set()
    has_imag = _collect_ast_info(ast_a, vars_a, literal_nums) | _collect_ast_info(
        ast_b, vars_b, literal_nums
    )
    all_vars = sorted(vars_a | vars_b)

    if not all_vars:
        try:
            exact_a = _eval_exact(ast_a, deadline)
            exact_b = _eval_exact(ast_b, deadline)
        except (
            _MathParseError,
            ValueError,
            OverflowError,
            ZeroDivisionError,
            RecursionError,
        ):
            return False
        if exact_a is not None and exact_b is not None:
            if exact_a == exact_b:
                return True
            if (
                (exact_a.denominator != 1 or exact_b.denominator != 1)
                and exact_a != 0
                and exact_b != 0
            ):
                tol_a = _standalone_decimal_half_ulp(ast_a)
                tol_b = _standalone_decimal_half_ulp(ast_b)
                tol = (
                    max(tol_a, tol_b)
                    if tol_a is not None and tol_b is not None
                    else (tol_a if tol_a is not None else tol_b)
                )
                if tol is not None:
                    return abs(exact_a - exact_b) <= tol
            return False
        try:
            simp_a = _simplify_exact_sums(ast_a, deadline)
            simp_b = _simplify_exact_sums(ast_b, deadline)
            diff_simp = _simplify_exact_sums(("-", simp_a, simp_b), deadline)
            if not _has_inexact_float_literal(diff_simp):
                diff_val = _eval_expr(diff_simp, {}, deadline)
                if not (cmath.isnan(diff_val) or cmath.isinf(diff_val)):
                    if _has_inexact_float_literal(simp_a) or _has_inexact_float_literal(
                        simp_b
                    ):
                        scale = _eval_additive_term_scale(diff_simp, deadline)
                        if not (math.isnan(scale) or math.isinf(scale)):
                            return abs(diff_val) <= max(
                                _MATH_ABS_TOL, _MATH_REL_TOL * scale
                            )
                    else:
                        val_a = _eval_expr(simp_a, {}, deadline)
                        val_b = _eval_expr(simp_b, {}, deadline)
                        return _complex_close(val_a, val_b)
            if _has_inexact_float_literal(simp_a) or _has_inexact_float_literal(simp_b):
                return False
            val_a = _eval_expr(simp_a, {}, deadline)
            val_b = _eval_expr(simp_b, {}, deadline)
        except (
            _MathParseError,
            ValueError,
            OverflowError,
            ZeroDivisionError,
            RecursionError,
        ):
            return False
        return _complex_close(val_a, val_b)

    # Try exact rational probing first (immune to float cancellation such as `(x + 1e20) - 1e20`
    # and tiny-value absolute-tolerance collisions like `1e-20*x` vs `-1e-20*x`). When decimal
    # literals are present (e.g. `0.3333333333x` vs `x/3`), apply exact relative tolerance.
    if not has_imag:
        has_dec = _ast_has_decimal_literal(ast_a) or _ast_has_decimal_literal(ast_b)
        exact_res = _probe_exact_ratio(
            ast_a,
            ast_b,
            all_vars,
            literal_nums,
            deadline,
            require_positive=False,
            require_unit=True,
            allow_rel_tol=has_dec,
        )
        if exact_res is not None:
            return exact_res

    # Probe across multiple scales and around AST constants, skipping domain errors
    # (and real-expression probes where both sides leave the real domain AND disagree,
    # e.g. `\sqrt{x^3}` vs `x^{3/2}` at `x < 0` with different branch cuts, while still
    # counting matching complex values like `\sqrt{-1}x` vs `x\sqrt{-1}`).
    matched = 0
    for env in _probe_envs(all_vars, literal_nums):
        try:
            val_a = _eval_expr(ast_a, env, deadline)
            val_b = _eval_expr(ast_b, env, deadline)
        except (
            _MathParseError,
            ValueError,
            OverflowError,
            ZeroDivisionError,
            RecursionError,
        ):
            continue
        if (
            not has_imag
            and abs(val_a.imag) > _MATH_ABS_TOL
            and abs(val_b.imag) > _MATH_ABS_TOL
            and not _complex_close(val_a, val_b)
        ):
            continue
        if not _complex_close(val_a, val_b):
            return False
        matched += 1
    return matched >= 4


def _split_top_level(s: str, sep: str) -> list[str]:
    """Split `s` on `sep` only at depth 0 of `()`, `[]`, `{}`."""
    parts: list[str] = []
    depth = 0
    start = 0
    idx = 0
    n = len(s)
    sep_len = len(sep)
    while idx < n:
        ch = s[idx]
        if ch == "\\" and idx + 1 < n and s[idx + 1] in "{}":
            depth += 1 if s[idx + 1] == "{" else -1
            idx += 2
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0 and s[idx : idx + sep_len] == sep:
            parts.append(s[start:idx].strip())
            start = idx + sep_len
            idx += sep_len
            continue
        idx += 1
    parts.append(s[start:].strip())
    return parts


def _is_single_wrapped(s: str) -> bool:
    """True if `s[0]` matches `s[-1]` without closing earlier."""
    depth = 0
    for idx, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0 and idx < len(s) - 1:
                return False
    return depth == 0


def _split_container_items(inner: str) -> list[str]:
    """Split container items on top-level delimiter commas while preserving thousands commas.

    When the container uses comma-space (`, `) between items (e.g. `(1,234.5, 2)` or
    `\\{1,000, 2,000\\}`) or contains an unambiguous zero-padded thousands group (`1,000`),
    unspaced thousands commas are kept inside their numbers while every delimiter comma
    splits items. Otherwise, all top-level commas split items so bare `(1,234)` stays a
    2-tuple and `\\{123,456,789\\}` stays a 3-element set.
    """
    if not inner:
        return []

    has_spaced_sep = False
    depth = 0
    idx = 0
    n = len(inner)
    while idx < n:
        ch = inner[idx]
        if ch == "\\" and idx + 1 < n and inner[idx + 1] in "{}":
            depth += 1 if inner[idx + 1] == "{" else -1
            idx += 2
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0 and ch == "," and idx + 1 < n and inner[idx + 1].isspace():
            has_spaced_sep = True
            break
        idx += 1

    thousands_commas: set[int] = set()
    if has_spaced_sep or _ZERO_PADDED_THOUSANDS_RE.search(inner):
        for match in _CONTAINER_THOUSANDS_RE.finditer(inner):
            span = match.group(0)
            offset = match.start()
            for pos, ch in enumerate(span):
                if ch == ",":
                    thousands_commas.add(offset + pos)

    parts: list[str] = []
    depth = 0
    start = 0
    idx = 0
    while idx < n:
        ch = inner[idx]
        if ch == "\\" and idx + 1 < n and inner[idx + 1] in "{}":
            depth += 1 if inner[idx + 1] == "{" else -1
            idx += 2
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0 and ch == "," and idx not in thousands_commas:
            part = inner[start:idx].strip()
            parts.append(_strip_thousands(part) if thousands_commas else part)
            start = idx + 1
        idx += 1
    tail = inner[start:].strip()
    parts.append(_strip_thousands(tail) if thousands_commas else tail)
    return parts


def _parse_container(norm: str) -> tuple[str, list[str]] | None:
    """Detect set `\\{a, b\\}`, tuple `(a, b)`, or interval `[a, b)` / `(a, b]` / `[a, b]`."""
    if norm.startswith(r"\{") and norm.endswith(r"\}"):
        inner = norm[2:-2].strip()
        items = _split_container_items(inner) if inner else []
        return ("set", items)
    if (
        len(norm) >= 2
        and norm[0] in "(["
        and norm[-1] in ")]"
        and _is_single_wrapped(norm)
    ):
        inner = norm[1:-1].strip()
        items = _split_container_items(inner)
        if len(items) >= 2:
            return (f"seq:{norm[0]}{norm[-1]}", items)
    return None


def _parse_matrix(norm: str) -> tuple[str, list[list[str]]] | None:
    """Detect LaTeX matrix/vector/determinant environments (`pmatrix`, `bmatrix`, `vmatrix`, etc.)."""
    m = _MATRIX_ENV_RE.match(norm)
    if not m:
        return None
    env = m.group(1)
    if env == "vmatrix":
        kind = "det"
    elif env == "Vmatrix":
        kind = "norm"
    else:
        kind = "matrix"
    body = m.group(2).strip()
    if not body or r"\begin{" in body:
        return None
    raw_rows = _split_top_level(body, r"\\")
    # Drop trailing empty row caused by an optional final `\\`.
    if len(raw_rows) > 1 and not raw_rows[-1]:
        raw_rows = raw_rows[:-1]
    rows: list[list[str]] = []
    col_count: int | None = None
    for row_idx, raw_row in enumerate(raw_rows):
        row_str = (
            _MATRIX_ROW_OPT_RE.sub("", raw_row).strip() if row_idx > 0 else raw_row
        )
        cells = _split_top_level(row_str, "&")
        if not cells or any(not c for c in cells):
            return None
        if col_count is None:
            col_count = len(cells)
        elif len(cells) != col_count:
            return None
        rows.append(cells)
    return (kind, rows) if rows else None


def _split_top_level_ineq(s: str) -> tuple[list[str], list[str]] | None:
    """Split `s` on top-level inequality operators (`<`, `>`, `<=`, `>=`, `\\le`, `\\ge`)."""
    operands: list[str] = []
    ops: list[str] = []
    depth = 0
    start = 0
    idx = 0
    n = len(s)
    while idx < n:
        ch = s[idx]
        if ch == "\\" and idx + 1 < n and s[idx + 1] in "{}":
            depth += 1 if s[idx + 1] == "{" else -1
            idx += 2
            continue
        if ch in "([{":
            depth += 1
            idx += 1
            continue
        if ch in ")]}":
            depth -= 1
            idx += 1
            continue
        if depth == 0:
            op: str | None = None
            step = 0
            if s[idx : idx + 3] == r"\le" and (
                idx + 3 == n or not s[idx + 3].isalpha()
            ):
                op, step = r"\le", 3
            elif s[idx : idx + 3] == r"\ge" and (
                idx + 3 == n or not s[idx + 3].isalpha()
            ):
                op, step = r"\ge", 3
            elif s[idx : idx + 2] == "<=":
                op, step = r"\le", 2
            elif s[idx : idx + 2] == ">=":
                op, step = r"\ge", 2
            elif ch in "<>":
                op, step = ch, 1
            if op is not None:
                operands.append(s[start:idx].strip())
                ops.append(op)
                start = idx + step
                idx += step
                continue
        idx += 1
    if not ops:
        return None
    operands.append(s[start:].strip())
    if any(not part for part in operands):
        return None
    return operands, ops


def _canonicalize_ineq(lhs: str, op: str, rhs: str) -> tuple[str, bool]:
    """Rewrite an inequality into `(diff, strict)` meaning `diff > 0` or `diff >= 0`."""
    if op == "<":
        return f"({rhs}) - ({lhs})", True
    if op == ">":
        return f"({lhs}) - ({rhs})", True
    if op == r"\le":
        return f"({rhs}) - ({lhs})", False
    return f"({lhs}) - ({rhs})", False


def _inequalities_equivalent(g_diff: str, p_diff: str, deadline: float) -> bool:
    """True when `g_diff (>|>=) 0` and `p_diff (>|>=) 0` match up to a positive real scalar."""
    if _same_normalized_text(g_diff, p_diff):
        return True
    try:
        ast_g = _parse_expr(g_diff, deadline)
        ast_p = _parse_expr(p_diff, deadline)
    except (_MathParseError, ValueError, OverflowError, RecursionError):
        return False
    vars_g: set[str] = set()
    vars_p: set[str] = set()
    literal_nums: set[float] = set()
    has_imag = _collect_ast_info(ast_g, vars_g, literal_nums) | _collect_ast_info(
        ast_p, vars_p, literal_nums
    )
    all_vars = sorted(vars_g | vars_p)
    if not all_vars:
        return _exprs_equivalent(g_diff, p_diff, deadline)
    if not has_imag:
        exact_res = _probe_exact_ratio(
            ast_g,
            ast_p,
            all_vars,
            literal_nums,
            deadline,
            require_positive=True,
        )
        if exact_res is not None:
            return exact_res
    ratio: float | None = None
    matched = 0
    zero_matched = 0
    for env in _probe_envs(all_vars, literal_nums):
        try:
            vg = _eval_expr(ast_g, env, deadline)
            vp = _eval_expr(ast_p, env, deadline)
        except (
            _MathParseError,
            ValueError,
            OverflowError,
            ZeroDivisionError,
            RecursionError,
        ):
            continue
        if abs(vg.imag) > _MATH_ABS_TOL or abs(vp.imag) > _MATH_ABS_TOL:
            continue
        if abs(vp.real) <= _MATH_ABS_TOL:
            if abs(vg.real) > _MATH_ABS_TOL:
                return False
            zero_matched += 1
            continue
        if abs(vg.real) <= _MATH_ABS_TOL:
            return False
        cur = vg.real / vp.real
        if cur <= 0.0 or not math.isfinite(cur):
            return False
        if ratio is None:
            ratio = cur
        elif abs(cur - ratio) > _MATH_REL_TOL * max(abs(cur), abs(ratio)):
            return False
        matched += 1
    if matched >= 4:
        return True
    return ratio is None and zero_matched >= 4


def _has_symbolic_var(*exprs: str, deadline: float) -> bool:
    for s in exprs:
        try:
            ast = _parse_expr(s, deadline)
        except (_MathParseError, ValueError, OverflowError, RecursionError):
            return True
        v: set[str] = set()
        _collect_ast_info(ast, v, set())
        if v:
            return True
    return False


def _compare_inequalities(
    g_ineq: tuple[list[str], list[str]],
    p_ineq: tuple[list[str], list[str]],
    deadline: float,
) -> bool:
    g_operands, g_ops = g_ineq
    p_operands, p_ops = p_ineq
    if len(g_ops) != len(p_ops):
        return False

    def _pair_equiv(
        g_lhs: str, g_op: str, g_rhs: str, p_lhs: str, p_op: str, p_rhs: str
    ) -> bool:
        g_diff, g_strict = _canonicalize_ineq(g_lhs, g_op, g_rhs)
        p_diff, p_strict = _canonicalize_ineq(p_lhs, p_op, p_rhs)
        if g_strict != p_strict:
            return False
        # Direct operand match preserves per-operand decimal rounding tolerance
        # (e.g. `0.333333 < 1` vs `\frac{1}{3} < 1` and `1 > 0.333333` vs `\frac{1}{3} < 1`).
        # Skip direct shortcut when `_inequalities_equivalent` would be needed to distinguish
        # tiny opposite-sign symbolic expressions (`1e-20*x > 0` vs `-1e-20*x > 0`).
        same_dir = g_op == p_op
        if _inequalities_equivalent(g_diff, p_diff, deadline):
            return True
        if (
            same_dir
            and _exprs_equivalent(g_lhs, p_lhs, deadline)
            and _exprs_equivalent(g_rhs, p_rhs, deadline)
            and not _has_symbolic_var(g_lhs, g_rhs, p_lhs, p_rhs, deadline=deadline)
        ):
            return True
        return (
            not same_dir
            and _exprs_equivalent(g_lhs, p_rhs, deadline)
            and _exprs_equivalent(g_rhs, p_lhs, deadline)
            and not _has_symbolic_var(g_lhs, g_rhs, p_lhs, p_rhs, deadline=deadline)
        )

    g_triples = [
        (g_operands[i], g_ops[i], g_operands[i + 1]) for i in range(len(g_ops))
    ]
    p_triples = [
        (p_operands[i], p_ops[i], p_operands[i + 1]) for i in range(len(p_ops))
    ]

    def _triples_match(
        lhs_t: list[tuple[str, str, str]], rhs_t: list[tuple[str, str, str]]
    ) -> bool:
        return all(
            _pair_equiv(gl, go, gr, pl, po, pr)
            for (gl, go, gr), (pl, po, pr) in zip(lhs_t, rhs_t)
        )

    if _triples_match(g_triples, p_triples):
        return True
    return len(g_triples) > 1 and _triples_match(g_triples, list(reversed(p_triples)))


def _is_standalone_postfix(s: str, marker: str, deadline: float) -> bool:
    """True when `s` is a single value/grouped expression followed by one outer `marker` (`°` or `%`).

    Uses the real parser AST so compound products (`2 * 50%`), sums (`1 + 50%`, `e - 50%`),
    or repeated markers (`50%%`) are rejected, while grouped expressions (`(1 + 2)%`,
    `|x - 1|%`, `\\frac{1}{2}%`, `-45°`, `1e-5%`) are accepted.
    """
    if not s.endswith(marker):
        return False
    base = s[: -len(marker)].strip()
    if not base or base.endswith(marker):
        return False
    try:
        ast = _parse_expr(s, deadline)
        base_ast = _parse_expr(base, deadline)
    except (_MathParseError, ValueError, OverflowError, RecursionError):
        return False
    cur = ast
    base_cur = base_ast
    while cur[0] == "neg" and base_cur[0] == "neg":
        cur = cur[1]
        base_cur = base_cur[1]
    if marker == "%":
        return cur == ("/", base_cur, ("num", 100.0, "100"))
    return cur == (
        "*",
        base_cur,
        ("/", ("const", "pi"), ("num", 180.0, "180")),
    )


def _expand_set_items(items: list[str]) -> list[str]:
    """Expand any `\\pm` elements inside a set (e.g. `\\{1\\pm\\sqrt{5}, -2\\}`)."""
    expanded: list[str] = []
    for item in items:
        variants = _expand_pm_variants(item)
        if variants is not None:
            expanded.extend(variants)
        else:
            expanded.append(item)
    return expanded


def _equations_equivalent(g_diff: str, p_diff: str, deadline: float) -> bool:
    """True when `g_diff = 0` and `p_diff = 0` represent the same equation (up to non-zero scale)."""
    if _exprs_equivalent(g_diff, p_diff, deadline) or _exprs_equivalent(
        g_diff, f"-({p_diff})", deadline
    ):
        return True
    try:
        ast_g = _parse_expr(g_diff, deadline)
        ast_p = _parse_expr(p_diff, deadline)
    except (_MathParseError, ValueError, OverflowError, RecursionError):
        return False
    vars_g: set[str] = set()
    vars_p: set[str] = set()
    literal_nums: set[float] = set()
    has_imag = _collect_ast_info(ast_g, vars_g, literal_nums) | _collect_ast_info(
        ast_p, vars_p, literal_nums
    )
    all_vars = sorted(vars_g | vars_p)
    if not all_vars:
        return False
    if not has_imag:
        exact_res = _probe_exact_ratio(
            ast_g,
            ast_p,
            all_vars,
            literal_nums,
            deadline,
            require_positive=False,
        )
        if exact_res is not None:
            return exact_res
    all_ratio: complex | None = None
    all_matched = 0
    all_zero_matched = 0
    all_failed = False

    real_ratio: complex | None = None
    real_matched = 0
    real_zero_matched = 0
    real_failed = False

    for env in _probe_envs(all_vars, literal_nums):
        try:
            vg = _eval_expr(ast_g, env, deadline)
            vp = _eval_expr(ast_p, env, deadline)
            abs_vp = abs(vp)
            abs_vg = abs(vg)
        except (
            _MathParseError,
            ValueError,
            OverflowError,
            ZeroDivisionError,
            RecursionError,
        ):
            continue
        is_both_real = abs(vg.imag) <= _MATH_ABS_TOL and abs(vp.imag) <= _MATH_ABS_TOL
        is_both_complex = abs(vg.imag) > _MATH_ABS_TOL and abs(vp.imag) > _MATH_ABS_TOL
        if abs_vp <= _MATH_ABS_TOL:
            if abs_vg > _MATH_ABS_TOL:
                if has_imag or not is_both_complex:
                    return False
                all_failed = True
                if is_both_real:
                    real_failed = True
                continue
            all_zero_matched += 1
            if is_both_real:
                real_zero_matched += 1
            continue
        if abs_vg <= _MATH_ABS_TOL:
            if has_imag or not is_both_complex:
                return False
            all_failed = True
            if is_both_real:
                real_failed = True
            continue
        try:
            cur = vg / vp
            abs_cur = abs(cur)
        except (OverflowError, ZeroDivisionError):
            continue
        if cur == 0 or not (math.isfinite(cur.real) and math.isfinite(cur.imag)):
            if has_imag or not is_both_complex:
                return False
            all_failed = True
            if is_both_real:
                real_failed = True
            continue
        if not all_failed:
            if all_ratio is None:
                all_ratio = cur
            else:
                try:
                    if abs(cur - all_ratio) > _MATH_REL_TOL * max(
                        abs_cur, abs(all_ratio)
                    ):
                        if has_imag or not is_both_complex:
                            return False
                        all_failed = True
                except OverflowError:
                    return False
            if not all_failed:
                all_matched += 1
        if is_both_real and not real_failed:
            if real_ratio is None:
                real_ratio = cur
            else:
                try:
                    if abs(cur - real_ratio) > _MATH_REL_TOL * max(
                        abs_cur, abs(real_ratio)
                    ):
                        return False
                except OverflowError:
                    return False
            real_matched += 1

    # On expressions without literal `i` that evaluate cleanly on a real domain, prefer
    # agreement across real probes so branch-cut flips where both sides become complex
    # (e.g. `\sqrt{x^3} - y = 0` vs `2x^{3/2} - 2y = 0` at `x < 0`) do not reject matches.
    if not has_imag and not real_failed:
        if real_matched >= 4:
            return True
        if real_ratio is None and real_zero_matched >= 4:
            return True
    if all_failed:
        return False
    if all_matched >= 4:
        return True
    return all_ratio is None and all_zero_matched >= 4


def _expand_pm_variants(s: str) -> list[str] | None:
    """Expand 1 to 3 `\\pm` occurrences anywhere in an expression into `+`/`-` branches."""
    matches = list(_PM_CMD_RE.finditer(s))
    if not matches or len(matches) > 3:
        return None
    variants = [""]
    prev = 0
    for m in matches:
        chunk = s[prev : m.start()]
        variants = [v + chunk + sign for v in variants for sign in (" + ", " - ")]
        prev = m.end()
    tail = s[prev:]
    return [(v + tail).strip() for v in variants]


def _dedupe_math_items(items: list[str], deadline: float, depth: int) -> list[str]:
    unique: list[str] = []
    for item in items:
        if not any(
            _compare_math_normalized(item, existing, deadline, depth + 1)
            for existing in unique
        ):
            unique.append(item)
    return unique


def _compare_unordered(
    g_items: list[str], p_items: list[str], deadline: float, depth: int
) -> bool:
    """Perfect bipartite matching between unordered items (handles overlapping tolerances)."""
    n = len(g_items)
    if depth > _MATH_MAX_DEPTH or n != len(p_items):
        return False
    match_p = [-1] * n
    adj_cache: dict[int, list[int]] = {}

    def _neighbors(g_idx: int) -> list[int]:
        cached = adj_cache.get(g_idx)
        if cached is not None:
            return cached
        gi = g_items[g_idx]
        neighbors = [
            p_idx
            for p_idx, pi in enumerate(p_items)
            if _compare_math_normalized(gi, pi, deadline, depth + 1)
        ]
        adj_cache[g_idx] = neighbors
        return neighbors

    def _augment(g_idx: int, visited: list[bool]) -> bool:
        for p_idx in _neighbors(g_idx):
            if visited[p_idx]:
                continue
            visited[p_idx] = True
            if match_p[p_idx] == -1 or _augment(match_p[p_idx], visited):
                match_p[p_idx] = g_idx
                return True
        return False

    for g_idx in range(n):
        if time.monotonic() > deadline:
            return False
        if not _augment(g_idx, [False] * n):
            return False
    return True


def _compare_sets(
    g_items: list[str], p_items: list[str], deadline: float, depth: int
) -> bool:
    if depth > _MATH_MAX_DEPTH:
        return False
    g_unique = _dedupe_math_items(_expand_set_items(g_items), deadline, depth)
    p_unique = _dedupe_math_items(_expand_set_items(p_items), deadline, depth)
    return _compare_unordered(g_unique, p_unique, deadline, depth)


def _compare_math_normalized(
    gold: str, pred: str, deadline: float, depth: int = 0
) -> bool:
    if depth > _MATH_MAX_DEPTH or not gold or not pred:
        return False
    if time.monotonic() > deadline:
        return False
    if _same_normalized_text(gold, pred):
        return True

    # Handle leading membership prefixes like `x \in [-2, 7]` vs `[-2, 7]`.
    g_in = _LEADING_IN_RE.match(gold)
    p_in = _LEADING_IN_RE.match(pred)
    if g_in and not p_in:
        return _compare_math_normalized(
            gold[g_in.end() :].strip(), pred, deadline, depth + 1
        )
    if p_in and not g_in:
        return _compare_math_normalized(
            gold, pred[p_in.end() :].strip(), deadline, depth + 1
        )
    if g_in and p_in:
        g_var = g_in.group(1).replace("{", "").replace("}", "")
        p_var = p_in.group(1).replace("{", "").replace("}", "")
        if g_var != p_var:
            return False
        return _compare_math_normalized(
            gold[g_in.end() :].strip(), pred[p_in.end() :].strip(), deadline, depth + 1
        )

    # Handle matrix/vector/determinant environments (`pmatrix`, `bmatrix`, `vmatrix`, etc.).
    g_mat = _parse_matrix(gold)
    p_mat = _parse_matrix(pred)
    if g_mat is not None or p_mat is not None:
        if g_mat is None or p_mat is None:
            return False
        g_kind, g_rows = g_mat
        p_kind, p_rows = p_mat
        if g_kind != p_kind or len(g_rows) != len(p_rows):
            return False
        return all(
            len(g_row) == len(p_row)
            and all(
                _compare_math_normalized(gc, pc, deadline, depth + 1)
                for gc, pc in zip(g_row, p_row)
            )
            for g_row, p_row in zip(g_rows, p_rows)
        )

    # Handle interval unions like `(-\infty, 0) \cup (1, \infty)`.
    gold_union = _split_top_level(gold, r"\cup")
    pred_union = _split_top_level(pred, r"\cup")
    if len(gold_union) > 1 or len(pred_union) > 1:
        return _compare_unordered(gold_union, pred_union, deadline, depth + 1)

    g_cont = _parse_container(gold)
    p_cont = _parse_container(pred)

    # Expand `\pm` (including inside grouped arithmetic like `\frac{1\pm1}{2}` or `1,000 \pm 2`)
    # when the expression itself is a single item (not a container or comma list).
    g_pm = (
        _expand_pm_variants(_strip_thousands(gold))
        if g_cont is None and len(_split_top_level(_strip_thousands(gold), ",")) == 1
        else None
    )
    p_pm = (
        _expand_pm_variants(_strip_thousands(pred))
        if p_cont is None and len(_split_top_level(_strip_thousands(pred), ",")) == 1
        else None
    )
    if g_pm is not None and p_pm is not None:
        return _compare_sets(g_pm, p_pm, deadline, depth + 1)
    if g_pm is not None or p_pm is not None:
        variants = g_pm if g_pm is not None else p_pm
        assert variants is not None
        other = pred if g_pm is not None else gold
        other_cont = p_cont if g_pm is not None else g_cont
        if other_cont is not None and other_cont[0] == "set":
            return _compare_sets(variants, other_cont[1], deadline, depth + 1)
        other_list = _split_top_level(_strip_thousands(other), ",")
        if len(other_list) >= 2:
            return _compare_sets(variants, other_list, deadline, depth + 1)
        unique_variants = _dedupe_math_items(variants, deadline, depth + 1)
        if len(unique_variants) == 1:
            return _compare_math_normalized(
                unique_variants[0], other, deadline, depth + 1
            )
        return False

    # Handle sets, tuples, and intervals BEFORE stripping thousands commas so `(1,234)`
    # remains a 2-tuple rather than collapsing into scalar `(1234)`.
    if g_cont is not None or p_cont is not None:
        if g_cont is None or p_cont is None:
            set_cont = g_cont if g_cont is not None else p_cont
            assert set_cont is not None
            other = pred if g_cont is not None else gold
            if set_cont[0] == "set":
                other_list = _split_top_level(_strip_thousands(other), ",")
                if len(other_list) >= 2:
                    return _compare_sets(set_cont[1], other_list, deadline, depth + 1)
            return False
        g_kind, g_items = g_cont
        p_kind, p_items = p_cont
        if g_kind != p_kind:
            return False
        if g_kind == "set":
            return _compare_sets(g_items, p_items, deadline, depth + 1)
        if len(g_items) != len(p_items):
            return False
        return all(
            _compare_math_normalized(gi, pi, deadline, depth + 1)
            for gi, pi in zip(g_items, p_items)
        )

    # Strip thousands commas on bare numbers (`1,234,567`) before checking comma-separated lists.
    g_clean = _strip_thousands(gold)
    p_clean = _strip_thousands(pred)
    if _same_normalized_text(g_clean, p_clean):
        return True

    # Handle comma-separated answer lists like `1, 2` vs `2, 1` or `1\pm\sqrt{5}, -2`.
    g_list = _split_top_level(g_clean, ",")
    p_list = _split_top_level(p_clean, ",")
    if len(g_list) > 1 or len(p_list) > 1:
        if any(_PM_CMD_RE.search(item) for item in g_list) or any(
            _PM_CMD_RE.search(item) for item in p_list
        ):
            return _compare_sets(g_list, p_list, deadline, depth + 1)
        if len(g_list) != len(p_list):
            return False
        if all(
            _compare_math_normalized(gi, pi, deadline, depth + 1)
            for gi, pi in zip(g_list, p_list)
        ):
            return True
        return _compare_unordered(g_list, p_list, deadline, depth + 1)

    # Handle inequalities BEFORE equations so `<=` / `>=` are not split on `=`.
    g_ineq = _split_top_level_ineq(g_clean)
    p_ineq = _split_top_level_ineq(p_clean)
    if g_ineq is not None or p_ineq is not None:
        if g_ineq is None or p_ineq is None:
            return False
        return _compare_inequalities(g_ineq, p_ineq, deadline)

    # Handle equations: `x = 5` vs `5` or `y = 2x + 1` vs `2x - y + 1 = 0`.
    g_eq = _split_top_level(g_clean, "=")
    p_eq = _split_top_level(p_clean, "=")
    if len(g_eq) == 2 and len(p_eq) == 1 and _LEADING_EQ_RE.match(g_clean):
        return _compare_math_normalized(g_eq[1], p_clean, deadline, depth + 1)
    if len(p_eq) == 2 and len(g_eq) == 1 and _LEADING_EQ_RE.match(p_clean):
        return _compare_math_normalized(g_clean, p_eq[1], deadline, depth + 1)
    if len(g_eq) == 2 and len(p_eq) == 2:
        if (
            _exprs_equivalent(g_eq[0], p_eq[0], deadline)
            and _exprs_equivalent(g_eq[1], p_eq[1], deadline)
        ) or (
            _exprs_equivalent(g_eq[0], p_eq[1], deadline)
            and _exprs_equivalent(g_eq[1], p_eq[0], deadline)
        ):
            return True
        g_diff = f"({g_eq[0]}) - ({g_eq[1]})"
        p_diff = f"({p_eq[0]}) - ({p_eq[1]})"
        return _equations_equivalent(g_diff, p_diff, deadline)

    # Handle base-subscripted integers (`4210_{5}` vs `4210_5` or bare `4210`).
    g_base = _BASE_SUBSCRIPT_RE.match(g_clean)
    p_base = _BASE_SUBSCRIPT_RE.match(p_clean)
    if g_base is not None and p_base is not None:
        g_digits, g_radix = g_base.group(1), g_base.group(2) or g_base.group(3)
        p_digits, p_radix = p_base.group(1), p_base.group(2) or p_base.group(3)
        return (
            g_radix == p_radix
            and len(g_digits) <= 100
            and len(p_digits) <= 100
            and int(g_digits) == int(p_digits)
        )
    if g_base is not None:
        return _exprs_equivalent(g_base.group(1), p_clean, deadline)
    if p_base is not None:
        return _exprs_equivalent(g_clean, p_base.group(1), deadline)

    if _exprs_equivalent(g_clean, p_clean, deadline):
        return True

    # Standalone angle boundary: `45^\circ` or `|x - 1|^\circ` matches its bare value,
    # while compound expressions (`\sin(90^\circ)`, `2 * 45^\circ`, `e - 50^\circ`)
    # and repeated markers (`1°°`) do not strip `°`.
    if g_clean.endswith("°") != p_clean.endswith("°"):
        marked = g_clean if g_clean.endswith("°") else p_clean
        if _is_standalone_postfix(marked, "°", deadline) and _exprs_equivalent(
            g_clean.removesuffix("°").strip(),
            p_clean.removesuffix("°").strip(),
            deadline,
        ):
            return True

    # Standalone percentage boundary: `50\%` or `|x - 1|\%` matches its bare value
    # (in addition to `0.5`, which already matched above via the postfix `%` operator),
    # while compound expressions (`2 \times 50\%`, `1 + 50\%`, `e - 50\%`) and repeated
    # markers (`50\%\%`) do not strip `%`.
    if g_clean.endswith("%") != p_clean.endswith("%"):
        marked = g_clean if g_clean.endswith("%") else p_clean
        if _is_standalone_postfix(marked, "%", deadline) and _exprs_equivalent(
            g_clean.removesuffix("%").strip(),
            p_clean.removesuffix("%").strip(),
            deadline,
        ):
            return True

    return False


def _is_textual_match(
    raw_gold: str, raw_pred: str, norm_gold: str, norm_pred: str
) -> bool:
    """Case-insensitive match restricted to prose/word answers (never variable formulas like `abc` vs `ABC`)."""
    g_words = norm_gold.split()
    p_words = norm_pred.split()
    if (
        len(g_words) >= 2
        and len(g_words) == len(p_words)
        and all(w.isalpha() for w in g_words)
        and any(len(w) >= 4 for w in g_words)
        and not any(
            w.lower() in _UNARY_FUNCS or w.lower() in _GREEK_VARS for w in g_words
        )
        and [w.lower() for w in g_words] == [w.lower() for w in p_words]
    ):
        return True

    g_text = _strip_ws(norm_gold)
    p_text = _strip_ws(norm_pred)
    g_low = g_text.lower()
    if g_low != p_text.lower():
        return False
    if _TEXT_WRAPPER_RE.search(raw_gold):
        return g_text.isalpha()
    return g_text.isalpha() and g_low in _TEXT_ANSWER_WORDS


def compare_math_answers(
    gold: str, prediction: str, *, timeout_seconds: int = 5
) -> bool:
    """Compare two extracted math answer strings for mathematical equivalence."""
    if len(gold) > _MATH_MAX_INPUT or len(prediction) > _MATH_MAX_INPUT:
        return False
    deadline = time.monotonic() + max(0.1, float(timeout_seconds))
    try:
        norm_gold = _normalize_latex(gold)
        norm_pred = _normalize_latex(prediction)
    except _MathParseError:
        g_stripped = _strip_tex_delimiters(gold)
        p_stripped = _strip_tex_delimiters(prediction)
        return bool(g_stripped) and _same_normalized_text(g_stripped, p_stripped)

    try:
        if _compare_math_normalized(norm_gold, norm_pred, deadline):
            return True
    except RecursionError:
        return False
    return _is_textual_match(gold, prediction, norm_gold, norm_pred)
