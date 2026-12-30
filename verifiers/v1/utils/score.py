from __future__ import annotations

import cmath
import math
import re
import time
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from itertools import chain
from typing import TYPE_CHECKING, Any

from verifiers.v1.errors import SandboxError

if TYPE_CHECKING:
    from verifiers.v1.runtimes import Runtime
    from verifiers.v1.trace import Trace

BOXED_START = "\\boxed{"
ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
PYTEST_OUTCOMES = ("PASSED", "FAILED", "ERROR", "SKIPPED", "XFAIL", "XPASS")

# --- Self-contained LaTeX math parser & verifier ---

_MATH_MAX_EXACT_BITS = 4096
_MATH_MAX_INPUT = 4096
_MATH_MAX_DEPTH = 64
_MATH_MAX_NODES = 1024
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
        "overline",
        "underline",
        "hat",
        "tilde",
        "bar",
        "vec",
        "pmod",
        "pod",
        "displaystyle",
        "textstyle",
        "scriptstyle",
        "scriptscriptstyle",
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

_SHORTHAND_FRAC_RE = re.compile(r"\\(?:d|t|c)?frac([0-9a-zA-Z])([0-9a-zA-Z])")
_SHORTHAND_SQRT_RE = re.compile(r"\\sqrt([0-9a-zA-Z])")
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}(?:\D|$))")
_CURRENCY_RE = re.compile(r"(?:\\\$|\$)")
_PERCENT_CMD_RE = re.compile(r"\\%")
_DEGREE_RE = re.compile(r"\^\s*\{\s*\\circ\s*\}|\^\s*\\circ|°")
_LEADING_EQ_RE = re.compile(r"^[a-zA-Z]\s*=\s*")
_TEXT_UNIT_SUFFIX_RE = re.compile(
    r"(?:\s|\\,|\\;|\\:|\\!|\\quad|\\qquad)+(?:\\text|\\mathrm|\\mbox|\\operatorname)\s*\{[^}]*\}\s*$"
)
_BARE_UNIT_SUFFIX_RE = re.compile(
    r"\s+(?:degrees?|deg|radians?|rad|meters?|metres?|cm|mm|km|m|kg|g|mg|lb|lbs|oz|"
    r"seconds?|secs?|s|minutes?|mins?|hours?|hrs?|days?|years?|dollars?|cents?|percent|"
    r"units?|square\s+units?|cubic\s+units?)\.?\s*$",
    re.IGNORECASE,
)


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
    )

    # Strip trailing unit annotations like `\text{ cm}` or ` meters`.
    s = _TEXT_UNIT_SUFFIX_RE.sub("", s).strip()
    s = _BARE_UNIT_SUFFIX_RE.sub("", s).strip()

    # Strip currency markers (`$50` or `\$50`) and normalize `\%` -> `%`.
    s = _CURRENCY_RE.sub("", s)
    s = _PERCENT_CMD_RE.sub("%", s)
    # Strip trailing degree markers (`45^\circ`, `45°`) so `45^\circ` matches `45`.
    s = _DEGREE_RE.sub("", s)

    # Expand shorthand `\frac12` -> `\frac{1}{2}` and `\sqrt2` -> `\sqrt{2}`.
    s = _SHORTHAND_FRAC_RE.sub(r"\\frac{\1}{\2}", s)
    s = _SHORTHAND_SQRT_RE.sub(r"\\sqrt{\1}", s)

    # Normalize `\dfrac`, `\tfrac`, `\cfrac` -> `\frac`; `\dbinom`, `\tbinom` -> `\binom`.
    s = re.sub(r"\\(?:d|t|c)frac\b", r"\\frac", s)
    s = re.sub(r"\\(?:d|t)binom\b", r"\\binom", s)

    # Replace `\cdot`, `\times`, `\ast` with `*` and `\div` with `/`.
    s = re.sub(r"\\(?:cdot|times|ast)\b", " * ", s)
    s = re.sub(r"\\div\b", " / ", s)

    # Normalize `\langle` / `\rangle`, `\lvert` / `\rvert`, `\lfloor` / `\rfloor`, `\lceil` / `\rceil`.
    s = re.sub(r"\\(?:l|r)vert\b", "|", s)
    s = re.sub(r"\\langle\b", "(", s)
    s = re.sub(r"\\rangle\b", ")", s)

    # Unwrap styling commands (`\text{...}`, `\mathrm{...}`, `\boxed{...}`) and drop spacing/sizing.
    out: list[str] = []
    idx = 0
    n = len(s)
    while idx < n:
        ch = s[idx]
        if ch == "\\":
            if idx + 1 >= n:
                break
            nxt = s[idx + 1]
            if nxt in "{}$%&_":
                # Keep `\{` and `\}` as set braces; drop other escaped punctuation spacing.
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
                # Commands like `\hspace{...}` or `\phantom{...}` consume one brace arg.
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
                    out.append(inner)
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

    s = "".join(out).strip()

    # Strip thousands-separator commas inside numbers (`1,234,567` -> `1234567`) only
    # when not a short comma-separated list of distinct values (3-digit groups).
    s = _THOUSANDS_RE.sub("", s)
    return s.strip()


def _canonical_text(raw: str) -> str:
    """Fallback normalized string for symbolic/textual answers (e.g. `yes`, `A`, `2x + 1`)."""
    try:
        s = _normalize_latex(raw)
    except _MathParseError:
        s = _strip_tex_delimiters(raw)
    s = re.sub(r"\s+", "", s).lower()
    return s


# --- AST & recursive-descent parser for LaTeX math ---

_Expr = tuple[Any, ...]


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
            # Scientific notation like `1.5e-3` or `2E4`.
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
            if low in _UNARY_FUNCS or low in _CONST_NAMES or low in {"inf", "nan"}:
                tokens.append(_Token("WORD", low))
            else:
                # Split multi-letter math runs like `xy` into individual variables `x`, `y`.
                for letter in word:
                    tokens.append(_Token("VAR", letter))
            continue
        if ch in "+-*/^_(),[]{}|%!=":
            tokens.append(_Token(ch, ch))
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
            op = self.consume().kind
            right = self.parse_mul(depth + 1)
            left = (op, left, right)
        return left

    def _starts_implicit_mul(self, tok: _Token) -> bool:
        if tok.kind in ("NUM", "VAR", "WORD", "(", "{"):
            return True
        return tok.kind == "CMD" and tok.value not in {
            "pm",
            "mp",
            "le",
            "ge",
            "ne",
            "cup",
            "rfloor",
            "rceil",
        }

    def parse_mul(self, depth: int) -> _Expr:
        self._tick(depth)
        left = self.parse_unary(depth + 1)
        while True:
            tok = self.peek()
            if tok.kind in ("*", "/"):
                op = self.consume().kind
                right = self.parse_unary(depth + 1)
                left = (op, left, right)
            elif self._starts_implicit_mul(tok):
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
        while True:
            tok = self.peek()
            if tok.kind == "!":
                self.consume()
                node = ("fact", node)
            elif tok.kind == "%":
                self.consume()
                node = ("/", node, ("num", 100.0, "100"))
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
        # Optional base subscript for `\log_2(x)` or `\log_{10}(x)`.
        base_expr: _Expr | None = None
        if fname in {"log10", "ln"} and self.peek().kind == "_":
            self.consume("_")
            base_expr = self._parse_group_or_atom(depth + 1)

        # Optional trig/function power like `\sin^2(x)` or `\sin^{-1}(x)`.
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
            # Bare argument like `\sin \pi` or `\ln 2` binds tightly to power/mul atom.
            arg = self.parse_power(depth + 1)

        if base_expr is not None:
            call: _Expr = ("logbase", arg, base_expr)
        else:
            call = ("func", fname, arg)

        if power_expr is not None:
            # Handle inverse trig `\sin^{-1}(x)` -> `asin(x)`.
            if (
                fname in {"sin", "cos", "tan"}
                and power_expr[0] == "neg"
                and power_expr[1][0] == "num"
                and power_expr[1][1] == 1.0
            ):
                return ("func", "a" + fname, arg)
            return ("^", call, power_expr)
        return call

    def parse_atom(self, depth: int) -> _Expr:
        self._tick(depth)
        tok = self.peek()
        if tok.kind == "NUM":
            self.consume()
            return ("num", float(tok.value), tok.value)
        if tok.kind == "VAR":
            self.consume()
            name = tok.value
            # Allow subscripted variable like `x_1` or `x_{1}` as a single variable name.
            if self.peek().kind == "_":
                self.consume("_")
                if self.peek().kind == "{":
                    self.consume("{")
                    parts: list[str] = []
                    while self.peek().kind not in ("}", "EOF"):
                        parts.append(self.consume().value)
                    self.consume("}")
                    name = f"{name}_{''.join(parts)}"
                else:
                    name = f"{name}_{self.consume().value}"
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
            # Treat Greek letters like `\alpha`, `\theta` as symbolic variables.
            if cmd in {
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
            }:
                return ("var", cmd)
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
        if tok.kind == "|":
            self.consume("|")
            inner = self.parse_add(depth + 1)
            self.consume("|")
            return ("func", "abs", inner)
        raise _MathParseError(f"unexpected token {tok.kind!r} ({tok.value!r})")


def _collect_vars(node: _Expr, out: set[str]) -> None:
    tag = node[0]
    if tag == "var":
        out.add(node[1])
    elif tag in ("neg", "fact"):
        _collect_vars(node[1], out)
    elif tag == "func":
        _collect_vars(node[2], out)
    elif tag in ("+", "-", "*", "/", "^", "binom", "nthroot", "logbase"):
        _collect_vars(node[1], out)
        _collect_vars(node[2], out)


def _eval_expr(node: _Expr, env: dict[str, complex], deadline: float) -> complex:
    if time.monotonic() > deadline:
        raise _MathParseError("evaluation timeout")
    tag = node[0]
    if tag == "num":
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
        # Prefer real-valued power for negative real bases with exact integer exponents.
        if (
            abs(base.imag) < 1e-12
            and abs(exp.imag) < 1e-12
            and base.real < 0
            and abs(exp.real - round(exp.real)) < 1e-12
        ):
            return complex(base.real ** round(exp.real))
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
    return abs(a - b) <= max(_MATH_ABS_TOL, _MATH_REL_TOL * max(abs(a), abs(b)))


def _parse_expr(norm: str, deadline: float) -> _Expr:
    tokens = _tokenize_math(norm)
    return _MathParser(tokens, deadline).parse()


def _exact_fits(val: Fraction) -> bool:
    return (
        val.numerator.bit_length() <= _MATH_MAX_EXACT_BITS
        and val.denominator.bit_length() <= _MATH_MAX_EXACT_BITS
    )


def _eval_exact(node: _Expr, deadline: float) -> Fraction | None:
    """Evaluate a pure rational expression exactly with arbitrary precision, or return None."""
    if time.monotonic() > deadline:
        raise _MathParseError("evaluation timeout")
    tag = node[0]
    if tag == "num":
        try:
            val = Fraction(Decimal(node[2]))
        except (InvalidOperation, ValueError):
            return None
        return val if _exact_fits(val) else None
    if tag == "neg":
        val = _eval_exact(node[1], deadline)
        return None if val is None else -val
    if tag == "+":
        a, b = _eval_exact(node[1], deadline), _eval_exact(node[2], deadline)
        if a is None or b is None:
            return None
        res = a + b
        return res if _exact_fits(res) else None
    if tag == "-":
        a, b = _eval_exact(node[1], deadline), _eval_exact(node[2], deadline)
        if a is None or b is None:
            return None
        res = a - b
        return res if _exact_fits(res) else None
    if tag == "*":
        a, b = _eval_exact(node[1], deadline), _eval_exact(node[2], deadline)
        if a is None or b is None:
            return None
        res = a * b
        return res if _exact_fits(res) else None
    if tag == "/":
        a, b = _eval_exact(node[1], deadline), _eval_exact(node[2], deadline)
        if a is None or b is None:
            return None
        if b == 0:
            raise _MathParseError("division by zero")
        res = a / b
        return res if _exact_fits(res) else None
    if tag == "^":
        a, b = _eval_exact(node[1], deadline), _eval_exact(node[2], deadline)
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
        val = _eval_exact(node[1], deadline)
        if (
            val is None
            or val.denominator != 1
            or val.numerator < 0
            or val.numerator > 400
        ):
            return None
        return Fraction(math.factorial(val.numerator))
    if tag == "binom":
        nv, kv = _eval_exact(node[1], deadline), _eval_exact(node[2], deadline)
        if (
            nv is None
            or kv is None
            or nv.denominator != 1
            or kv.denominator != 1
            or nv.numerator > 1000
            or kv.numerator < 0
            or kv.numerator > nv.numerator
        ):
            return None
        res = Fraction(math.comb(nv.numerator, kv.numerator))
        return res if _exact_fits(res) else None
    if tag == "func" and node[1] in {"abs", "floor", "ceil"}:
        val = _eval_exact(node[2], deadline)
        if val is None:
            return None
        if node[1] == "abs":
            return abs(val)
        if node[1] == "floor":
            return Fraction(math.floor(val))
        return Fraction(math.ceil(val))
    return None


def _exprs_equivalent(a_norm: str, b_norm: str, deadline: float) -> bool:
    try:
        ast_a = _parse_expr(a_norm, deadline)
        ast_b = _parse_expr(b_norm, deadline)
    except (_MathParseError, ValueError, OverflowError):
        return False

    vars_a: set[str] = set()
    vars_b: set[str] = set()
    _collect_vars(ast_a, vars_a)
    _collect_vars(ast_b, vars_b)
    all_vars = sorted(vars_a | vars_b)

    if not all_vars:
        try:
            exact_a = _eval_exact(ast_a, deadline)
            exact_b = _eval_exact(ast_b, deadline)
        except (_MathParseError, ValueError, OverflowError, ZeroDivisionError):
            return False
        if exact_a is not None and exact_b is not None:
            if exact_a == exact_b:
                return True
            # Exact integers must match exactly (avoids false positives on large integer IDs
            # or nearby integers like 9007199254740992 vs 9007199254740993).
            if exact_a.denominator == 1 and exact_b.denominator == 1:
                return False
            # Non-integer decimals/fractions (e.g. `1/3` vs `0.3333333`) still allow tolerance.
        try:
            val_a = _eval_expr(ast_a, {}, deadline)
            val_b = _eval_expr(ast_b, {}, deadline)
        except (_MathParseError, ValueError, OverflowError, ZeroDivisionError):
            return False
        return _complex_close(val_a, val_b)

    # Multi-point deterministic probe across positive reals so expressions like
    # `sqrt(x^2)` or `log(x*y) == log(x) + log(y)` evaluate cleanly in their real domain.
    state = _MATH_PROBE_SEED
    matched = 0
    for _ in range(_MATH_PROBE_POINTS * 2):
        env: dict[str, complex] = {}
        for var in all_vars:
            state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
            # Positive non-integer floats in (0.37, 4.37) to avoid poles at 0, 1, pi/2, etc.
            env[var] = complex(0.37 + (state / 0xFFFFFFFF) * 4.0)
        try:
            val_a = _eval_expr(ast_a, env, deadline)
            val_b = _eval_expr(ast_b, env, deadline)
        except (_MathParseError, ValueError, OverflowError, ZeroDivisionError):
            continue
        if not _complex_close(val_a, val_b):
            return False
        matched += 1
        if matched >= _MATH_PROBE_POINTS:
            return True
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


def _parse_container(norm: str) -> tuple[str, list[str]] | None:
    """Detect set `\\{a, b\\}`, tuple `(a, b)`, or interval `[a, b)` / `(a, b]` / `[a, b]`."""
    if norm.startswith(r"\{") and norm.endswith(r"\}"):
        inner = norm[2:-2].strip()
        items = _split_top_level(inner, ",") if inner else []
        return ("set", items)
    if (
        len(norm) >= 2
        and norm[0] in "(["
        and norm[-1] in ")]"
        and _is_single_wrapped(norm)
    ):
        inner = norm[1:-1].strip()
        items = _split_top_level(inner, ",")
        if len(items) >= 2:
            return (f"seq:{norm[0]}{norm[-1]}", items)
    return None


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


def _equations_equivalent(g_diff: str, p_diff: str, deadline: float) -> bool:
    """True when `g_diff = 0` and `p_diff = 0` represent the same equation (up to non-zero scale)."""
    if _exprs_equivalent(g_diff, p_diff, deadline) or _exprs_equivalent(
        g_diff, f"-({p_diff})", deadline
    ):
        return True
    try:
        ast_g = _parse_expr(g_diff, deadline)
        ast_p = _parse_expr(p_diff, deadline)
    except (_MathParseError, ValueError, OverflowError):
        return False
    vars_g: set[str] = set()
    vars_p: set[str] = set()
    _collect_vars(ast_g, vars_g)
    _collect_vars(ast_p, vars_p)
    all_vars = sorted(vars_g | vars_p)
    if not all_vars:
        return False
    state = _MATH_PROBE_SEED
    ratio: complex | None = None
    matched = 0
    for _ in range(_MATH_PROBE_POINTS * 2):
        env: dict[str, complex] = {}
        for var in all_vars:
            state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
            env[var] = complex(0.37 + (state / 0xFFFFFFFF) * 4.0)
        try:
            vg = _eval_expr(ast_g, env, deadline)
            vp = _eval_expr(ast_p, env, deadline)
        except (_MathParseError, ValueError, OverflowError, ZeroDivisionError):
            continue
        if abs(vp) < _MATH_ABS_TOL:
            if abs(vg) >= _MATH_ABS_TOL:
                return False
            continue
        cur = vg / vp
        if abs(cur) < _MATH_ABS_TOL:
            return False
        if ratio is None:
            ratio = cur
        elif not _complex_close(cur, ratio):
            return False
        matched += 1
        if matched >= _MATH_PROBE_POINTS:
            return True
    return matched >= 4


def _compare_unordered(g_items: list[str], p_items: list[str], deadline: float) -> bool:
    if len(g_items) != len(p_items):
        return False
    used = [False] * len(p_items)
    for gi in g_items:
        for idx, pi in enumerate(p_items):
            if not used[idx] and _compare_math_normalized(gi, pi, deadline):
                used[idx] = True
                break
        else:
            return False
    return True


def _compare_math_normalized(gold: str, pred: str, deadline: float) -> bool:
    if not gold or not pred:
        return False
    if gold == pred or _canonical_text(gold) == _canonical_text(pred):
        return True

    # Handle interval unions like `(-\infty, 0) \cup (1, \infty)`.
    gold_union = _split_top_level(gold, r"\cup")
    pred_union = _split_top_level(pred, r"\cup")
    if len(gold_union) > 1 or len(pred_union) > 1:
        return _compare_unordered(gold_union, pred_union, deadline)

    # Handle `a \pm b` (including unary `\pm b`) by expanding into two unordered solutions.
    g_pm = _split_top_level(gold, r"\pm")
    p_pm = _split_top_level(pred, r"\pm")
    if len(g_pm) == 2 and len(p_pm) == 2:
        g_pair = [f"{g_pm[0]} + {g_pm[1]}".strip(), f"{g_pm[0]} - {g_pm[1]}".strip()]
        p_pair = [f"{p_pm[0]} + {p_pm[1]}".strip(), f"{p_pm[0]} - {p_pm[1]}".strip()]
        return _compare_unordered(g_pair, p_pair, deadline)
    for expr_str, pm_parts in ((gold, g_pm), (pred, p_pm)):
        if len(pm_parts) == 2:
            lhs, rhs = pm_parts
            pair = [f"{lhs} + {rhs}".strip(), f"{lhs} - {rhs}".strip()]
            other = pred if expr_str is gold else gold
            other_cont = _parse_container(other)
            if other_cont is not None and other_cont[0] == "set":
                return _compare_unordered(pair, other_cont[1], deadline)
            other_list = _split_top_level(other, ",")
            if len(other_list) == 2:
                return _compare_unordered(pair, other_list, deadline)
            return False

    # Handle sets, tuples, and intervals.
    g_cont = _parse_container(gold)
    p_cont = _parse_container(pred)
    if g_cont is not None or p_cont is not None:
        if g_cont is None or p_cont is None:
            return False
        g_kind, g_items = g_cont
        p_kind, p_items = p_cont
        if g_kind != p_kind or len(g_items) != len(p_items):
            return False
        if g_kind == "set":
            return _compare_unordered(g_items, p_items, deadline)
        return all(
            _compare_math_normalized(gi, pi, deadline)
            for gi, pi in zip(g_items, p_items)
        )

    # Handle comma-separated answer lists like `1, 2` vs `2, 1`.
    g_list = _split_top_level(gold, ",")
    p_list = _split_top_level(pred, ",")
    if len(g_list) > 1 or len(p_list) > 1:
        if len(g_list) != len(p_list):
            return False
        if all(
            _compare_math_normalized(gi, pi, deadline) for gi, pi in zip(g_list, p_list)
        ):
            return True
        return _compare_unordered(g_list, p_list, deadline)

    # Handle equations: `x = 5` vs `5` or `y = 2x + 1` vs `2x - y + 1 = 0`.
    g_eq = _split_top_level(gold, "=")
    p_eq = _split_top_level(pred, "=")
    if len(g_eq) == 2 and len(p_eq) == 1 and _LEADING_EQ_RE.match(gold):
        return _compare_math_normalized(g_eq[1], pred, deadline)
    if len(p_eq) == 2 and len(g_eq) == 1 and _LEADING_EQ_RE.match(pred):
        return _compare_math_normalized(gold, p_eq[1], deadline)
    if len(g_eq) == 2 and len(p_eq) == 2:
        g_diff = f"({g_eq[0]}) - ({g_eq[1]})"
        p_diff = f"({p_eq[0]}) - ({p_eq[1]})"
        return _equations_equivalent(g_diff, p_diff, deadline)

    return _exprs_equivalent(gold, pred, deadline)


def extract_boxed_answer(text: str, strict: bool = False) -> str:
    start = text.rfind(BOXED_START)
    if start == -1:
        return "" if strict else text

    # Begin the depth walk at the first close and avoid copying trailing prose.
    answer_start = start + len(BOXED_START)
    end = text.find("}", answer_start)
    if end == -1:
        return "" if strict else text
    depth = text.count("{", answer_start, end)
    if not depth:
        return text[answer_start:end]
    for index in range(end + 1, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if not depth:
                return text[answer_start:index]

    return "" if strict else text


async def read_answer_file_or_last_reply(
    runtime: Runtime, path: str, trace: Trace
) -> str:
    try:
        answer = (await runtime.read(path)).decode(errors="replace").strip()
    except (FileNotFoundError, OSError, SandboxError):
        answer = ""
    return answer or trace.last_reply


def _answer_text(content: str | None) -> str | None:
    """Skip reasoning without copying the discarded prefix."""
    if not content:
        return None
    end = content.rfind("</think>")
    if end >= 0:
        return content[end + len("</think>") :]
    return None if "<think>" in content else content


def parse_judge_choice(
    content: str | None, choices: Sequence[str] = ("A", "B", "C")
) -> str | None:
    answer = _answer_text(content)
    if answer is None:
        return None

    text = answer.strip()
    text_upper = text.upper()
    choices_by_upper = {choice.upper(): choice for choice in choices}
    if len(text_upper) == 1 and text_upper.isalnum():
        return choices_by_upper.get(text_upper)
    allowed = "|".join(map(re.escape, choices_by_upper))
    choice_re = rf"(?<!\w)({allowed})(?!\w)"
    horizontal_space = r"[^\S\n]"
    # Keep trailing whitespace inside each optional group. Adjacent runs of
    # whitespace would retry every possible split when a choice is missing.
    final_choices = re.findall(
        rf"^{horizontal_space}*FINAL{horizontal_space}+"
        rf"(?:JUDGMENT|ANSWER|VERDICT){horizontal_space}*"
        rf"(?:IS{horizontal_space}*)?(?:[:-]{horizontal_space}*)?{choice_re}",
        text_upper,
        re.MULTILINE,
    )
    if final_choices:
        return choices_by_upper.get(final_choices[-1])

    if boxed := extract_boxed_answer(text, strict=True).strip():
        text_upper = boxed.upper()
    verdict_re = (
        rf"(?:^|\n){horizontal_space}*(?:FINAL\s+JUDGMENT|FINAL\s+ANSWER|FINAL\s+VERDICT|"
        r"JUDGMENT|VERDICT|ANSWER)\s*(?:IS\s*)?(?:[:-]\s*)?"
    )

    verdict = re.search(verdict_re, text_upper)
    if verdict:
        match = re.search(choice_re, text_upper[verdict.end() :])
        return choices_by_upper.get(match.group(1)) if match else None

    matches = re.findall(choice_re, text_upper)
    return choices_by_upper.get(matches[-1]) if matches else None


def verify_boxed_math_answer(
    response: str | None, answer: str, *, timeout_seconds: int = 5
) -> float:
    prediction_text = _answer_text(response)
    if prediction_text is None:
        return 0.0
    prediction = extract_boxed_answer(prediction_text, strict=True).strip()
    gold = (extract_boxed_answer(answer, strict=True) or answer).strip()
    if not prediction or not gold:
        return 0.0

    deadline = time.monotonic() + max(0.1, float(timeout_seconds))
    try:
        norm_gold = _normalize_latex(gold)
        norm_pred = _normalize_latex(prediction)
        return float(_compare_math_normalized(norm_gold, norm_pred, deadline))
    except _MathParseError:
        return float(_canonical_text(gold) == _canonical_text(prediction))


def compare_stdout_results(
    exec_stdout: str, expected: str, *, tolerance: float = 1e-3
) -> bool:
    if exec_stdout.strip() == expected.strip():
        return True

    actual_tokens = exec_stdout.split()
    expected_tokens = expected.split()
    if actual_tokens == expected_tokens:
        return True
    if len(actual_tokens) != len(expected_tokens) or not actual_tokens:
        return False

    # Code datasets often allow tiny floating-point drift in stdout.
    try:
        actual_numbers = [Decimal(token) for token in actual_tokens]
        expected_numbers = [Decimal(token) for token in expected_tokens]
    except (InvalidOperation, ValueError):
        return False
    if not all(map(Decimal.is_finite, chain(actual_numbers, expected_numbers))):
        return False

    limit = Decimal(str(tolerance))
    return all(
        abs(actual - expected) <= limit
        for actual, expected in zip(actual_numbers, expected_numbers)
    )


def parse_pytest_outcomes(output: str | None) -> dict[str, str]:
    outcomes: dict[str, str] = {}
    for raw_line in ANSI_RE.sub("", output or "").splitlines():
        parts = raw_line.strip().split(maxsplit=1)
        if len(parts) != 2:
            continue

        outcome, test_id = parts
        if outcome not in PYTEST_OUTCOMES:
            continue

        # SKIPPED short-summary rows use "[N] file.py:line: reason", not a node id.
        if test_id.startswith("["):
            continue

        # A parameterized node ID can itself contain the reason separator.
        if outcome in ("FAILED", "ERROR", "XFAIL", "XPASS"):
            start = depth = 0
            while (end := test_id.find(" - ", start)) != -1:
                depth += test_id.count("[", start, end) - test_id.count("]", start, end)
                if not depth:
                    test_id = test_id[:end]
                    break
                start = end + 3
        outcomes[test_id.rstrip()] = outcome
    return outcomes
