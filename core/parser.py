"""Safe mathematical parser for Linear, Integer, and Fractional Programming problems.

No eval() or exec() is used anywhere. Supports exact Fraction parsing from integers,
decimals, and rational expressions.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import re
from typing import Literal

from core.problem import (
    Constraint,
    ConstraintOperator,
    FractionalObjective,
    LinearExpression,
    LPProblem,
    ObjectiveSense,
    VariableSpec,
)
from utils.fractions import to_fraction


class ParseError(Exception):
    """Raised when the mathematical input cannot be parsed."""

    def __init__(
        self,
        message: str,
        line_number: int | None = None,
        line_text: str | None = None,
    ) -> None:
        self.message = message
        self.line_number = line_number
        self.line_text = line_text
        prefix = f"Line {line_number}: " if line_number is not None else ""
        suffix = f" -> `{line_text}`" if line_text else ""
        super().__init__(f"{prefix}{message}{suffix}")


@dataclass
class _Token:
    kind: Literal["SIGN", "NUM", "VAR", "MUL"]
    value: str


_TOKEN_RE = re.compile(
    r"\s*(?:"
    r"(?P<SIGN>[+-])"
    r"|(?P<NUM>(?:\d+\.\d*|\.\d+|\d+)(?:/\d+)?)"
    r"|(?P<VAR>[A-Za-z][A-Za-z0-9_]*)"
    r"|(?P<MUL>\*)"
    r")"
)


def _strip_comment(line: str) -> str:
    for marker in ("#", "//"):
        idx = line.find(marker)
        if idx != -1:
            line = line[:idx]
    return line.strip()


def _parse_number(num_str: str, line_number: int, line_text: str) -> Fraction:
    if "/" in num_str:
        parts = num_str.split("/")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ParseError(f"Invalid fraction literal '{num_str}'.", line_number, line_text)
        num = to_fraction(parts[0])
        den = to_fraction(parts[1])
        if den == 0:
            raise ParseError("Division by zero in coefficient.", line_number, line_text)
        return num / den
    return to_fraction(num_str)


def parse_linear_expression(
    expr_str: str,
    line_number: int | None = None,
    line_text: str | None = None,
) -> LinearExpression:
    """Safely parse a linear expression such as '3x1 - 1/2 x2 + 4.5'."""
    text = expr_str.strip()
    if not text:
        raise ParseError("Empty mathematical expression.", line_number, line_text)

    pos = 0
    tokens: list[_Token] = []
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if not match:
            bad_char = text[pos]
            raise ParseError(
                f"Unexpected character '{bad_char}' in expression '{expr_str}'.",
                line_number,
                line_text,
            )
        kind = match.lastgroup
        assert kind is not None
        tokens.append(_Token(kind=kind, value=match.group(kind)))  # type: ignore[arg-type]
        pos = match.end()

    terms: dict[str, Fraction] = {}
    constant = Fraction(0)

    i = 0
    n = len(tokens)
    expect_term = True
    while i < n:
        sign = 1
        if tokens[i].kind == "SIGN":
            sign = 1 if tokens[i].value == "+" else -1
            i += 1
            if i >= n:
                raise ParseError("Trailing '+' or '-' in expression.", line_number, line_text)
        elif not expect_term:
            raise ParseError(
                f"Expected '+' or '-' before '{tokens[i].value}'.",
                line_number,
                line_text,
            )

        if tokens[i].kind == "SIGN":
            raise ParseError("Consecutive '+' or '-' operators are not allowed.", line_number, line_text)

        coeff = Fraction(sign)
        if tokens[i].kind == "NUM":
            coeff *= _parse_number(tokens[i].value, line_number or 0, line_text or expr_str)
            i += 1
            if i < n and tokens[i].kind == "MUL":
                i += 1
                if i >= n or tokens[i].kind != "VAR":
                    raise ParseError("Expected variable after '*'.", line_number, line_text)
            if i < n and tokens[i].kind == "VAR":
                var_name = tokens[i].value
                terms[var_name] = terms.get(var_name, Fraction(0)) + coeff
                i += 1
            else:
                constant += coeff
        elif tokens[i].kind == "VAR":
            var_name = tokens[i].value
            terms[var_name] = terms.get(var_name, Fraction(0)) + coeff
            i += 1
        else:
            raise ParseError(
                f"Unexpected token '{tokens[i].value}' in expression.",
                line_number,
                line_text,
            )
        expect_term = False

    # Drop zero coefficients unless needed? Keep non-zero, but track variable names separately.
    cleaned_terms = {k: v for k, v in terms.items() if v != 0}
    return LinearExpression(terms=cleaned_terms, constant=constant)


def _extract_vars_from_expr(expr_str: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z0-9_]*", expr_str)


def _parse_objective_line(
    line: str, line_number: int
) -> tuple[ObjectiveSense, LinearExpression | None, FractionalObjective | None, list[str]]:
    match = re.match(
        r"^(maximize|max|minimize|min)\b\s*(?:([A-Za-z][A-Za-z0-9_]*)\s*=|:)?\s*(.+)$",
        line,
        flags=re.IGNORECASE,
    )
    if not match:
        raise ParseError(
            "Invalid objective syntax. Expected e.g. 'Maximize Z = 3x1 + 5x2'.",
            line_number,
            line,
        )
    sense_kw = match.group(1).lower()
    sense = ObjectiveSense.MAXIMIZE if sense_kw in ("maximize", "max") else ObjectiveSense.MINIMIZE
    rhs_expr = match.group(3).strip()
    if rhs_expr.startswith("="):
        rhs_expr = rhs_expr[1:].strip()

    # Check for fractional objective: (num) / (den)
    frac_match = re.match(r"^\((.+)\)\s*/\s*\((.+)\)$", rhs_expr)
    if frac_match:
        num_str = frac_match.group(1).strip()
        den_str = frac_match.group(2).strip()
        num_expr = parse_linear_expression(num_str, line_number, line)
        den_expr = parse_linear_expression(den_str, line_number, line)
        seen_vars = _extract_vars_from_expr(num_str) + _extract_vars_from_expr(den_str)
        return sense, None, FractionalObjective(numerator=num_expr, denominator=den_expr), seen_vars

    if "/" in rhs_expr and ("(" in rhs_expr or ")" in rhs_expr):
        raise ParseError(
            "Fractional objective must be written as '(numerator) / (denominator)'.",
            line_number,
            line,
        )

    lin_expr = parse_linear_expression(rhs_expr, line_number, line)
    seen_vars = _extract_vars_from_expr(rhs_expr)
    return sense, lin_expr, None, seen_vars


def _is_restriction_line(line: str) -> bool:
    low = line.lower().strip()
    if re.search(r"\b(unrestricted|free|urs|integer|int)\b", low):
        return True
    # e.g. "x1, x2 >= 0" or "x1 >= 0, x2 >= 0"
    if re.match(
        r"^[A-Za-z][A-Za-z0-9_]*(?:\s*(?:,\s*[A-Za-z][A-Za-z0-9_]*|(?:\s*>=\s*0)))+$",
        line.strip(),
    ):
        return True
    return False


def _apply_restriction_line(
    line: str,
    line_number: int,
    variables: dict[str, VariableSpec],
) -> None:
    # Split comma-separated clauses if each clause has its own restriction keyword
    clauses = [c.strip() for c in line.split(",") if c.strip()]
    individual_mode = all(
        re.search(r"(>=\s*0|\b(unrestricted|free|urs|integer|int)\b)", c, re.IGNORECASE)
        for c in clauses
    )
    if individual_mode and len(clauses) > 1:
        for clause in clauses:
            _apply_restriction_line(clause, line_number, variables)
        return

    # Single shared restriction like "x1, x2 >= 0" or "x1, x2 integer" or "x1, x2 >= 0, integer"
    has_nonneg = bool(re.search(r">=\s*0\b", line))
    has_unrestricted = bool(re.search(r"\b(unrestricted|free|urs)\b", line, re.IGNORECASE))
    has_integer = bool(re.search(r"\b(integer|int)\b", line, re.IGNORECASE))

    if has_nonneg and has_unrestricted:
        raise ParseError(
            "A variable declaration cannot be both '>= 0' and 'unrestricted/free'.",
            line_number,
            line,
        )

    # Extract variable names (excluding keywords)
    cleaned = re.sub(
        r"\b(unrestricted|free|urs|integer|int)\b", "", line, flags=re.IGNORECASE
    )
    cleaned = re.sub(r">=\s*0", "", cleaned)
    var_names = re.findall(r"[A-Za-z][A-Za-z0-9_]*", cleaned)
    if not var_names:
        raise ParseError("No variable names found in variable restriction.", line_number, line)

    for v in var_names:
        spec = variables.setdefault(v, VariableSpec(name=v))
        if has_unrestricted:
            spec.non_negative = False
        if has_nonneg:
            spec.non_negative = True
        if has_integer:
            spec.is_integer = True


def _parse_constraint_line(
    line: str,
    line_number: int,
    constraint_idx: int,
) -> tuple[Constraint, list[str]]:
    # Strip optional label like "C1:" or "1)"
    body = re.sub(r"^(?:[A-Za-z][A-Za-z0-9_]*\s*:|\d+\s*[):])\s*", "", line).strip()
    body = body.replace("≤", "<=").replace("≥", ">=")

    op_match = re.search(r"(<=|>=|=)", body)
    if not op_match:
        raise ParseError(
            "Constraint must contain '<=', '>=' or '='.",
            line_number,
            line,
        )

    op_str = op_match.group(1)
    lhs_str = body[: op_match.start()].strip()
    rhs_str = body[op_match.end() :].strip()

    if not lhs_str or not rhs_str:
        raise ParseError("Constraint must have expressions on both sides of the operator.", line_number, line)
    if re.search(r"(<=|>=|=)", rhs_str):
        raise ParseError("Constraint contains multiple comparison operators.", line_number, line)

    lhs_expr = parse_linear_expression(lhs_str, line_number, line)
    rhs_expr = parse_linear_expression(rhs_str, line_number, line)

    # Normalize (lhs_terms - rhs_terms) op (rhs_const - lhs_const)
    combined_coeffs: dict[str, Fraction] = dict(lhs_expr.terms)
    for v, c in rhs_expr.terms.items():
        combined_coeffs[v] = combined_coeffs.get(v, Fraction(0)) - c
    combined_coeffs = {k: v for k, v in combined_coeffs.items() if v != 0}
    if not combined_coeffs:
        raise ParseError("Constraint has no decision variables.", line_number, line)

    final_rhs = rhs_expr.constant - lhs_expr.constant
    op = ConstraintOperator(op_str)
    seen_vars = _extract_vars_from_expr(lhs_str) + _extract_vars_from_expr(rhs_str)
    return (
        Constraint(
            name=f"C{constraint_idx}",
            coefficients=combined_coeffs,
            operator=op,
            rhs=final_rhs,
            line_number=line_number,
        ),
        seen_vars,
    )


def parse_problem(text: str, name: str = "User Problem") -> LPProblem:
    """Parse raw mathematical LP/ILP/FLP text into a structured LPProblem."""
    if not text or not text.strip():
        raise ParseError("Problem text is empty.")

    lines = text.splitlines()
    sense: ObjectiveSense | None = None
    linear_obj: LinearExpression | None = None
    frac_obj: FractionalObjective | None = None
    variables: dict[str, VariableSpec] = {}
    constraints: list[Constraint] = []
    in_subject_to = False

    def register_vars(vnames: list[str]) -> None:
        for v in vnames:
            variables.setdefault(v, VariableSpec(name=v))

    for idx, raw_line in enumerate(lines, start=1):
        line = _strip_comment(raw_line)
        if not line:
            continue

        low = line.lower()
        if low in ("end", "end."):
            break

        if re.match(r"^(subject\s+to|s\.t\.|st|constraints)\s*:?\s*$", low):
            if sense is None:
                raise ParseError(
                    "'Subject to' appeared before the objective function.",
                    idx,
                    line,
                )
            in_subject_to = True
            continue

        # Support inline "Subject to: x1 + x2 <= 4"
        st_inline = re.match(
            r"^(?:subject\s+to|s\.t\.|st|constraints)\s*:?\s+(.+)$",
            line,
            flags=re.IGNORECASE,
        )
        if st_inline:
            if sense is None:
                raise ParseError(
                    "'Subject to' appeared before the objective function.",
                    idx,
                    line,
                )
            in_subject_to = True
            line = st_inline.group(1).strip()

        if sense is None:
            sense, linear_obj, frac_obj, seen = _parse_objective_line(line, idx)
            register_vars(seen)
            continue

        if _is_restriction_line(line):
            _apply_restriction_line(line, idx, variables)
            continue

        # Otherwise it must be a constraint
        constr, seen = _parse_constraint_line(line, idx, len(constraints) + 1)
        register_vars(seen)
        constraints.append(constr)
        _ = in_subject_to

    if sense is None or (linear_obj is None and frac_obj is None):
        raise ParseError("No objective function found. Start with 'Maximize Z = ...' or 'Minimize Z = ...'.")
    if not constraints:
        raise ParseError("At least one constraint is required.")
    if not variables:
        raise ParseError("No decision variables found in the problem.")

    return LPProblem(
        sense=sense,
        objective=linear_obj,
        fractional_objective=frac_obj,
        variables=variables,
        constraints=constraints,
        raw_text=text,
        name=name,
    )
