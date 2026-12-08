"""Formatting utilities for LaTeX equations and styled Simplex tableaus."""

from __future__ import annotations

from fractions import Fraction
import pandas as pd

from core.problem import ConstraintOperator, LinearExpression, LPProblem
from core.result import TableauSnapshot
from utils.fractions import format_fraction_latex


def _expr_to_latex(expr: LinearExpression, var_order: list[str]) -> str:
    parts: list[str] = []
    for v in var_order:
        c = expr.coeff(v)
        if c == 0:
            continue
        abs_c = abs(c)
        c_tex = "" if abs_c == 1 else format_fraction_latex(abs_c) + r"\,"
        if not parts:
            parts.append(f"{'-' if c < 0 else ''}{c_tex}{v}")
        else:
            parts.append(f"{' - ' if c < 0 else ' + '}{c_tex}{v}")
    if expr.constant != 0:
        if not parts:
            parts.append(format_fraction_latex(expr.constant))
        else:
            parts.append(
                f"{' - ' if expr.constant < 0 else ' + '}{format_fraction_latex(abs(expr.constant))}"
            )
    return "".join(parts) if parts else "0"


def format_problem_latex(problem: LPProblem) -> str:
    """Render an LPProblem as a clean LaTeX aligned block."""
    var_order = problem.variable_names
    sense = r"\text{Maximize}" if problem.sense.value == "Maximize" else r"\text{Minimize}"

    if problem.is_fractional and problem.fractional_objective is not None:
        num_tex = _expr_to_latex(problem.fractional_objective.numerator, var_order)
        den_tex = _expr_to_latex(problem.fractional_objective.denominator, var_order)
        obj_line = rf"{sense}\quad Z &= \frac{{{num_tex}}}{{{den_tex}}}"
    elif problem.objective is not None:
        obj_tex = _expr_to_latex(problem.objective, var_order)
        obj_line = rf"{sense}\quad Z &= {obj_tex}"
    else:
        obj_line = ""

    constr_lines: list[str] = []
    op_map = {
        ConstraintOperator.LE: r"\le",
        ConstraintOperator.GE: r"\ge",
        ConstraintOperator.EQ: "=",
    }
    for c in problem.constraints:
        lhs_expr = LinearExpression(terms=c.coefficients, constant=Fraction(0))
        lhs_tex = _expr_to_latex(lhs_expr, var_order)
        rhs_tex = format_fraction_latex(c.rhs)
        constr_lines.append(rf"&\quad {lhs_tex} {op_map[c.operator]} {rhs_tex}")

    nonneg = [v for v, s in problem.variables.items() if s.non_negative]
    unrest = [v for v, s in problem.variables.items() if not s.non_negative]
    int_vars = [v for v, s in problem.variables.items() if s.is_integer]

    restr_parts: list[str] = []
    if nonneg:
        restr_parts.append(rf"{', '.join(nonneg)} \ge 0")
    if unrest:
        restr_parts.append(rf"{', '.join(unrest)} \in \mathbb{{R}}")
    if int_vars:
        restr_parts.append(rf"{', '.join(int_vars)} \in \mathbb{{Z}}")
    restr_line = rf"&\quad {r', \quad '.join(restr_parts)}" if restr_parts else ""

    all_lines = [obj_line, r"\text{Subject to:}&", *constr_lines]
    if restr_line:
        all_lines.append(restr_line)

    return "\\begin{aligned}\n" + " \\\\\n".join(all_lines) + "\n\\end{aligned}"


def style_tableau_df(
    snapshot: TableauSnapshot,
    pivot_row: int | None = None,
    pivot_col: int | None = None,
    as_float: bool = False,
) -> pd.io.formats.style.Styler:
    """Return a Pandas Styler highlighting the pivot element, pivot row/col, and objective row."""
    df = snapshot.to_dataframe(as_float=as_float)
    obj_idx = snapshot.objective_row_index

    def highlight_cells(data: pd.DataFrame) -> pd.DataFrame:
        styles = pd.DataFrame("", index=data.index, columns=data.columns)
        # Highlight objective row subtly with explicit dark text for readability
        styles.iloc[obj_idx, :] = (
            "background-color: #f1f5f9; color: #0f172a; font-weight: 600; border-top: 2px solid #94a3b8;"
        )
        if pivot_row is not None and 0 <= pivot_row < len(data.index):
            styles.iloc[pivot_row, :] = "background-color: #eff6ff; color: #0f172a;"
        if pivot_col is not None and 0 <= pivot_col < len(data.columns):
            for r in range(len(data.index)):
                existing = styles.iloc[r, pivot_col]
                styles.iloc[r, pivot_col] = existing + " background-color: #eff6ff; color: #0f172a;"
        if (
            pivot_row is not None
            and pivot_col is not None
            and 0 <= pivot_row < len(data.index)
            and 0 <= pivot_col < len(data.columns)
        ):
            styles.iloc[pivot_row, pivot_col] = (
                "background-color: #2563eb; color: #ffffff; font-weight: 700; border-radius: 4px;"
            )
        return styles

    return df.style.apply(highlight_cells, axis=None)
