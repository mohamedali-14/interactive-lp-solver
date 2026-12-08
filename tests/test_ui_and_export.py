"""Tests for tableau rendering, iteration navigation metadata, export/copy formatting, and error handling."""

import json
from fractions import Fraction

from core.parser import ParseError, parse_problem
from core.result import SolverStatus
from solvers.dispatcher import run_solver
from utils.export import (
    result_to_json,
    result_to_markdown_report,
    result_to_text_summary,
)
from utils.formatting import style_tableau_df


def test_export_and_copy_formats():
    prob = parse_problem("""
        Maximize Z = 3x1 + 5x2
        Subject to:
        x1 + x2 <= 4
        2x1 + x2 <= 6
        x1, x2 >= 0
    """)
    res = run_solver(prob, "Simplex Method")
    assert res.status == SolverStatus.OPTIMAL

    summary = result_to_text_summary(prob, res)
    assert "Simplex Method" in summary
    assert "Optimal Objective Value (Z*): 20" in summary
    assert "x2 = 4" in summary

    md = result_to_markdown_report(prob, res)
    assert "# LP Solver Report" in md
    assert "## Step-by-Step Solution" in md
    assert "`20`" in md

    parsed_json = json.loads(result_to_json(prob, res))
    assert parsed_json["status"] == "Optimal"
    assert parsed_json["optimal_value_exact"] == "20"
    assert parsed_json["variables"]["x2"]["exact"] == "4"


def test_tableau_rendering_and_iteration_history():
    prob = parse_problem("""
        Maximize Z = 3x1 + 5x2
        Subject to:
        x1 + x2 <= 4
        2x1 + x2 <= 6
        x1, x2 >= 0
    """)
    res = run_solver(prob, "Simplex Method")
    assert len(res.history) >= 2
    assert res.history[0].iteration == 0
    assert res.history[-1].objective_value == Fraction(20)

    for step in res.history:
        if step.tableau is not None:
            df_exact = step.tableau.to_dataframe(as_float=False)
            df_float = step.tableau.to_dataframe(as_float=True)
            assert df_exact.shape == df_float.shape
            styled = style_tableau_df(
                step.tableau, pivot_row=step.pivot_row, pivot_col=step.pivot_col
            )
            html = styled.to_html()
            assert "<table" in html


def test_error_handling_unsupported_and_invalid():
    try:
        parse_problem("Maximize Z = ")
        assert False, "Expected ParseError"
    except ParseError as exc:
        assert exc.line_number == 1

    prob = parse_problem("""
        Maximize Z = 3x1 + 5x2
        Subject to:
        x1 + x2 = 4
        x1, x2 >= 0
    """)
    res = run_solver(prob, "Simplex Method")
    assert res.status == SolverStatus.UNSUPPORTED
    assert res.error_message is not None
