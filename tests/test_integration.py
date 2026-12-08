"""Integration tests across all 5 solvers, sample problems, formatting, and visualization."""

from core.parser import parse_problem
from core.result import SolverStatus
from core.validation import ALL_ALGORITHMS, validate_for_algorithm
from examples.sample_problems import SAMPLE_PROBLEMS
from solvers.dispatcher import run_solver
from utils.formatting import format_problem_latex, style_tableau_df
from utils.visualization import plot_2d_feasible_region


def test_all_sample_problems_run_successfully():
    for sample in SAMPLE_PROBLEMS:
        prob = parse_problem(sample.text, name=sample.title)
        val = validate_for_algorithm(prob, sample.recommended_algorithm)
        assert val.valid, f"Sample '{sample.title}' failed validation: {val.errors}"
        res = run_solver(prob, sample.recommended_algorithm)
        assert res.status in (
            SolverStatus.OPTIMAL,
            SolverStatus.MULTIPLE_OPTIMAL,
            SolverStatus.INFEASIBLE,
            SolverStatus.UNBOUNDED,
        )
        assert len(res.history) >= 1
        assert len(res.explanations) >= 1
        latex = format_problem_latex(prob)
        assert "\\begin{aligned}" in latex
        if len(prob.variable_names) == 2:
            fig = plot_2d_feasible_region(prob, res)
            assert fig is not None
        if res.final_tableau is not None:
            styled = style_tableau_df(res.final_tableau)
            assert styled is not None


def test_simplex_and_two_phase_agree_on_standard_lp():
    prob = parse_problem("""
        Maximize Z = 3x1 + 5x2
        Subject to:
        x1 + x2 <= 4
        2x1 + x2 <= 6
        3x1 + 2x2 <= 18
        x1, x2 >= 0
    """)
    r1 = run_solver(prob, "Simplex Method")
    r2 = run_solver(prob, "Two-Phase Method")
    assert r1.status == r2.status == SolverStatus.OPTIMAL
    assert r1.optimal_value == r2.optimal_value
    assert r1.variable_values == r2.variable_values


def test_dual_simplex_and_two_phase_agree_on_min_ge_lp():
    prob = parse_problem("""
        Minimize Z = 2x1 + 3x2
        Subject to:
        x1 + x2 >= 4
        2x1 + x2 >= 6
        x1, x2 >= 0
    """)
    r_dual = run_solver(prob, "Dual Simplex Method")
    r_tp = run_solver(prob, "Two-Phase Method")
    assert r_dual.status == r_tp.status == SolverStatus.OPTIMAL
    assert r_dual.optimal_value == r_tp.optimal_value
    assert r_dual.variable_values == r_tp.variable_values


def test_all_algorithms_registered():
    assert len(ALL_ALGORITHMS) == 5
