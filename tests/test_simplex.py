"""Unit and integration tests for Phase 3: Primal Simplex Method."""

from fractions import Fraction

from core.parser import parse_problem
from core.result import SolverStatus
from solvers.simplex import solve_simplex


def test_simplex_standard_maximization():
    prob = parse_problem("""
        Maximize Z = 3x1 + 5x2
        Subject to:
        x1 + x2 <= 4
        2x1 + x2 <= 6
        3x1 + 2x2 <= 18
        x1, x2 >= 0
    """)
    res = solve_simplex(prob)
    assert res.status == SolverStatus.OPTIMAL
    assert res.optimal_value == Fraction(20)
    assert res.variable_values["x1"] == Fraction(0)
    assert res.variable_values["x2"] == Fraction(4)
    assert res.iterations >= 1
    assert len(res.history) >= 2


def test_simplex_minimization_with_le_constraints():
    # Min Z = -2x1 - 3x2 s.t. x1 + x2 <= 4, x1 <= 2 -> Max Z' = 2x1 + 3x2 -> Z' = 12, Z = -12
    prob = parse_problem("""
        Minimize Z = -2x1 - 3x2
        Subject to:
        x1 + x2 <= 4
        x1 <= 2
        x1, x2 >= 0
    """)
    res = solve_simplex(prob)
    assert res.status == SolverStatus.OPTIMAL
    assert res.optimal_value == Fraction(-12)
    assert res.variable_values["x1"] == Fraction(0)
    assert res.variable_values["x2"] == Fraction(4)


def test_simplex_unbounded():
    prob = parse_problem("""
        Maximize Z = 2x1 + x2
        Subject to:
        x1 - x2 <= 10
        2x1 - x2 <= 40
        x1, x2 >= 0
    """)
    res = solve_simplex(prob)
    assert res.status == SolverStatus.UNBOUNDED


def test_simplex_multiple_optimal():
    # Objective parallel to x1 + 2x2 <= 8
    prob = parse_problem("""
        Maximize Z = 2x1 + 4x2
        Subject to:
        x1 + 2x2 <= 8
        x1 <= 4
        x1, x2 >= 0
    """)
    res = solve_simplex(prob)
    assert res.status == SolverStatus.MULTIPLE_OPTIMAL
    assert res.optimal_value == Fraction(16)
    assert len(res.alternative_optima_vars) >= 1


def test_simplex_degenerate_cycling_prevention():
    # Classic Beale's cycling example (requires Bland's rule to terminate!)
    prob = parse_problem("""
        Maximize Z = 3/4 x1 - 20 x2 + 1/2 x3 - 6 x4
        Subject to:
        1/4 x1 - 8 x2 - x3 + 9 x4 <= 0
        1/2 x1 - 12 x2 - 1/2 x3 + 3 x4 <= 0
        x3 <= 1
        x1, x2, x3, x4 >= 0
    """)
    res = solve_simplex(prob)
    assert res.status == SolverStatus.OPTIMAL
    assert res.optimal_value == Fraction(5, 4)


def test_simplex_unrestricted_variable():
    prob = parse_problem("""
        Maximize Z = 2x1 - x2
        Subject to:
        x1 + x2 <= 5
        -x1 - x2 <= 5
        x1 <= 4
        x1 >= 0, x2 unrestricted
    """)
    res = solve_simplex(prob)
    assert res.is_optimal
    assert res.optimal_value == Fraction(17)
    assert res.variable_values["x1"] == Fraction(4)
    assert res.variable_values["x2"] == Fraction(-9)
