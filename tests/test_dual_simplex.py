"""Unit and integration tests for Phase 4: Dual Simplex Method."""

from fractions import Fraction

from core.parser import parse_problem
from core.result import SolverStatus
from solvers.dual_simplex import solve_dual_simplex


def test_dual_simplex_minimization_with_ge_constraints():
    # Min Z = 2x1 + 3x2 s.t. x1 + x2 >= 4, 2x1 + x2 >= 6, x1, x2 >= 0
    # Optimal: x1 = 4, x2 = 0 -> Z = 8
    prob = parse_problem("""
        Minimize Z = 2x1 + 3x2
        Subject to:
        x1 + x2 >= 4
        2x1 + x2 >= 6
        x1, x2 >= 0
    """)
    res = solve_dual_simplex(prob)
    assert res.status == SolverStatus.OPTIMAL
    assert res.optimal_value == Fraction(8)
    assert res.variable_values["x1"] == Fraction(4)
    assert res.variable_values["x2"] == Fraction(0)


def test_dual_simplex_infeasible():
    prob = parse_problem("""
        Minimize Z = x1 + x2
        Subject to:
        x1 + x2 >= 10
        x1 + x2 <= 4
        x1, x2 >= 0
    """)
    res = solve_dual_simplex(prob)
    assert res.status == SolverStatus.INFEASIBLE


def test_dual_simplex_rejects_non_dual_feasible():
    prob = parse_problem("""
        Maximize Z = 3x1 + 5x2
        Subject to:
        x1 + x2 <= 4
        x1, x2 >= 0
    """)
    res = solve_dual_simplex(prob)
    assert res.status == SolverStatus.UNSUPPORTED
