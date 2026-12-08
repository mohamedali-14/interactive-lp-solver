"""Unit and integration tests for Phase 6: Fractional Linear Programming."""

from fractions import Fraction

from core.parser import parse_problem
from core.result import SolverStatus
from solvers.fractional_lp import solve_fractional_lp


def test_flp_charnes_cooper_maximization():
    # Max Z = (2x1 + 3x2 + 1) / (x1 + 2x2 + 4)
    # s.t. x1 + x2 <= 10, x1, x2 >= 0
    # At (10, 0): (21)/(14) = 3/2 = 1.5
    # At (0, 10): (31)/(24) = 31/24 = 1.2916
    # At (0, 0): 1/4 = 0.25
    # Optimal is x1 = 10, x2 = 0, Z = 3/2
    prob = parse_problem("""
        Maximize Z = (2x1 + 3x2 + 1) / (x1 + 2x2 + 4)
        Subject to:
        x1 + x2 <= 10
        x1, x2 >= 0
    """)
    res = solve_fractional_lp(prob)
    assert res.status == SolverStatus.OPTIMAL
    assert res.optimal_value == Fraction(3, 2)
    assert res.variable_values["x1"] == Fraction(10)
    assert res.variable_values["x2"] == Fraction(0)


def test_flp_minimization():
    # Min Z = (x1 + 2x2 + 2) / (2x1 + x2 + 2)
    # s.t. x1 + x2 >= 2, x1 <= 4, x2 <= 4, x1, x2 >= 0
    # At (4, 0): 6 / 10 = 3/5 = 0.6
    # At (2, 0): 4 / 6 = 2/3
    # At (0, 2): 6 / 4 = 3/2
    prob = parse_problem("""
        Minimize Z = (x1 + 2x2 + 2) / (2x1 + x2 + 2)
        Subject to:
        x1 + x2 >= 2
        x1 <= 4
        x2 <= 4
        x1, x2 >= 0
    """)
    res = solve_fractional_lp(prob)
    assert res.status == SolverStatus.OPTIMAL
    assert res.optimal_value == Fraction(3, 5)
    assert res.variable_values["x1"] == Fraction(4)
    assert res.variable_values["x2"] == Fraction(0)


def test_flp_rejects_nonpositive_constant_denominator():
    prob = parse_problem("""
        Maximize Z = (x1 + x2) / (-2)
        Subject to:
        x1 + x2 <= 5
        x1, x2 >= 0
    """)
    res = solve_fractional_lp(prob)
    assert res.status == SolverStatus.UNSUPPORTED
