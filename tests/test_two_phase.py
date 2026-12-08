"""Unit and integration tests for Phase 5: Two-Phase Simplex Method."""

from fractions import Fraction

from core.parser import parse_problem
from core.result import SolverStatus
from solvers.two_phase import solve_two_phase


def test_two_phase_mixed_constraints_minimization():
    # Min Z = 4x1 + x2 s.t. 3x1 + x2 = 3, 4x1 + 3x2 >= 6, x1 + 2x2 <= 4, x1,x2 >= 0
    # Optimal: x1 = 2/5, x2 = 9/5 -> Z = 8/5 + 9/5 = 17/5 = 3.4
    prob = parse_problem("""
        Minimize Z = 4x1 + x2
        Subject to:
        3x1 + x2 = 3
        4x1 + 3x2 >= 6
        x1 + 2x2 <= 4
        x1, x2 >= 0
    """)
    res = solve_two_phase(prob)
    assert res.status == SolverStatus.OPTIMAL
    assert res.optimal_value == Fraction(17, 5)
    assert res.variable_values["x1"] == Fraction(2, 5)
    assert res.variable_values["x2"] == Fraction(9, 5)
    assert any(step.phase == "Phase I" for step in res.history)
    assert any(step.phase == "Phase II" for step in res.history)


def test_two_phase_infeasible():
    prob = parse_problem("""
        Maximize Z = x1 + 2x2
        Subject to:
        x1 + x2 <= 2
        x1 + x2 >= 5
        x1, x2 >= 0
    """)
    res = solve_two_phase(prob)
    assert res.status == SolverStatus.INFEASIBLE


def test_two_phase_negative_rhs():
    # -x1 - x2 <= -4 <=> x1 + x2 >= 4
    prob = parse_problem("""
        Minimize Z = 2x1 + 3x2
        Subject to:
        -x1 - x2 <= -4
        x1 <= 3
        x1, x2 >= 0
    """)
    res = solve_two_phase(prob)
    assert res.status == SolverStatus.OPTIMAL
    assert res.optimal_value == Fraction(9)  # x1=3, x2=1 -> 6 + 3 = 9
    assert res.variable_values["x1"] == Fraction(3)
    assert res.variable_values["x2"] == Fraction(1)
