"""Unit and integration tests for Phase 7: Gomory Cutting Plane Method."""

from fractions import Fraction

from core.parser import parse_problem
from core.result import SolverStatus
from solvers.cutting_plane import solve_cutting_plane


def test_cutting_plane_classic_integer_lp():
    # Classic Gomory cut example:
    # Max Z = 5x1 + 4x2
    # s.t. x1 + x2 <= 5, 10x1 + 6x2 <= 45, x1, x2 >= 0 integer
    # LP relaxation: x1 = 15/4 = 3.75, x2 = 5/4 = 1.25 -> Z = 23.75
    # Integer optimal: x1 = 3, x2 = 2 -> Z = 23 (also check x1=4,x2=0 -> 20; x1=0,x2=5 -> 20)
    prob = parse_problem("""
        Maximize Z = 5x1 + 4x2
        Subject to:
        x1 + x2 <= 5
        10x1 + 6x2 <= 45
        x1, x2 >= 0, integer
    """)
    res = solve_cutting_plane(prob)
    assert res.status == SolverStatus.OPTIMAL
    assert res.optimal_value == Fraction(23)
    assert res.variable_values["x1"] == Fraction(3)
    assert res.variable_values["x2"] == Fraction(2)
    assert any("Gomory Cut" in step.phase for step in res.history)


def test_cutting_plane_already_integer_at_relaxation():
    prob = parse_problem("""
        Maximize Z = 3x1 + 5x2
        Subject to:
        x1 + x2 <= 4
        2x1 + x2 <= 6
        x1, x2 >= 0, integer
    """)
    res = solve_cutting_plane(prob)
    assert res.status == SolverStatus.OPTIMAL
    assert res.optimal_value == Fraction(20)
    assert res.variable_values["x1"] == Fraction(0)
    assert res.variable_values["x2"] == Fraction(4)


def test_cutting_plane_infeasible_integer_region():
    # Feasible LP region: x1 + x2 <= 1, x1 >= 0.4, x2 >= 0.7? Wait: 0.4 + 0.7 = 1.1 > 1
    # Instead: 2x1 + 2x2 >= 1, 2x1 + 2x2 <= 1.5 -> LP feasible (x1=0.25, x2=0.25), no integer solution!
    prob = parse_problem("""
        Maximize Z = x1 + x2
        Subject to:
        2x1 + 2x2 >= 1
        2x1 + 2x2 <= 3/2
        x1, x2 >= 0, integer
    """)
    res = solve_cutting_plane(prob)
    assert res.status == SolverStatus.INFEASIBLE
