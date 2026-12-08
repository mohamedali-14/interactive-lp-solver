"""Unit tests for Phase 1: Fraction helpers, Problem/Tableau models, Pivot, Standard Form."""

from fractions import Fraction

from core.pivot import (
    dual_ratio_test,
    pivot_tableau,
    primal_ratio_test,
    select_entering_primal,
    select_leaving_dual,
)
from core.problem import (
    Constraint,
    ConstraintOperator,
    LinearExpression,
    LPProblem,
    ObjectiveSense,
    VariableSpec,
)
from core.standard_form import to_standard_form
from core.tableau import SimplexTableau
from utils.fractions import (
    floor_fraction,
    format_fraction,
    fractional_part,
    is_integer_fraction,
    to_fraction,
)


def test_fraction_helpers():
    assert to_fraction("3/4") == Fraction(3, 4)
    assert to_fraction(0.1) == Fraction(1, 10)
    assert to_fraction(5) == Fraction(5, 1)
    assert format_fraction(Fraction(6, 2)) == "3"
    assert format_fraction(Fraction(-3, 4)) == "-3/4"

    assert floor_fraction(Fraction(7, 3)) == 2
    assert floor_fraction(Fraction(-3, 4)) == -1
    assert fractional_part(Fraction(7, 3)) == Fraction(1, 3)
    assert fractional_part(Fraction(-3, 4)) == Fraction(1, 4)
    assert fractional_part(Fraction(4, 1)) == Fraction(0)
    assert is_integer_fraction(Fraction(4, 1))
    assert not is_integer_fraction(Fraction(5, 2))


def test_tableau_pivot_and_ratio_tests():
    # Max Z = 3x1 + 5x2
    # s1: x1 + x2 + s1 = 4
    # s2: 2x1 + x2 + s2 = 6
    tableau = SimplexTableau(
        var_names=["x1", "x2", "s1", "s2"],
        basic_vars=["s1", "s2"],
        matrix=[
            [Fraction(1), Fraction(1), Fraction(1), Fraction(0), Fraction(4)],
            [Fraction(2), Fraction(1), Fraction(0), Fraction(1), Fraction(6)],
            [Fraction(-3), Fraction(-5), Fraction(0), Fraction(0), Fraction(0)],
        ],
    )
    assert tableau.is_primal_feasible()
    assert not tableau.is_dual_feasible()

    entering = select_entering_primal(tableau)
    assert entering == 1  # x2 (-5)
    leaving, ratios = primal_ratio_test(tableau, entering)
    assert leaving == 0  # s1: 4/1 = 4 < 6/1 = 6
    assert ratios[0].ratio == Fraction(4)

    piv = pivot_tableau(tableau, leaving, entering)
    assert piv == Fraction(1)
    assert tableau.basic_vars == ["x2", "s2"]
    assert tableau.objective_value == Fraction(20)
    assert tableau.current_solution()["x2"] == Fraction(4)


def test_dual_ratio_test():
    # Dual feasible tableau: obj_row >= 0, RHS has negative entry
    tableau = SimplexTableau(
        var_names=["x1", "x2", "s1", "s2"],
        basic_vars=["s1", "s2"],
        matrix=[
            [Fraction(-1), Fraction(-2), Fraction(1), Fraction(0), Fraction(-4)],
            [Fraction(-1), Fraction(-1), Fraction(0), Fraction(1), Fraction(-3)],
            [Fraction(2), Fraction(3), Fraction(0), Fraction(0), Fraction(0)],
        ],
    )
    assert tableau.is_dual_feasible()
    assert not tableau.is_primal_feasible()
    leaving = select_leaving_dual(tableau)
    assert leaving == 0  # -4
    entering, _ = dual_ratio_test(tableau, leaving)
    # col 0: 2/1 = 2, col 1: 3/2 = 1.5 -> col 1 wins
    assert entering == 1


def test_standard_form_conversion():
    problem = LPProblem(
        sense=ObjectiveSense.MINIMIZE,
        objective=LinearExpression(terms={"x1": Fraction(2), "x2": Fraction(3)}),
        variables={
            "x1": VariableSpec("x1", non_negative=True),
            "x2": VariableSpec("x2", non_negative=False),
        },
        constraints=[
            Constraint("c1", {"x1": Fraction(1), "x2": Fraction(1)}, ConstraintOperator.GE, Fraction(5)),
            Constraint("c2", {"x1": Fraction(2), "x2": Fraction(-1)}, ConstraintOperator.LE, Fraction(8)),
        ],
    )
    sf = to_standard_form(problem)
    assert sf.objective_sign == -1
    assert "x2_plus" in sf.var_names
    assert "x2_minus" in sf.var_names
    assert len(sf.slack_vars) == 1
    assert len(sf.surplus_vars) == 1
    assert len(sf.artificial_vars) == 1
