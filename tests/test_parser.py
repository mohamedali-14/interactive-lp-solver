"""Unit tests for Phase 2: Safe LP/FLP parser and algorithm validation."""

from fractions import Fraction
import pytest

from core.parser import ParseError, parse_problem
from core.problem import ConstraintOperator, ObjectiveSense
from core.validation import (
    ALGORITHM_CUTTING_PLANE,
    ALGORITHM_DUAL_SIMPLEX,
    ALGORITHM_FLP,
    ALGORITHM_SIMPLEX,
    ALGORITHM_TWO_PHASE,
    validate_for_algorithm,
)


def test_parse_standard_max_problem():
    text = """
    # Classic LP
    Maximize Z = 3x1 + 5x2
    Subject to:
    x1 + x2 <= 4
    2x1 + x2 <= 6
    3x1 + 2x2 <= 18
    x1, x2 >= 0
    """
    prob = parse_problem(text)
    assert prob.sense == ObjectiveSense.MAXIMIZE
    assert prob.objective is not None
    assert prob.objective.coeff("x1") == Fraction(3)
    assert prob.objective.coeff("x2") == Fraction(5)
    assert len(prob.constraints) == 3
    assert prob.constraints[0].operator == ConstraintOperator.LE
    assert prob.constraints[0].rhs == Fraction(4)
    assert prob.variables["x1"].non_negative is True


def test_parse_fractions_decimals_and_restrictions():
    text = """
    Minimize W = 1/2 x1 - 0.25 x2 + 3
    s.t.
    C1: 2*x1 + x2 >= 5 // comment
    C2: x1 - x2 = -2
    x1 >= 0, x2 unrestricted
    """
    prob = parse_problem(text)
    assert prob.sense == ObjectiveSense.MINIMIZE
    assert prob.objective is not None
    assert prob.objective.coeff("x1") == Fraction(1, 2)
    assert prob.objective.coeff("x2") == Fraction(-1, 4)
    assert prob.objective.constant == Fraction(3)
    assert prob.variables["x1"].non_negative is True
    assert prob.variables["x2"].non_negative is False


def test_parse_fractional_objective():
    text = """
    Maximize Z = (2x1 + 3x2 + 1) / (x1 + 2x2 + 4)
    Subject to:
    x1 + x2 <= 10
    x1, x2 >= 0
    """
    prob = parse_problem(text)
    assert prob.is_fractional
    assert prob.fractional_objective is not None
    assert prob.fractional_objective.numerator.coeff("x1") == Fraction(2)
    assert prob.fractional_objective.numerator.constant == Fraction(1)
    assert prob.fractional_objective.denominator.coeff("x2") == Fraction(2)
    assert prob.fractional_objective.denominator.constant == Fraction(4)

    assert validate_for_algorithm(prob, ALGORITHM_FLP).valid
    assert not validate_for_algorithm(prob, ALGORITHM_SIMPLEX).valid


def test_parse_integer_variables_and_validation():
    text = """
    Maximize Z = 5x1 + 4x2
    Subject to:
    x1 + x2 <= 5
    10x1 + 6x2 <= 45
    x1, x2 >= 0
    x1, x2 integer
    """
    prob = parse_problem(text)
    assert prob.all_integer_variables
    assert validate_for_algorithm(prob, ALGORITHM_CUTTING_PLANE).valid
    assert not validate_for_algorithm(prob, ALGORITHM_FLP).valid


def test_parse_errors_include_line_number():
    bad_text = """
    Maximize Z = 3x1 + 5x2
    Subject to:
    x1 + x2 ? 4
    """
    with pytest.raises(ParseError) as exc:
        parse_problem(bad_text)
    assert exc.value.line_number == 4


def test_validation_simplex_vs_two_phase_vs_dual():
    min_ge_text = """
    Minimize Z = 2x1 + 3x2
    Subject to:
    x1 + x2 >= 4
    x1, x2 >= 0
    """
    prob = parse_problem(min_ge_text)
    assert not validate_for_algorithm(prob, ALGORITHM_SIMPLEX).valid
    assert validate_for_algorithm(prob, ALGORITHM_DUAL_SIMPLEX).valid
    assert validate_for_algorithm(prob, ALGORITHM_TWO_PHASE).valid
