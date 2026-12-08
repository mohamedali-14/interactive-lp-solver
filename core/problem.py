"""Mathematical problem representation for LP, ILP, and FLP."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction


class ObjectiveSense(str, Enum):
    MAXIMIZE = "Maximize"
    MINIMIZE = "Minimize"


class ConstraintOperator(str, Enum):
    LE = "<="
    GE = ">="
    EQ = "="


@dataclass
class VariableSpec:
    """Specification of a decision variable."""

    name: str
    non_negative: bool = True
    is_integer: bool = False


@dataclass
class LinearExpression:
    """Represents a linear expression sum(c_i * x_i) + constant."""

    terms: dict[str, Fraction] = field(default_factory=dict)
    constant: Fraction = Fraction(0)

    def coeff(self, var_name: str) -> Fraction:
        return self.terms.get(var_name, Fraction(0))

    def evaluate(self, values: dict[str, Fraction]) -> Fraction:
        total = self.constant
        for var_name, c in self.terms.items():
            total += c * values.get(var_name, Fraction(0))
        return total


@dataclass
class FractionalObjective:
    """Represents a linear-fractional objective Z = (c^T x + alpha) / (d^T x + beta)."""

    numerator: LinearExpression
    denominator: LinearExpression

    def evaluate(self, values: dict[str, Fraction]) -> Fraction:
        den_val = self.denominator.evaluate(values)
        if den_val == 0:
            raise ZeroDivisionError("Denominator evaluates to zero at the given point.")
        return self.numerator.evaluate(values) / den_val


@dataclass
class Constraint:
    """Represents a single linear constraint a^T x (<= | >= | =) b."""

    name: str
    coefficients: dict[str, Fraction]
    operator: ConstraintOperator
    rhs: Fraction
    line_number: int | None = None

    def coeff(self, var_name: str) -> Fraction:
        return self.coefficients.get(var_name, Fraction(0))

    def evaluate_lhs(self, values: dict[str, Fraction]) -> Fraction:
        return sum(
            (c * values.get(v, Fraction(0)) for v, c in self.coefficients.items()),
            Fraction(0),
        )

    def is_satisfied(self, values: dict[str, Fraction]) -> bool:
        lhs = self.evaluate_lhs(values)
        if self.operator == ConstraintOperator.LE:
            return lhs <= self.rhs
        if self.operator == ConstraintOperator.GE:
            return lhs >= self.rhs
        return lhs == self.rhs


@dataclass
class LPProblem:
    """Structured internal representation of an LP / ILP / FLP problem."""

    sense: ObjectiveSense
    objective: LinearExpression | None = None
    fractional_objective: FractionalObjective | None = None
    variables: dict[str, VariableSpec] = field(default_factory=dict)
    constraints: list[Constraint] = field(default_factory=list)
    raw_text: str = ""
    name: str = "Untitled Problem"

    @property
    def is_fractional(self) -> bool:
        return self.fractional_objective is not None

    @property
    def variable_names(self) -> list[str]:
        return list(self.variables.keys())

    @property
    def has_integer_variables(self) -> bool:
        return any(spec.is_integer for spec in self.variables.values())

    @property
    def all_integer_variables(self) -> bool:
        return bool(self.variables) and all(spec.is_integer for spec in self.variables.values())

    @property
    def has_unrestricted_variables(self) -> bool:
        return any(not spec.non_negative for spec in self.variables.values())
