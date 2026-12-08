"""Algorithm-specific validation for LP, ILP, and FLP problems."""

from __future__ import annotations

from dataclasses import dataclass

from core.problem import ConstraintOperator, LPProblem
from core.standard_form import to_standard_form


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str]
    warnings: list[str]


ALGORITHM_SIMPLEX = "Simplex Method"
ALGORITHM_DUAL_SIMPLEX = "Dual Simplex Method"
ALGORITHM_TWO_PHASE = "Two-Phase Method"
ALGORITHM_FLP = "Fractional Linear Programming"
ALGORITHM_CUTTING_PLANE = "Cutting Plane Method"

ALL_ALGORITHMS = [
    ALGORITHM_SIMPLEX,
    ALGORITHM_DUAL_SIMPLEX,
    ALGORITHM_TWO_PHASE,
    ALGORITHM_FLP,
    ALGORITHM_CUTTING_PLANE,
]


def validate_for_algorithm(problem: LPProblem, algorithm: str) -> ValidationResult:
    """Validate whether a parsed LPProblem is supported by the selected algorithm."""
    errors: list[str] = []
    warnings: list[str] = []

    if algorithm not in ALL_ALGORITHMS:
        errors.append(f"Unknown algorithm: {algorithm}")
        return ValidationResult(False, errors, warnings)

    # Fractional LP check
    if problem.is_fractional and algorithm != ALGORITHM_FLP:
        errors.append(
            f"{algorithm} does not support fractional objectives. Use '{ALGORITHM_FLP}'."
        )
        return ValidationResult(False, errors, warnings)

    if algorithm == ALGORITHM_FLP:
        if not problem.is_fractional:
            errors.append(
                "Fractional Linear Programming requires a fractional objective of the form "
                "'Z = (numerator) / (denominator)'."
            )
        if problem.has_integer_variables:
            errors.append(
                "Fractional Linear Programming with Charnes-Cooper transformation does not support integer variable restrictions."
            )
        return ValidationResult(len(errors) == 0, errors, warnings)

    # Cutting Plane check
    if algorithm == ALGORITHM_CUTTING_PLANE:
        if not problem.has_integer_variables:
            errors.append(
                "Cutting Plane Method requires explicit integer variable declarations (e.g., 'x1, x2 integer')."
            )
        elif not problem.all_integer_variables:
            errors.append(
                "Gomory Fractional Cutting Plane currently supports pure integer programming "
                "(all decision variables must be declared integer)."
            )
        return ValidationResult(len(errors) == 0, errors, warnings)

    # Warn if integer variables are ignored by continuous LP solvers
    if problem.has_integer_variables:
        warnings.append(
            f"{algorithm} solves the continuous LP relaxation and ignores integer restrictions."
        )

    # Simplex Method check: requires initial primal-feasible basis (<= with RHS >= 0)
    if algorithm == ALGORITHM_SIMPLEX:
        for c in problem.constraints:
            if c.operator == ConstraintOperator.EQ:
                errors.append(
                    f"Simplex Method requires slack variables for an initial feasible basis; "
                    f"constraint {c.name} uses '='. Use Two-Phase Method instead."
                )
                break
            if c.operator == ConstraintOperator.GE and c.rhs > 0:
                errors.append(
                    f"Simplex Method cannot form an initial feasible basis when constraint {c.name} is '>=' with positive RHS. "
                    "Use Two-Phase Method or Dual Simplex Method instead."
                )
                break
            if c.operator == ConstraintOperator.LE and c.rhs < 0:
                errors.append(
                    f"Simplex Method requires non-negative RHS after normalization; "
                    f"constraint {c.name} is '<=' with negative RHS. Use Dual Simplex or Two-Phase Method instead."
                )
                break

    # Dual Simplex check: must be initially dual-feasible after converting >= to <=
    if algorithm == ALGORITHM_DUAL_SIMPLEX:
        for c in problem.constraints:
            if c.operator == ConstraintOperator.EQ:
                errors.append(
                    f"Dual Simplex Method requires inequality constraints (<= or >=) to form a slack basis; "
                    f"constraint {c.name} uses '='. Use Two-Phase Method instead."
                )
                break
        if not errors:
            sf = to_standard_form(problem, allow_negative_rhs_le=True, add_artificials=False)
            # In maximization tableau, obj_row[j] = -c_j >= 0 is required for dual feasibility
            if any(-c < 0 for c in sf.objective_coeffs):
                errors.append(
                    "Dual Simplex Method requires initial dual feasibility (all reduced costs -c_j >= 0 in maximization form). "
                    "For example, Maximize with positive objective coefficients is not initially dual feasible; "
                    "use Simplex or Two-Phase Method."
                )

    return ValidationResult(len(errors) == 0, errors, warnings)
