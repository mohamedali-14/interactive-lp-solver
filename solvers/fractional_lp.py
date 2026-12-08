"""Fractional Linear Programming (Charnes-Cooper Transformation) implemented from scratch."""

from __future__ import annotations

from fractions import Fraction
import time

from core.problem import (
    Constraint,
    LinearExpression,
    LPProblem,
    VariableSpec,
)
from core.result import (
    IterationStep,
    SolverResult,
    SolverStatus,
)
from core.validation import ALGORITHM_FLP, validate_for_algorithm
from solvers.two_phase import solve_two_phase
from utils.fractions import format_fraction


def _format_linear(terms: dict[str, Fraction], const: Fraction, var_order: list[str]) -> str:
    parts: list[str] = []
    for v in var_order:
        c = terms.get(v, Fraction(0))
        if c == 0:
            continue
        abs_c = abs(c)
        c_str = "" if abs_c == 1 else format_fraction(abs_c)
        if not parts:
            parts.append(f"{'-' if c < 0 else ''}{c_str}{v}")
        else:
            parts.append(f"{' - ' if c < 0 else ' + '}{c_str}{v}")
    if const != 0:
        if not parts:
            parts.append(format_fraction(const))
        else:
            parts.append(f"{' - ' if const < 0 else ' + '}{format_fraction(abs(const))}")
    return "".join(parts) if parts else "0"


def solve_fractional_lp(problem: LPProblem, max_iterations: int = 200) -> SolverResult:
    """Solve a Linear-Fractional Programming problem using the Charnes-Cooper transformation."""
    t0 = time.perf_counter()
    validation = validate_for_algorithm(problem, ALGORITHM_FLP)
    if not validation.valid or problem.fractional_objective is None:
        return SolverResult(
            algorithm=ALGORITHM_FLP,
            status=SolverStatus.UNSUPPORTED,
            error_message=" ".join(validation.errors) or "Missing fractional objective.",
            execution_time_ms=(time.perf_counter() - t0) * 1000,
        )

    fobj = problem.fractional_objective
    num = fobj.numerator
    den = fobj.denominator

    # Check trivial constant denominator <= 0
    if not den.terms and den.constant <= 0:
        return SolverResult(
            algorithm=ALGORITHM_FLP,
            status=SolverStatus.UNSUPPORTED,
            error_message=(
                f"Denominator is a non-positive constant ({format_fraction(den.constant)}). "
                "Charnes-Cooper requires d^T x + beta > 0 over the feasible region."
            ),
            execution_time_ms=(time.perf_counter() - t0) * 1000,
        )

    # Create fresh y_i variables and scalar t
    used = set(problem.variable_names)
    y_map: dict[str, str] = {}
    transformed_vars: dict[str, VariableSpec] = {}
    for vname, spec in problem.variables.items():
        y_name = f"y_{vname}"
        while y_name in used:
            y_name += "_"
        used.add(y_name)
        y_map[vname] = y_name
        transformed_vars[y_name] = VariableSpec(
            name=y_name,
            non_negative=spec.non_negative,
            is_integer=False,
        )

    t_var = "t"
    while t_var in used:
        t_var += "_"
    used.add(t_var)
    transformed_vars[t_var] = VariableSpec(name=t_var, non_negative=True, is_integer=False)

    # Transformed objective: c^T y + alpha * t
    trans_obj_terms: dict[str, Fraction] = {}
    for vname, c in num.terms.items():
        if c != 0:
            trans_obj_terms[y_map[vname]] = c
    if num.constant != 0:
        trans_obj_terms[t_var] = num.constant
    trans_obj = LinearExpression(terms=trans_obj_terms, constant=Fraction(0))

    # Transformed constraints: a_i^T y - b_i * t (op) 0
    trans_constraints: list[Constraint] = []
    for idx, constr in enumerate(problem.constraints, start=1):
        c_terms: dict[str, Fraction] = {}
        for vname, a_ij in constr.coefficients.items():
            if a_ij != 0:
                c_terms[y_map[vname]] = a_ij
        if constr.rhs != 0:
            c_terms[t_var] = -constr.rhs
        trans_constraints.append(
            Constraint(
                name=f"CC_{idx}",
                coefficients=c_terms,
                operator=constr.operator,
                rhs=Fraction(0),
            )
        )

    # Normalization constraint: d^T y + beta * t = 1
    from core.problem import ConstraintOperator

    norm_terms: dict[str, Fraction] = {}
    for vname, d_j in den.terms.items():
        if d_j != 0:
            norm_terms[y_map[vname]] = d_j
    if den.constant != 0:
        norm_terms[t_var] = den.constant
    trans_constraints.append(
        Constraint(
            name="CC_norm",
            coefficients=norm_terms,
            operator=ConstraintOperator.EQ,
            rhs=Fraction(1),
        )
    )

    transformed_problem = LPProblem(
        sense=problem.sense,
        objective=trans_obj,
        variables=transformed_vars,
        constraints=trans_constraints,
        name=f"{problem.name} (Charnes-Cooper LP)",
    )

    y_list = [y_map[v] for v in problem.variable_names] + [t_var]
    cc_intro = (
        "Charnes-Cooper Transformation (assuming d^T x + beta > 0):\n"
        f"Let {t_var} = 1 / ({_format_linear(den.terms, den.constant, problem.variable_names)}) > 0, "
        f"and {', '.join(f'{y_map[v]} = {t_var}*{v}' for v in problem.variable_names)}.\n"
        f"Transformed LP: {problem.sense.value} W = {_format_linear(trans_obj_terms, Fraction(0), y_list)}, "
        f"subject to normalized constraint {_format_linear(norm_terms, Fraction(0), y_list)} = 1 "
        "and homogenized original constraints."
    )

    lp_result = solve_two_phase(transformed_problem, max_iterations=max_iterations)

    history: list[IterationStep] = [
        IterationStep(
            iteration=0,
            phase="Charnes-Cooper",
            title="Charnes-Cooper Transformation",
            tableau=lp_result.initial_tableau,
            explanation=cc_intro,
        )
    ]
    explanations: list[str] = [cc_intro]

    for step in lp_result.history:
        history.append(step)
    explanations.extend(lp_result.explanations)

    if not lp_result.is_optimal:
        return SolverResult(
            algorithm=ALGORITHM_FLP,
            status=lp_result.status,
            iterations=lp_result.iterations,
            initial_tableau=lp_result.initial_tableau,
            history=history,
            final_tableau=lp_result.final_tableau,
            explanations=explanations,
            standard_form_text=lp_result.standard_form_text,
            error_message=lp_result.error_message,
            execution_time_ms=(time.perf_counter() - t0) * 1000,
        )

    t_val = lp_result.variable_values.get(t_var, Fraction(0))
    if t_val <= 0:
        err = (
            f"Transformed LP returned t = {format_fraction(t_val)} <= 0. "
            "Original variables x = y / t cannot be recovered (denominator approaches zero or optimum is at infinity)."
        )
        explanations.append(err)
        return SolverResult(
            algorithm=ALGORITHM_FLP,
            status=SolverStatus.UNBOUNDED if t_val == 0 else SolverStatus.NUMERICAL_ERROR,
            iterations=lp_result.iterations,
            initial_tableau=lp_result.initial_tableau,
            history=history,
            final_tableau=lp_result.final_tableau,
            explanations=explanations,
            standard_form_text=lp_result.standard_form_text,
            error_message=err,
            execution_time_ms=(time.perf_counter() - t0) * 1000,
        )

    # Recover x = y / t
    recovered_x: dict[str, Fraction] = {
        vname: lp_result.variable_values.get(y_map[vname], Fraction(0)) / t_val
        for vname in problem.variable_names
    }
    den_at_x = den.evaluate(recovered_x)
    if den_at_x <= 0:
        err = (
            f"Denominator d^T x + beta evaluated to {format_fraction(den_at_x)} <= 0 at recovered solution, "
            "violating positivity assumption."
        )
        explanations.append(err)
        return SolverResult(
            algorithm=ALGORITHM_FLP,
            status=SolverStatus.NUMERICAL_ERROR,
            iterations=lp_result.iterations,
            initial_tableau=lp_result.initial_tableau,
            history=history,
            final_tableau=lp_result.final_tableau,
            explanations=explanations,
            standard_form_text=lp_result.standard_form_text,
            error_message=err,
            execution_time_ms=(time.perf_counter() - t0) * 1000,
        )

    orig_z = fobj.evaluate(recovered_x)
    recovery_msg = (
        f"Variable Recovery: t* = {format_fraction(t_val)}. "
        f"Original variables x_j = y_j / t*: "
        + ", ".join(f"{v} = {format_fraction(val)}" for v, val in recovered_x.items())
        + f". Denominator at x* = {format_fraction(den_at_x)} > 0. "
        f"Optimal fractional objective Z* = {format_fraction(orig_z)}."
    )
    explanations.append(recovery_msg)
    history.append(
        IterationStep(
            iteration=lp_result.iterations,
            phase="Charnes-Cooper",
            title="Charnes-Cooper: Variable Recovery & Final Z*",
            tableau=lp_result.final_tableau,
            objective_value=orig_z,
            explanation=recovery_msg,
        )
    )

    return SolverResult(
        algorithm=ALGORITHM_FLP,
        status=lp_result.status,
        optimal_value=orig_z,
        variable_values=recovered_x,
        iterations=lp_result.iterations,
        initial_tableau=lp_result.initial_tableau,
        history=history,
        final_tableau=lp_result.final_tableau,
        explanations=explanations,
        standard_form_text=lp_result.standard_form_text,
        alternative_optima_vars=lp_result.alternative_optima_vars,
        execution_time_ms=(time.perf_counter() - t0) * 1000,
    )
