"""Gomory Fractional Cutting Plane Method implemented from scratch with exact Fractions."""

from __future__ import annotations

from fractions import Fraction
import time

from core.problem import LPProblem
from core.result import (
    IterationStep,
    SolverResult,
    SolverStatus,
)
from core.tableau import SimplexTableau
from core.validation import ALGORITHM_CUTTING_PLANE, validate_for_algorithm
from solvers.dual_simplex import run_dual_simplex_loop
from solvers.two_phase import solve_two_phase
from utils.fractions import (
    format_fraction,
    fractional_part,
    is_integer_fraction,
)


def _all_constraints_integer(problem: LPProblem) -> bool:
    for c in problem.constraints:
        if not is_integer_fraction(c.rhs):
            return False
        if any(not is_integer_fraction(coeff) for coeff in c.coefficients.values()):
            return False
    return True


def solve_cutting_plane(
    problem: LPProblem,
    max_cuts: int = 50,
    max_simplex_iterations: int = 200,
) -> SolverResult:
    """Solve a pure Integer Linear Programming problem via Gomory Cutting Planes."""
    t0 = time.perf_counter()
    validation = validate_for_algorithm(problem, ALGORITHM_CUTTING_PLANE)
    if not validation.valid:
        return SolverResult(
            algorithm=ALGORITHM_CUTTING_PLANE,
            status=SolverStatus.UNSUPPORTED,
            error_message=" ".join(validation.errors),
            execution_time_ms=(time.perf_counter() - t0) * 1000,
        )

    if problem.has_unrestricted_variables:
        return SolverResult(
            algorithm=ALGORITHM_CUTTING_PLANE,
            status=SolverStatus.UNSUPPORTED,
            error_message="Gomory Fractional Cutting Plane requires non-negative integer variables (>= 0).",
            execution_time_ms=(time.perf_counter() - t0) * 1000,
        )

    # Step 1: Solve LP Relaxation using Two-Phase Method
    lp_res = solve_two_phase(problem, max_iterations=max_simplex_iterations)
    history: list[IterationStep] = []
    explanations: list[str] = []

    for step in lp_res.history:
        history.append(
            IterationStep(
                iteration=step.iteration,
                phase=f"LP Relaxation ({step.phase})",
                title=step.title,
                tableau=step.tableau,
                entering_var=step.entering_var,
                leaving_var=step.leaving_var,
                pivot_row=step.pivot_row,
                pivot_col=step.pivot_col,
                pivot_element=step.pivot_element,
                ratios=step.ratios,
                objective_value=step.objective_value,
                explanation=step.explanation,
            )
        )
    explanations.extend(lp_res.explanations)

    if not lp_res.is_optimal or lp_res.final_tableau is None:
        return SolverResult(
            algorithm=ALGORITHM_CUTTING_PLANE,
            status=lp_res.status,
            iterations=lp_res.iterations,
            initial_tableau=lp_res.initial_tableau,
            history=history,
            final_tableau=lp_res.final_tableau,
            explanations=explanations,
            standard_form_text=lp_res.standard_form_text,
            error_message=lp_res.error_message,
            execution_time_ms=(time.perf_counter() - t0) * 1000,
        )

    # Reconstruct mutable SimplexTableau from LP relaxation final tableau
    snap = lp_res.final_tableau
    obj_sign = -1 if snap.row_labels[-1] == "Z'" else 1
    tableau = SimplexTableau(
        var_names=list(snap.col_labels[:-1]),
        basic_vars=list(snap.basic_vars),
        matrix=snap.matrix,
        obj_label=snap.row_labels[-1],
        objective_sign=obj_sign,
    )

    all_int_data = _all_constraints_integer(problem)
    int_var_set = set(problem.variable_names)
    total_iters = lp_res.iterations
    cut_count = 0

    for cut_idx in range(1, max_cuts + 1):
        # Check integrality of required decision variables
        fractional_rows: list[tuple[int, str, Fraction, Fraction]] = []
        for r_idx, bvar in enumerate(tableau.basic_vars):
            if bvar in int_var_set:
                val = tableau.matrix[r_idx][tableau.rhs_col]
                if not is_integer_fraction(val):
                    f0 = fractional_part(val)
                    fractional_rows.append((r_idx, bvar, val, f0))

        if not fractional_rows:
            sol = {v: tableau.current_solution().get(v, Fraction(0)) for v in problem.variable_names}
            opt_msg = (
                f"Integer optimality reached! All decision variables are exact integers: "
                + ", ".join(f"{v} = {format_fraction(val)}" for v, val in sol.items())
                + f". Optimal integer objective Z* = {format_fraction(tableau.objective_value)}."
            )
            explanations.append(opt_msg)
            history.append(
                IterationStep(
                    iteration=total_iters,
                    phase="Cutting Plane",
                    title="Optimal Integer Solution Found",
                    tableau=tableau.snapshot(),
                    objective_value=tableau.objective_value,
                    explanation=opt_msg,
                )
            )
            return SolverResult(
                algorithm=ALGORITHM_CUTTING_PLANE,
                status=SolverStatus.OPTIMAL,
                optimal_value=tableau.objective_value,
                variable_values=sol,
                iterations=total_iters,
                initial_tableau=lp_res.initial_tableau,
                history=history,
                final_tableau=tableau.snapshot(),
                explanations=explanations,
                standard_form_text=lp_res.standard_form_text,
                execution_time_ms=(time.perf_counter() - t0) * 1000,
            )

        # Select row with largest fractional part (tie-break by smallest row index)
        src_row, src_var, src_val, f0 = max(
            fractional_rows, key=lambda item: (item[3], -item[0])
        )

        # Build Gomory cut: -sum(g_j * x_j) + s_cut = -f0
        cut_coeffs: list[Fraction] = []
        frac_details: list[str] = []
        basic_set = set(tableau.basic_vars)

        for c_idx, vname in enumerate(tableau.var_names):
            if vname in basic_set:
                cut_coeffs.append(Fraction(0))
                continue
            a_rj = tableau.matrix[src_row][c_idx]
            if all_int_data or vname in int_var_set:
                f_rj = fractional_part(a_rj)
                if not all_int_data and f_rj > f0:
                    # GMI strengthening when some slacks are continuous
                    coeff = (f0 * (Fraction(1) - f_rj)) / (Fraction(1) - f0)
                else:
                    coeff = f_rj
            else:
                # Continuous slack/surplus variable in non-integer data case (GMI)
                if a_rj >= 0:
                    coeff = a_rj
                else:
                    coeff = (f0 * (-a_rj)) / (Fraction(1) - f0)

            cut_coeffs.append(-coeff)
            if coeff != 0:
                frac_details.append(f"{format_fraction(coeff)}{vname}")

        cut_slack = f"g{cut_idx}"
        while cut_slack in tableau.var_names:
            cut_slack += "_"

        tableau.add_gomory_cut_row(cut_coeffs, -f0, cut_slack)
        cut_count += 1

        cut_ineq = f"{' + '.join(frac_details) if frac_details else '0'} >= {format_fraction(f0)}"
        cut_msg = (
            f"Gomory Cut #{cut_count}: Basic variable {src_var} = {format_fraction(src_val)} "
            f"is fractional (fractional part f_0 = {format_fraction(f0)}). "
            f"Generated Gomory cut from row {src_row + 1}: {cut_ineq} "
            f"(added as -({' + '.join(frac_details) if frac_details else '0'}) + {cut_slack} = -{format_fraction(f0)})."
        )
        explanations.append(cut_msg)
        history.append(
            IterationStep(
                iteration=total_iters,
                phase=f"Gomory Cut #{cut_count}",
                title=f"Added Gomory Cut #{cut_count} (from {src_var})",
                tableau=tableau.snapshot(),
                objective_value=tableau.objective_value,
                explanation=cut_msg,
            )
        )

        # Re-optimize using Dual Simplex
        dual_status, dual_iters, _ = run_dual_simplex_loop(
            tableau=tableau,
            phase_name=f"Dual Simplex (Cut #{cut_count})",
            history=history,
            explanations=explanations,
            start_iteration=total_iters + 1,
            max_iterations=max_simplex_iterations,
        )
        total_iters += dual_iters

        if dual_status == SolverStatus.INFEASIBLE:
            infeas_msg = (
                f"After adding Gomory Cut #{cut_count}, Dual Simplex detected infeasibility. "
                "No integer feasible solution exists."
            )
            explanations.append(infeas_msg)
            return SolverResult(
                algorithm=ALGORITHM_CUTTING_PLANE,
                status=SolverStatus.INFEASIBLE,
                iterations=total_iters,
                initial_tableau=lp_res.initial_tableau,
                history=history,
                final_tableau=tableau.snapshot(),
                explanations=explanations,
                standard_form_text=lp_res.standard_form_text,
                execution_time_ms=(time.perf_counter() - t0) * 1000,
            )
        if dual_status not in (SolverStatus.OPTIMAL, SolverStatus.MULTIPLE_OPTIMAL):
            return SolverResult(
                algorithm=ALGORITHM_CUTTING_PLANE,
                status=dual_status,
                iterations=total_iters,
                initial_tableau=lp_res.initial_tableau,
                history=history,
                final_tableau=tableau.snapshot(),
                explanations=explanations,
                standard_form_text=lp_res.standard_form_text,
                execution_time_ms=(time.perf_counter() - t0) * 1000,
            )

    limit_msg = f"Cutting plane limit ({max_cuts} cuts) reached before finding an integer optimal solution."
    explanations.append(limit_msg)
    return SolverResult(
        algorithm=ALGORITHM_CUTTING_PLANE,
        status=SolverStatus.ITERATION_LIMIT,
        iterations=total_iters,
        initial_tableau=lp_res.initial_tableau,
        history=history,
        final_tableau=tableau.snapshot(),
        explanations=explanations,
        standard_form_text=lp_res.standard_form_text,
        error_message=limit_msg,
        execution_time_ms=(time.perf_counter() - t0) * 1000,
    )
