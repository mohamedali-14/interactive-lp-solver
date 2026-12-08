"""Two-Phase Simplex Method implemented from scratch with exact rational arithmetic."""

from __future__ import annotations

from fractions import Fraction
import time

from core.pivot import pivot_tableau
from core.problem import LPProblem
from core.result import (
    IterationStep,
    SolverResult,
    SolverStatus,
)
from core.standard_form import to_standard_form
from core.tableau import SimplexTableau
from core.validation import ALGORITHM_TWO_PHASE, validate_for_algorithm
from solvers.simplex import (
    build_initial_simplex_tableau,
    recover_original_variables,
    run_primal_simplex_loop,
)
from utils.fractions import format_fraction


def solve_two_phase(problem: LPProblem, max_iterations: int = 200) -> SolverResult:
    """Solve an LPProblem using the Two-Phase Simplex Method."""
    t0 = time.perf_counter()
    validation = validate_for_algorithm(problem, ALGORITHM_TWO_PHASE)
    if not validation.valid:
        return SolverResult(
            algorithm=ALGORITHM_TWO_PHASE,
            status=SolverStatus.UNSUPPORTED,
            error_message=" ".join(validation.errors),
            execution_time_ms=(time.perf_counter() - t0) * 1000,
        )

    sf = to_standard_form(problem, allow_negative_rhs_le=False, add_artificials=True)
    history: list[IterationStep] = []
    explanations: list[str] = []
    total_iters = 0

    if not sf.artificial_vars:
        # No artificial variables needed -> direct Phase II
        tableau = build_initial_simplex_tableau(sf)
        initial_snap = tableau.snapshot()
        msg = (
            "All constraints are '<=' with non-negative RHS, so no artificial variables are required. "
            "Proceeding directly to Phase II."
        )
        explanations.append(msg)
        history.append(
            IterationStep(
                iteration=0,
                phase="Phase II",
                title="Phase II: Initial Tableau (No Artificials Needed)",
                tableau=initial_snap,
                objective_value=tableau.objective_value,
                explanation=msg,
            )
        )
        status, iters, alt_vars = run_primal_simplex_loop(
            tableau=tableau,
            phase_name="Phase II",
            history=history,
            explanations=explanations,
            start_iteration=1,
            max_iterations=max_iterations,
        )
        total_iters += iters
        elapsed_ms = (time.perf_counter() - t0) * 1000
        var_values = (
            recover_original_variables(problem, tableau.current_solution(), sf.unrestricted_map)
            if status in (SolverStatus.OPTIMAL, SolverStatus.MULTIPLE_OPTIMAL)
            else {}
        )
        opt_val = (
            tableau.objective_value
            if status in (SolverStatus.OPTIMAL, SolverStatus.MULTIPLE_OPTIMAL)
            else None
        )
        return SolverResult(
            algorithm=ALGORITHM_TWO_PHASE,
            status=status,
            optimal_value=opt_val,
            variable_values=var_values,
            iterations=total_iters,
            initial_tableau=initial_snap,
            history=history,
            final_tableau=tableau.snapshot(),
            explanations=explanations,
            standard_form_text=sf.to_text(),
            alternative_optima_vars=alt_vars,
            execution_time_ms=elapsed_ms,
        )

    # --- PHASE I ---
    # Minimize W = sum(artificials) <=> Maximize W' = -sum(artificials)
    art_set = set(sf.artificial_vars)
    basic_vars = [b for b in sf.basic_vars if b is not None]
    num_cols = len(sf.var_names) + 1

    phase1_matrix: list[list[Fraction]] = []
    for r_idx in range(len(sf.constraint_matrix)):
        phase1_matrix.append(list(sf.constraint_matrix[r_idx]) + [sf.rhs[r_idx]])

    # Initial W' row: +1 for each artificial variable, 0 elsewhere (representing W' + sum(a) = 0)
    w_row = [Fraction(1) if v in art_set else Fraction(0) for v in sf.var_names] + [Fraction(0)]
    # Eliminate basic artificial variables from W' row
    for r_idx, bvar in enumerate(basic_vars):
        if bvar in art_set:
            w_row = [w_row[c] - phase1_matrix[r_idx][c] for c in range(num_cols)]
    phase1_matrix.append(w_row)

    tableau = SimplexTableau(
        var_names=sf.var_names,
        basic_vars=basic_vars,
        matrix=phase1_matrix,
        obj_label="W'",
        objective_sign=-1,  # Reported W = -W' = sum(artificials) >= 0
    )
    initial_snap = tableau.snapshot()

    p1_init_msg = (
        f"Phase I: Added artificial variable(s) {', '.join(sf.artificial_vars)}. "
        f"Constructed auxiliary objective W = {' + '.join(sf.artificial_vars)} (maximizing W' = -W) "
        f"and eliminated basic artificial variables from the W' row. Initial W = {format_fraction(tableau.objective_value)}."
    )
    explanations.append(p1_init_msg)
    history.append(
        IterationStep(
            iteration=0,
            phase="Phase I",
            title="Phase I: Initial Auxiliary Tableau",
            tableau=initial_snap,
            objective_value=tableau.objective_value,
            explanation=p1_init_msg,
        )
    )

    p1_status, p1_iters, _ = run_primal_simplex_loop(
        tableau=tableau,
        phase_name="Phase I",
        history=history,
        explanations=explanations,
        start_iteration=1,
        max_iterations=max_iterations,
    )
    total_iters += p1_iters

    if p1_status != SolverStatus.OPTIMAL and p1_status != SolverStatus.MULTIPLE_OPTIMAL:
        return SolverResult(
            algorithm=ALGORITHM_TWO_PHASE,
            status=p1_status,
            iterations=total_iters,
            initial_tableau=initial_snap,
            history=history,
            final_tableau=tableau.snapshot(),
            explanations=explanations,
            standard_form_text=sf.to_text(),
            execution_time_ms=(time.perf_counter() - t0) * 1000,
        )

    # Check if W > 0 (i.e. W' < 0) -> Infeasible
    w_val = tableau.objective_value
    if w_val > 0:
        infeas_msg = (
            f"Phase I terminated with minimum artificial sum W = {format_fraction(w_val)} > 0. "
            "Since artificial variables cannot all be driven to zero, the original problem is Infeasible."
        )
        explanations.append(infeas_msg)
        history.append(
            IterationStep(
                iteration=total_iters,
                phase="Phase I",
                title="Phase I: Problem is Infeasible (W > 0)",
                tableau=tableau.snapshot(),
                objective_value=w_val,
                explanation=infeas_msg,
            )
        )
        return SolverResult(
            algorithm=ALGORITHM_TWO_PHASE,
            status=SolverStatus.INFEASIBLE,
            iterations=total_iters,
            initial_tableau=initial_snap,
            history=history,
            final_tableau=tableau.snapshot(),
            explanations=explanations,
            standard_form_text=sf.to_text(),
            execution_time_ms=(time.perf_counter() - t0) * 1000,
        )

    # Drive any degenerate artificial variables (at 0) out of the basis or drop redundant rows
    rows_to_remove: list[int] = []
    for r_idx, bvar in enumerate(list(tableau.basic_vars)):
        if bvar in art_set:
            non_art_col = next(
                (
                    c
                    for c, vname in enumerate(tableau.var_names)
                    if vname not in art_set and tableau.matrix[r_idx][c] != 0
                ),
                None,
            )
            if non_art_col is not None:
                pivot_tableau(tableau, r_idx, non_art_col)
                total_iters += 1
                msg = (
                    f"Phase I cleanup: Pivoted degenerate artificial variable {bvar} out of the basis "
                    f"(replaced by {tableau.var_names[non_art_col]})."
                )
                explanations.append(msg)
            else:
                rows_to_remove.append(r_idx)

    if rows_to_remove:
        for r_idx in sorted(rows_to_remove, reverse=True):
            tableau.matrix.pop(r_idx)
            removed = tableau.basic_vars.pop(r_idx)
            explanations.append(
                f"Phase I cleanup: Removed redundant zero constraint row for artificial variable {removed}."
            )

    # --- PHASE II ---
    tableau.drop_columns(sf.artificial_vars)

    # Map original objective coefficients for remaining columns
    orig_obj_map = dict(zip(sf.var_names, sf.objective_coeffs))
    obj_label = "Z'" if sf.objective_sign == -1 else "Z"
    tableau.obj_label = obj_label
    tableau.objective_sign = sf.objective_sign

    # Reconstruct objective row: [-c_j | obj_constant]
    new_obj_row = [
        -orig_obj_map.get(v, Fraction(0)) for v in tableau.var_names
    ] + [sf.objective_constant]
    new_cols = len(tableau.var_names) + 1

    # Eliminate basic variables from the restored objective row
    for r_idx, bvar in enumerate(tableau.basic_vars):
        col_idx = tableau.var_names.index(bvar)
        factor = new_obj_row[col_idx]
        if factor != 0:
            new_obj_row = [
                new_obj_row[c] - factor * tableau.matrix[r_idx][c]
                for c in range(new_cols)
            ]

    tableau.matrix[tableau.obj_row_index] = new_obj_row

    p2_init_msg = (
        f"Phase II: Removed artificial variable columns ({', '.join(sf.artificial_vars)}), "
        f"restored original objective {obj_label}, and eliminated basic variables from the objective row. "
        f"Starting Phase II with {obj_label} = {format_fraction(tableau.objective_value)}."
    )
    explanations.append(p2_init_msg)
    history.append(
        IterationStep(
            iteration=total_iters,
            phase="Phase II",
            title="Phase II: Initial Restored Tableau",
            tableau=tableau.snapshot(),
            objective_value=tableau.objective_value,
            explanation=p2_init_msg,
        )
    )

    p2_status, p2_iters, alt_vars = run_primal_simplex_loop(
        tableau=tableau,
        phase_name="Phase II",
        history=history,
        explanations=explanations,
        start_iteration=total_iters + 1,
        max_iterations=max_iterations,
    )
    total_iters += p2_iters

    elapsed_ms = (time.perf_counter() - t0) * 1000
    var_values = (
        recover_original_variables(problem, tableau.current_solution(), sf.unrestricted_map)
        if p2_status in (SolverStatus.OPTIMAL, SolverStatus.MULTIPLE_OPTIMAL)
        else {}
    )
    opt_val = (
        tableau.objective_value
        if p2_status in (SolverStatus.OPTIMAL, SolverStatus.MULTIPLE_OPTIMAL)
        else None
    )

    return SolverResult(
        algorithm=ALGORITHM_TWO_PHASE,
        status=p2_status,
        optimal_value=opt_val,
        variable_values=var_values,
        iterations=total_iters,
        initial_tableau=initial_snap,
        history=history,
        final_tableau=tableau.snapshot(),
        explanations=explanations,
        standard_form_text=sf.to_text(),
        alternative_optima_vars=alt_vars,
        execution_time_ms=elapsed_ms,
    )
