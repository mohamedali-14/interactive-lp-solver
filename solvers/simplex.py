"""Primal Simplex Method implemented from scratch with exact rational arithmetic."""

from __future__ import annotations

from fractions import Fraction
import time

from core.pivot import (
    pivot_tableau,
    primal_ratio_test,
    select_entering_primal,
)
from core.problem import LPProblem
from core.result import (
    IterationStep,
    SolverResult,
    SolverStatus,
)
from core.standard_form import StandardFormData, to_standard_form
from core.tableau import SimplexTableau
from core.validation import ALGORITHM_SIMPLEX, validate_for_algorithm
from utils.fractions import format_fraction


def recover_original_variables(
    problem: LPProblem,
    tableau_sol: dict[str, Fraction],
    unrestricted_map: dict[str, tuple[str, str]],
) -> dict[str, Fraction]:
    """Recover original decision variable values (including unrestricted x = x+ - x-)."""
    recovered: dict[str, Fraction] = {}
    for vname in problem.variable_names:
        if vname in unrestricted_map:
            vp, vm = unrestricted_map[vname]
            recovered[vname] = tableau_sol.get(vp, Fraction(0)) - tableau_sol.get(vm, Fraction(0))
        else:
            recovered[vname] = tableau_sol.get(vname, Fraction(0))
    return recovered


def build_initial_simplex_tableau(sf: StandardFormData) -> SimplexTableau:
    """Construct the initial Simplex tableau from standard form data."""
    if any(b is None for b in sf.basic_vars):
        raise ValueError("Cannot build Simplex tableau without a complete initial basis.")
    basic_vars = [b for b in sf.basic_vars if b is not None]

    matrix: list[list[Fraction]] = []
    for r_idx in range(len(sf.constraint_matrix)):
        row = list(sf.constraint_matrix[r_idx]) + [sf.rhs[r_idx]]
        matrix.append(row)

    # Objective row: Z' - c^T x = c_0  =>  [-c | c_0]
    obj_row = [-c for c in sf.objective_coeffs] + [sf.objective_constant]
    matrix.append(obj_row)

    obj_label = "Z'" if sf.objective_sign == -1 else "Z"
    return SimplexTableau(
        var_names=sf.var_names,
        basic_vars=basic_vars,
        matrix=matrix,
        obj_label=obj_label,
        objective_sign=sf.objective_sign,
    )


def run_primal_simplex_loop(
    tableau: SimplexTableau,
    phase_name: str,
    history: list[IterationStep],
    explanations: list[str],
    start_iteration: int = 1,
    max_iterations: int = 200,
) -> tuple[SolverStatus, int, list[str]]:
    """Run the Primal Simplex pivot loop on an already-feasible SimplexTableau.

    Returns (status, total_iterations_performed, alternative_optima_vars).
    """
    iterations_done = 0
    use_blands_rule = False
    degenerate_streak = 0

    for step_num in range(start_iteration, start_iteration + max_iterations):
        entering_col = select_entering_primal(tableau, use_blands_rule=use_blands_rule)
        if entering_col is None:
            # Optimal! Check for multiple optimal solutions (non-basic var with obj_row == 0)
            basic_set = set(tableau.basic_vars)
            alt_vars = [
                tableau.var_names[c]
                for c in range(tableau.num_vars)
                if tableau.var_names[c] not in basic_set and tableau.obj_row[c] == 0
            ]
            status = SolverStatus.MULTIPLE_OPTIMAL if alt_vars else SolverStatus.OPTIMAL
            opt_msg = (
                f"Optimality reached: all reduced costs in the {tableau.obj_label} row are >= 0. "
                f"Current objective value = {format_fraction(tableau.objective_value)}."
            )
            if alt_vars:
                opt_msg += (
                    f" Non-basic variable(s) {', '.join(alt_vars)} have reduced cost 0, "
                    "indicating multiple optimal solutions."
                )
            explanations.append(opt_msg)
            history.append(
                IterationStep(
                    iteration=step_num - 1,
                    phase=phase_name,
                    title=f"{phase_name}: Optimal Tableau",
                    tableau=tableau.snapshot(),
                    objective_value=tableau.objective_value,
                    explanation=opt_msg,
                )
            )
            return status, iterations_done, alt_vars

        entering_var = tableau.var_names[entering_col]
        entering_coeff = tableau.obj_row[entering_col]
        leaving_row, ratios = primal_ratio_test(
            tableau, entering_col, use_blands_rule=use_blands_rule
        )

        if leaving_row is None:
            msg = (
                f"Unboundedness detected at iteration {step_num}: entering variable {entering_var} "
                f"has negative objective row entry ({format_fraction(entering_coeff)}), "
                f"but all entries in column {entering_var} are <= 0. "
                "Therefore, the objective can improve without bound."
            )
            explanations.append(msg)
            history.append(
                IterationStep(
                    iteration=step_num,
                    phase=phase_name,
                    title=f"{phase_name}: Unboundedness Detected",
                    tableau=tableau.snapshot(),
                    entering_var=entering_var,
                    pivot_col=entering_col,
                    ratios=ratios,
                    objective_value=tableau.objective_value,
                    explanation=msg,
                )
            )
            return SolverStatus.UNBOUNDED, iterations_done, []

        leaving_var = tableau.basic_vars[leaving_row]
        min_ratio = next((r.ratio for r in ratios if r.row_index == leaving_row), None)
        pivot_elem = tableau.matrix[leaving_row][entering_col]

        if min_ratio == 0:
            degenerate_streak += 1
            if degenerate_streak >= 2:
                use_blands_rule = True
        else:
            degenerate_streak = 0

        ratio_parts = [
            f"{r.basic_var}: {format_fraction(r.rhs)}/{format_fraction(r.pivot_col_val)} = {format_fraction(r.ratio)}"
            if r.ratio is not None and r.rhs is not None and r.pivot_col_val is not None
            else f"{r.basic_var}: — ({r.note})"
            for r in ratios
        ]
        rule_note = " (using Bland's anti-cycling rule)" if use_blands_rule else ""
        degen_note = " [Degenerate pivot: minimum ratio is 0]" if min_ratio == 0 else ""

        pivot_tableau(tableau, leaving_row, entering_col)
        iterations_done += 1

        msg = (
            f"Iteration {step_num}{rule_note}: Selected entering variable **{entering_var}** "
            f"(objective row entry = {format_fraction(entering_coeff)}). "
            f"Minimum ratio test: [{'; '.join(ratio_parts)}]. "
            f"Leaving variable is **{leaving_var}** (ratio = {format_fraction(min_ratio) if min_ratio is not None else 'N/A'}). "
            f"Pivoted on element {format_fraction(pivot_elem)} at row {leaving_row + 1}, column {entering_var}. "
            f"New objective value = {format_fraction(tableau.objective_value)}.{degen_note}"
        )
        explanations.append(msg)
        history.append(
            IterationStep(
                iteration=step_num,
                phase=phase_name,
                title=f"{phase_name} — Iteration {step_num}: {entering_var} enters, {leaving_var} leaves",
                tableau=tableau.snapshot(),
                entering_var=entering_var,
                leaving_var=leaving_var,
                pivot_row=leaving_row,
                pivot_col=entering_col,
                pivot_element=pivot_elem,
                ratios=ratios,
                objective_value=tableau.objective_value,
                explanation=msg,
            )
        )

    msg = f"Iteration limit ({max_iterations}) reached without convergence."
    explanations.append(msg)
    return SolverStatus.ITERATION_LIMIT, iterations_done, []


def solve_simplex(problem: LPProblem, max_iterations: int = 200) -> SolverResult:
    """Solve an LPProblem using the Primal Simplex Method."""
    t0 = time.perf_counter()
    validation = validate_for_algorithm(problem, ALGORITHM_SIMPLEX)
    if not validation.valid:
        return SolverResult(
            algorithm=ALGORITHM_SIMPLEX,
            status=SolverStatus.UNSUPPORTED,
            error_message=" ".join(validation.errors),
            execution_time_ms=(time.perf_counter() - t0) * 1000,
        )

    sf = to_standard_form(problem, allow_negative_rhs_le=False, add_artificials=False)
    tableau = build_initial_simplex_tableau(sf)
    initial_snap = tableau.snapshot()

    history: list[IterationStep] = [
        IterationStep(
            iteration=0,
            phase="Simplex",
            title="Initial Simplex Tableau",
            tableau=initial_snap,
            objective_value=tableau.objective_value,
            explanation=(
                "Converted the problem to standard form by adding slack variables "
                f"({', '.join(sf.slack_vars)}). Initial basic feasible solution has "
                f"{tableau.obj_label} = {format_fraction(tableau.objective_value)}."
            ),
        )
    ]
    explanations: list[str] = [history[0].explanation]

    status, iters, alt_vars = run_primal_simplex_loop(
        tableau=tableau,
        phase_name="Simplex",
        history=history,
        explanations=explanations,
        start_iteration=1,
        max_iterations=max_iterations,
    )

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
        algorithm=ALGORITHM_SIMPLEX,
        status=status,
        optimal_value=opt_val,
        variable_values=var_values,
        iterations=iters,
        initial_tableau=initial_snap,
        history=history,
        final_tableau=tableau.snapshot(),
        explanations=explanations,
        standard_form_text=sf.to_text(),
        alternative_optima_vars=alt_vars,
        execution_time_ms=elapsed_ms,
    )
