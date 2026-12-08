"""Dual Simplex Method implemented from scratch with exact rational arithmetic."""

from __future__ import annotations

from fractions import Fraction
import time

from core.pivot import (
    dual_ratio_test,
    pivot_tableau,
    select_leaving_dual,
)
from core.problem import LPProblem
from core.result import (
    IterationStep,
    SolverResult,
    SolverStatus,
)
from core.standard_form import to_standard_form
from core.tableau import SimplexTableau
from core.validation import ALGORITHM_DUAL_SIMPLEX, validate_for_algorithm
from solvers.simplex import build_initial_simplex_tableau, recover_original_variables
from utils.fractions import format_fraction


def run_dual_simplex_loop(
    tableau: SimplexTableau,
    phase_name: str,
    history: list[IterationStep],
    explanations: list[str],
    start_iteration: int = 1,
    max_iterations: int = 200,
) -> tuple[SolverStatus, int, list[str]]:
    """Run the Dual Simplex pivot loop on a dual-feasible SimplexTableau."""
    if not tableau.is_dual_feasible():
        msg = "Tableau is not dual feasible (negative entry in objective row); cannot run Dual Simplex."
        explanations.append(msg)
        return SolverStatus.UNSUPPORTED, 0, []

    iterations_done = 0
    use_blands_rule = False
    degenerate_streak = 0

    for step_num in range(start_iteration, start_iteration + max_iterations):
        leaving_row = select_leaving_dual(tableau, use_blands_rule=use_blands_rule)
        if leaving_row is None:
            basic_set = set(tableau.basic_vars)
            alt_vars = [
                tableau.var_names[c]
                for c in range(tableau.num_vars)
                if tableau.var_names[c] not in basic_set and tableau.obj_row[c] == 0
            ]
            status = SolverStatus.MULTIPLE_OPTIMAL if alt_vars else SolverStatus.OPTIMAL
            opt_msg = (
                f"Primal feasibility achieved while maintaining dual feasibility: all RHS values are >= 0. "
                f"Optimal objective value = {format_fraction(tableau.objective_value)}."
            )
            if alt_vars:
                opt_msg += (
                    f" Non-basic variable(s) {', '.join(alt_vars)} have zero reduced cost, "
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

        leaving_var = tableau.basic_vars[leaving_row]
        leaving_rhs = tableau.matrix[leaving_row][tableau.rhs_col]
        entering_col, ratios = dual_ratio_test(
            tableau, leaving_row, use_blands_rule=use_blands_rule
        )

        if entering_col is None:
            msg = (
                f"Infeasibility detected at iteration {step_num}: leaving row {leaving_row + 1} "
                f"({leaving_var}) has negative RHS ({format_fraction(leaving_rhs)}), "
                f"and all coefficients in that row are >= 0. No valid entering variable exists."
            )
            explanations.append(msg)
            history.append(
                IterationStep(
                    iteration=step_num,
                    phase=phase_name,
                    title=f"{phase_name}: Infeasibility Detected",
                    tableau=tableau.snapshot(),
                    leaving_var=leaving_var,
                    pivot_row=leaving_row,
                    ratios=ratios,
                    objective_value=tableau.objective_value,
                    explanation=msg,
                )
            )
            return SolverStatus.INFEASIBLE, iterations_done, []

        entering_var = tableau.var_names[entering_col]
        min_ratio = next((r.ratio for r in ratios if r.row_index == entering_col), None)
        pivot_elem = tableau.matrix[leaving_row][entering_col]

        if min_ratio == 0:
            degenerate_streak += 1
            if degenerate_streak >= 2:
                use_blands_rule = True
        else:
            degenerate_streak = 0

        ratio_parts = [
            f"{r.basic_var}: |{format_fraction(r.rhs)}/{format_fraction(r.pivot_col_val)}| = {format_fraction(r.ratio)}"
            if r.ratio is not None and r.rhs is not None and r.pivot_col_val is not None
            else f"{r.basic_var}: — ({r.note})"
            for r in ratios
        ]
        rule_note = " (using Bland's anti-cycling rule)" if use_blands_rule else ""

        pivot_tableau(tableau, leaving_row, entering_col)
        iterations_done += 1

        msg = (
            f"Dual Iteration {step_num}{rule_note}: Selected leaving variable **{leaving_var}** "
            f"(most negative RHS = {format_fraction(leaving_rhs)}). "
            f"Dual ratio test: [{'; '.join(ratio_parts)}]. "
            f"Entering variable is **{entering_var}** (ratio = {format_fraction(min_ratio) if min_ratio is not None else 'N/A'}). "
            f"Pivoted on {format_fraction(pivot_elem)} at row {leaving_row + 1}, column {entering_var}. "
            f"New objective value = {format_fraction(tableau.objective_value)}."
        )
        explanations.append(msg)
        history.append(
            IterationStep(
                iteration=step_num,
                phase=phase_name,
                title=f"{phase_name} — Iteration {step_num}: {leaving_var} leaves, {entering_var} enters",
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


def solve_dual_simplex(problem: LPProblem, max_iterations: int = 200) -> SolverResult:
    """Solve an LPProblem using the Dual Simplex Method."""
    t0 = time.perf_counter()
    validation = validate_for_algorithm(problem, ALGORITHM_DUAL_SIMPLEX)
    if not validation.valid:
        return SolverResult(
            algorithm=ALGORITHM_DUAL_SIMPLEX,
            status=SolverStatus.UNSUPPORTED,
            error_message=" ".join(validation.errors),
            execution_time_ms=(time.perf_counter() - t0) * 1000,
        )

    sf = to_standard_form(problem, allow_negative_rhs_le=True, add_artificials=False)
    tableau = build_initial_simplex_tableau(sf)
    initial_snap = tableau.snapshot()

    history: list[IterationStep] = [
        IterationStep(
            iteration=0,
            phase="Dual Simplex",
            title="Initial Dual-Feasible Tableau",
            tableau=initial_snap,
            objective_value=tableau.objective_value,
            explanation=(
                "Converted all constraints to <= form and added slack variables "
                f"({', '.join(sf.slack_vars)}). The tableau is initially dual feasible "
                f"(all {tableau.obj_label}-row entries >= 0) with {tableau.obj_label} = {format_fraction(tableau.objective_value)}."
            ),
        )
    ]
    explanations: list[str] = [history[0].explanation]

    status, iters, alt_vars = run_dual_simplex_loop(
        tableau=tableau,
        phase_name="Dual Simplex",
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
        algorithm=ALGORITHM_DUAL_SIMPLEX,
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
