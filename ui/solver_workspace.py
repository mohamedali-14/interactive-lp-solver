"""Interactive Solver Workspace page with step-by-step tableau navigation."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.result import SolverResult, SolverStatus
from utils.formatting import format_problem_latex, style_tableau_df
from utils.fractions import format_fraction


def _status_badge(status: SolverStatus) -> str:
    if status in (SolverStatus.OPTIMAL, SolverStatus.MULTIPLE_OPTIMAL):
        return f'<span class="lp-badge-ok">{status.value}</span>'
    if status in (SolverStatus.ITERATION_LIMIT, SolverStatus.UNSUPPORTED):
        return f'<span class="lp-badge-warn">{status.value}</span>'
    return f'<span class="lp-badge-err">{status.value}</span>'


def render_solver_workspace() -> None:
    st.title("Solver Workspace")

    problem = st.session_state.get("current_problem")
    result: SolverResult | None = st.session_state.get("current_result")

    if problem is None or result is None:
        st.info("No active problem yet. Go to **Problem Editor** to enter and solve a problem.")
        if st.button("Open Problem Editor", type="primary"):
            st.session_state["nav_page"] = "Problem Editor"
            st.rerun()
        return

    # Header summary
    hcol1, hcol2 = st.columns([3, 1.3])
    with hcol1:
        st.markdown(f"**Algorithm:** `{result.algorithm}` &nbsp; {_status_badge(result.status)}", unsafe_allow_html=True)
    with hcol2:
        if st.button("View Results", type="primary", use_container_width=True):
            st.session_state["nav_page"] = "Results"
            st.rerun()

    if result.error_message and not result.history:
        st.error(result.error_message)
        return

    with st.expander("Original Mathematical Problem & Standard Form", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Original Formulation**")
            st.latex(format_problem_latex(problem))
        with c2:
            st.markdown("**Standard Form Conversion**")
            st.code(result.standard_form_text or "N/A", language="text")

    history = result.history
    if not history:
        st.warning("No iteration steps were recorded.")
        return

    total_steps = len(history)
    step_idx = st.session_state.get("current_step_idx", 0)
    step_idx = max(0, min(step_idx, total_steps - 1))
    st.session_state["current_step_idx"] = step_idx

    # Phase quick-jump bar if multiple distinct phases exist
    seen_phases: list[tuple[str, int]] = []
    for idx, s in enumerate(history):
        if not seen_phases or seen_phases[-1][0] != s.phase:
            seen_phases.append((s.phase, idx))
    if len(seen_phases) > 1:
        st.caption("Jump to Phase:")
        pcols = st.columns(min(len(seen_phases), 5))
        for p_i, (p_name, p_start) in enumerate(seen_phases[:5]):
            if pcols[p_i].button(p_name, key=f"phase_jump_{p_i}", use_container_width=True):
                st.session_state["current_step_idx"] = p_start
                st.rerun()

    # Navigation controls
    nav1, nav2, nav3, nav4, nav5 = st.columns([1, 1.3, 1.1, 1.2, 2.0])
    if nav1.button("Reset", use_container_width=True, disabled=(step_idx == 0)):
        st.session_state["current_step_idx"] = 0
        st.rerun()
    if nav2.button("◀ Prev Step", use_container_width=True, disabled=(step_idx == 0)):
        st.session_state["current_step_idx"] = step_idx - 1
        st.rerun()
    if nav3.button("Next Step ▶", use_container_width=True, disabled=(step_idx >= total_steps - 1)):
        st.session_state["current_step_idx"] = step_idx + 1
        st.rerun()
    if nav4.button("Auto Solve", type="primary", use_container_width=True, disabled=(step_idx >= total_steps - 1)):
        st.session_state["current_step_idx"] = total_steps - 1
        st.rerun()
    with nav5:
        as_float = st.toggle("Show Decimals", value=False)

    # Progress slider
    if total_steps > 1:
        chosen = st.slider(
            "Step Navigator",
            min_value=0,
            max_value=total_steps - 1,
            value=step_idx,
            format="Step %d",
        )
        if chosen != step_idx:
            st.session_state["current_step_idx"] = chosen
            st.rerun()

    step = history[step_idx]
    st.markdown(f"### Step {step_idx + 1} of {total_steps} — `{step.phase}`: {step.title}")

    # Step metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Iteration", step.iteration)
    m2.metric("Entering Variable", step.entering_var or "—")
    m3.metric("Leaving Variable", step.leaving_var or "—")
    obj_str = format_fraction(step.objective_value) if step.objective_value is not None else "—"
    m4.metric("Objective Value", obj_str)

    # Explanation box (render markdown properly)
    with st.container(border=True):
        st.markdown("**Mathematical Explanation**")
        st.markdown(step.explanation)

    # Tableau display
    if step.tableau is not None:
        st.markdown("**Current Simplex Tableau**")
        styled = style_tableau_df(
            step.tableau,
            pivot_row=step.pivot_row,
            pivot_col=step.pivot_col,
            as_float=as_float,
        )
        st.dataframe(styled, use_container_width=True)

        if step.pivot_element is not None and step.pivot_row is not None:
            st.caption(
                f"Pivot Element: **{format_fraction(step.pivot_element)}** "
                f"(Row {step.pivot_row + 1}, Column `{step.entering_var}`)"
            )

    # Ratio calculations
    if step.ratios:
        with st.expander("Ratio Test Calculations", expanded=True):
            ratio_rows = [
                {
                    "Variable": r.basic_var,
                    "Numerator": format_fraction(r.rhs) if r.rhs is not None else "—",
                    "Denominator": format_fraction(r.pivot_col_val) if r.pivot_col_val is not None else "—",
                    "Ratio": format_fraction(r.ratio) if r.ratio is not None else "—",
                    "Note": r.note,
                }
                for r in step.ratios
            ]
            st.dataframe(pd.DataFrame(ratio_rows), use_container_width=True, hide_index=True)
