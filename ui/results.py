"""Results Page displaying final solution, tableau, 2D chart, copy & export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.result import SolverResult
from ui.solver_workspace import _status_badge
from utils.export import (
    result_to_json,
    result_to_markdown_report,
    result_to_text_summary,
)
from utils.formatting import style_tableau_df
from utils.fractions import format_fraction
from utils.visualization import plot_2d_feasible_region


def render_results() -> None:
    st.title("Results")

    problem = st.session_state.get("current_problem")
    result: SolverResult | None = st.session_state.get("current_result")

    if problem is None or result is None:
        st.info("No solved problem available yet. Go to **Problem Editor** first.")
        if st.button("Open Problem Editor", type="primary"):
            st.session_state["nav_page"] = "Problem Editor"
            st.rerun()
        return

    st.markdown(
        f"**Algorithm:** `{result.algorithm}` &nbsp; {_status_badge(result.status)}",
        unsafe_allow_html=True,
    )
    st.markdown("")

    c1, c2, c3 = st.columns(3)
    opt_str = (
        f"{format_fraction(result.optimal_value)} ({float(result.optimal_value):.6g})"
        if result.optimal_value is not None
        else "N/A"
    )
    c1.metric("Optimal Objective Value (Z*)", opt_str)
    c2.metric("Total Pivot Iterations", result.iterations)
    c3.metric("Execution Time", f"{result.execution_time_ms:.2f} ms")

    if result.error_message:
        st.error(result.error_message)

    if result.alternative_optima_vars:
        st.info(
            f"Multiple Optimal Solutions detected: non-basic variable(s) "
            f"`{', '.join(result.alternative_optima_vars)}` have zero reduced cost at optimality."
        )

    if result.variable_values:
        st.subheader("Decision Variable Values")
        var_rows = [
            {
                "Variable": v,
                "Exact Value": format_fraction(val),
                "Decimal Value": round(float(val), 6),
            }
            for v, val in result.variable_values.items()
        ]
        st.dataframe(pd.DataFrame(var_rows), use_container_width=True, hide_index=True)

    # 2D Graphical Visualization
    if len(problem.variable_names) == 2:
        st.subheader("2D Graphical Visualization")
        fig = plot_2d_feasible_region(problem, result)
        if fig is not None:
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.caption(
            f"2D graphical visualization is available for 2-variable problems "
            f"(current problem has {len(problem.variable_names)} variables)."
        )

    if result.final_tableau is not None:
        st.subheader("Final Tableau")
        as_float = st.toggle("Display Final Tableau as Decimals", value=False, key="res_float")
        st.dataframe(
            style_tableau_df(result.final_tableau, as_float=as_float),
            use_container_width=True,
        )

    # Copy & Export Results
    st.markdown("---")
    st.subheader("Copy & Export Results")
    exp_col1, exp_col2 = st.columns([2, 1], gap="large")
    with exp_col1:
        st.markdown("**Copy-Ready Summary** (use the copy icon in the top-right corner of the box)")
        st.code(result_to_text_summary(problem, result), language="text")
    with exp_col2:
        st.markdown("**Download Report**")
        st.download_button(
            label="Export Markdown (.md)",
            data=result_to_markdown_report(problem, result),
            file_name="lp_solver_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
        st.download_button(
            label="Export JSON (.json)",
            data=result_to_json(problem, result),
            file_name="lp_solver_result.json",
            mime="application/json",
            use_container_width=True,
        )
