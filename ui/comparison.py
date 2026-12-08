"""Algorithm Comparison page for comparing all applicable solvers on the same problem."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from core.parser import ParseError, parse_problem
from core.validation import ALL_ALGORITHMS, validate_for_algorithm
from examples.sample_problems import SAMPLE_PROBLEMS
from solvers.dispatcher import run_solver
from utils.fractions import format_fraction


def render_comparison() -> None:
    st.title("Algorithm Comparison")
    st.markdown(
        "Compare all compatible optimization algorithms side-by-side on the same mathematical problem."
    )

    default_text = st.session_state.get("editor_text") or SAMPLE_PROBLEMS[0].text
    text = st.text_area("Problem to Compare", value=default_text, height=220)

    if st.button("Run Comparison", type="primary"):
        try:
            problem = parse_problem(text)
        except ParseError as exc:
            st.error(f"Syntax Error: {exc}")
            return

        rows = []
        results_map = {}
        skipped = []
        for algo in ALL_ALGORITHMS:
            val = validate_for_algorithm(problem, algo)
            if not val.valid:
                skipped.append((algo, "; ".join(val.errors)))
                continue

            res = run_solver(problem, algo)
            results_map[algo] = res
            vars_str = (
                ", ".join(f"{k}={format_fraction(v)}" for k, v in res.variable_values.items())
                if res.variable_values
                else "—"
            )
            obj_str = (
                f"{format_fraction(res.optimal_value)} ({float(res.optimal_value):.4g})"
                if res.optimal_value is not None
                else "—"
            )
            rows.append(
                {
                    "Algorithm": algo,
                    "Status": res.status.value,
                    "Optimal Z*": obj_str,
                    "Decision Variables": vars_str,
                    "Iterations": res.iterations,
                    "Time (ms)": round(res.execution_time_ms, 2),
                }
            )

        if rows:
            st.subheader("Compatible Algorithms Comparison")
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)

            if len(rows) >= 2:
                c1, c2 = st.columns(2)
                with c1:
                    fig_iter = px.bar(
                        df,
                        x="Algorithm",
                        y="Iterations",
                        title="Pivot Iterations by Algorithm",
                        color="Algorithm",
                    )
                    fig_iter.update_layout(showlegend=False, template="plotly_white", height=320)
                    st.plotly_chart(fig_iter, use_container_width=True)
                with c2:
                    fig_time = px.bar(
                        df,
                        x="Algorithm",
                        y="Time (ms)",
                        title="Execution Time (ms) by Algorithm",
                        color="Algorithm",
                    )
                    fig_time.update_layout(showlegend=False, template="plotly_white", height=320)
                    st.plotly_chart(fig_time, use_container_width=True)
        else:
            st.warning("No algorithms were applicable to this problem.")

        if skipped:
            with st.expander("Excluded Algorithms (Not Applicable to This Problem)", expanded=True):
                for algo, reason in skipped:
                    st.markdown(f"- **{algo}**: {reason}")
