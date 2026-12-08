"""Home / Dashboard page for LP Solver."""

from __future__ import annotations

import streamlit as st

from examples.sample_problems import SAMPLE_PROBLEMS


ALGO_DESCRIPTIONS = [
    (
        "Simplex Method",
        "Solves standard-form LPs with <= constraints and non-negative RHS using exact Gauss-Jordan pivoting, minimum ratio tests, and Bland's anti-cycling rule.",
        0,
    ),
    (
        "Dual Simplex Method",
        "Starts from a dual-feasible tableau (reduced costs >= 0) and iteratively restores primal feasibility using the dual ratio test.",
        1,
    ),
    (
        "Two-Phase Method",
        "Handles general LPs with =, >=, and <= constraints by minimizing artificial variables in Phase I before optimizing the original objective in Phase II.",
        2,
    ),
    (
        "Fractional Linear Programming",
        "Applies the Charnes-Cooper transformation (y = tx, t > 0) to convert linear-fractional objectives into an equivalent LP.",
        3,
    ),
    (
        "Cutting Plane Method",
        "Solves pure Integer Linear Programs using Gomory Fractional Cuts and Dual Simplex re-optimization with exact rational arithmetic.",
        4,
    ),
]


def _load_into_editor(text: str, algorithm: str) -> None:
    st.session_state["editor_text"] = text
    st.session_state["editor_widget"] = text
    st.session_state["selected_algorithm"] = algorithm
    st.session_state["nav_page"] = "Problem Editor"
    st.rerun()


def render_home() -> None:
    st.title("LP Solver")
    st.markdown(
        "### Interactive Linear, Fractional & Integer Programming Solver\n"
        "Write mathematical optimization problems directly in natural notation, solve them from scratch "
        "using exact `fractions.Fraction` arithmetic, and inspect every tableau, ratio test, and pivot step."
    )

    st.markdown(
        '<div class="lp-workflow-bar">'
        "Workflow: <strong>1. Write Problem</strong> &rarr; <strong>2. Select Algorithm</strong> &rarr; "
        "<strong>3. Solve</strong> &rarr; <strong>4. Inspect Every Step</strong> &rarr; <strong>5. Export Results</strong>"
        "</div>",
        unsafe_allow_html=True,
    )

    col1, col2, _ = st.columns([1.5, 1.5, 2.0])
    with col1:
        if st.button("Create New Problem", type="primary", use_container_width=True):
            st.session_state["nav_page"] = "Problem Editor"
            st.rerun()
    with col2:
        if st.button("Compare Algorithms", use_container_width=True):
            st.session_state["nav_page"] = "Algorithm Comparison"
            st.rerun()

    st.markdown("---")
    st.subheader("Supported Algorithms")
    cols = st.columns(2)
    for idx, (name, desc, sample_idx) in enumerate(ALGO_DESCRIPTIONS):
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="lp-card">
                    <h4 style="margin:0 0 0.35rem 0; color:#1e3a8a;">{idx + 1}. {name}</h4>
                    <p style="margin:0; font-size:0.92rem; color:#475569;">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            sample = SAMPLE_PROBLEMS[sample_idx]
            if st.button(f"Try {name} Example", key=f"try_algo_{idx}", use_container_width=True):
                _load_into_editor(sample.text, sample.recommended_algorithm)

    recent = st.session_state.get("recent_problems", [])
    if recent:
        st.markdown("---")
        hcol1, hcol2 = st.columns([4, 1])
        hcol1.subheader("Problem History")
        if hcol2.button("Clear History", use_container_width=True):
            st.session_state["recent_problems"] = []
            st.rerun()

        for idx, item in enumerate(reversed(recent[-8:])):
            with st.expander(f"{item['title']} — {item['algorithm']} ({item['status']})"):
                st.code(item["text"], language="text")
                if st.button("Load in Editor", key=f"load_recent_{idx}"):
                    _load_into_editor(item["text"], item["algorithm"])
