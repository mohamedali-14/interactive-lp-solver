"""Problem Editor page for LP Solver."""

from __future__ import annotations

import streamlit as st

from core.parser import ParseError, parse_problem
from core.validation import ALL_ALGORITHMS, validate_for_algorithm
from examples.sample_problems import SAMPLE_PROBLEMS
from solvers.dispatcher import run_solver


def _on_load_example(text: str, algorithm: str) -> None:
    st.session_state["editor_text"] = text
    st.session_state["editor_widget"] = text
    st.session_state["selected_algorithm"] = algorithm


def _on_clear_editor() -> None:
    st.session_state["editor_text"] = ""
    st.session_state["editor_widget"] = ""


def render_problem_editor() -> None:
    st.title("Problem Editor")
    st.markdown("Write your mathematical optimization problem, choose an algorithm, and click **Solve**.")

    if "editor_text" not in st.session_state:
        st.session_state["editor_text"] = SAMPLE_PROBLEMS[0].text
    if "editor_widget" not in st.session_state:
        st.session_state["editor_widget"] = st.session_state["editor_text"]
    if "selected_algorithm" not in st.session_state:
        st.session_state["selected_algorithm"] = ALL_ALGORITHMS[0]

    left_col, right_col = st.columns([3, 2], gap="large")

    with right_col:
        st.markdown("**Load Sample Problem**")
        example_titles = [ex.title for ex in SAMPLE_PROBLEMS]
        selected_ex_title = st.selectbox(
            "Sample Problems",
            options=example_titles,
            index=0,
            label_visibility="collapsed",
        )
        selected_ex = next(e for e in SAMPLE_PROBLEMS if e.title == selected_ex_title)
        st.caption(selected_ex.description)
        st.button(
            "Load Example",
            use_container_width=True,
            on_click=_on_load_example,
            args=(selected_ex.text, selected_ex.recommended_algorithm),
        )

        st.markdown("---")
        algo_idx = (
            ALL_ALGORITHMS.index(st.session_state["selected_algorithm"])
            if st.session_state["selected_algorithm"] in ALL_ALGORITHMS
            else 0
        )
        algorithm = st.selectbox("Solving Algorithm", options=ALL_ALGORITHMS, index=algo_idx)
        st.session_state["selected_algorithm"] = algorithm

        with st.expander("Syntax Quick Reference", expanded=True):
            st.markdown(
                """
                - **Objective**: `Maximize Z = 3x1 + 5x2` or `Minimize Z = ...`
                - **Fractional (FLP)**: `Maximize Z = (2x1 + 3x2 + 1) / (x1 + 2x2 + 4)`
                - **Constraints**: `x1 + x2 <= 4`, `2x1 - x2 >= 3`, `x1 + x2 = 5`
                - **Bounds / Types**: `x1, x2 >= 0`, `x3 unrestricted`, `x1, x2 integer`
                - **Coefficients**: integers, decimals (`0.5`), fractions (`3/4`)
                - **Comments**: `# comment` or `// comment`
                """
            )

    with left_col:
        editor_text = st.text_area(
            "Mathematical Problem Input",
            height=330,
            key="editor_widget",
            placeholder="Maximize Z = 3x1 + 5x2\nSubject to:\nx1 + x2 <= 4\nx1, x2 >= 0",
        )
        st.session_state["editor_text"] = editor_text

        btn_col1, btn_col2, _ = st.columns([1.2, 1, 1.8])
        solve_clicked = btn_col1.button("Solve", type="primary", use_container_width=True)
        btn_col2.button("Clear", use_container_width=True, on_click=_on_clear_editor)

    if solve_clicked:
        try:
            problem = parse_problem(editor_text)
        except ParseError as exc:
            st.error(f"Syntax Error: {exc}")
            return

        validation = validate_for_algorithm(problem, algorithm)
        if not validation.valid:
            for err in validation.errors:
                st.error(f"Validation Error: {err}")
            return

        for warn in validation.warnings:
            st.warning(warn)

        result = run_solver(problem, algorithm)
        st.session_state["current_problem"] = problem
        st.session_state["current_result"] = result
        st.session_state["current_step_idx"] = 0

        recent = st.session_state.setdefault("recent_problems", [])
        recent.append(
            {
                "title": f"{problem.sense.value} ({', '.join(problem.variable_names)})",
                "algorithm": algorithm,
                "status": result.status.value,
                "text": editor_text,
            }
        )

        st.session_state["nav_page"] = "Solver Workspace"
        st.rerun()
