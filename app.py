"""LP Solver — Interactive Linear Programming Web Application (Streamlit Entrypoint)."""

from __future__ import annotations

import streamlit as st

from ui.comparison import render_comparison
from ui.home import render_home
from ui.problem_editor import render_problem_editor
from ui.results import render_results
from ui.solver_workspace import render_solver_workspace
from ui.styles import inject_custom_css

PAGES = [
    "Home",
    "Problem Editor",
    "Solver Workspace",
    "Results",
    "Algorithm Comparison",
]


def main() -> None:
    st.set_page_config(
        page_title="LP Solver — Interactive Linear Programming",
        page_icon="📐",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Home"

    with st.sidebar:
        st.markdown("## 📐 LP Solver")
        st.caption("Exact Rational Mathematical Optimization Engine")
        st.markdown("---")
        current_idx = PAGES.index(st.session_state["nav_page"]) if st.session_state["nav_page"] in PAGES else 0
        selected_page = st.radio(
            "Navigation",
            options=PAGES,
            index=current_idx,
            label_visibility="collapsed",
        )
        if selected_page != st.session_state["nav_page"]:
            st.session_state["nav_page"] = selected_page
            st.rerun()

        st.markdown("---")
        st.caption("Algorithms: Simplex • Dual Simplex • Two-Phase • Charnes-Cooper FLP • Gomory Cutting Plane")

    page = st.session_state["nav_page"]
    if page == "Home":
        render_home()
    elif page == "Problem Editor":
        render_problem_editor()
    elif page == "Solver Workspace":
        render_solver_workspace()
    elif page == "Results":
        render_results()
    elif page == "Algorithm Comparison":
        render_comparison()


if __name__ == "__main__":
    main()
