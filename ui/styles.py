"""Custom CSS styling for LP Solver (dark navy sidebar, light workspace, blue actions)."""

from __future__ import annotations

import streamlit as st


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* Main workspace */
        .stApp {
            background-color: #f8fafc;
            color: #0f172a;
        }
        /* Dark navy sidebar */
        section[data-testid="stSidebar"] {
            background-color: #0f172a;
            color: #f8fafc;
        }
        section[data-testid="stSidebar"] * {
            color: #e2e8f0;
        }
        section[data-testid="stSidebar"] .stRadio label:hover {
            color: #60a5fa;
        }
        /* Primary blue buttons */
        div.stButton > button[kind="primary"] {
            background-color: #2563eb;
            border-color: #2563eb;
            color: #ffffff;
            font-weight: 600;
            border-radius: 8px;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #1d4ed8;
            border-color: #1d4ed8;
        }
        /* Cards */
        .lp-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 1.05rem 1.2rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }
        .lp-workflow-bar {
            background: #eff6ff;
            border: 1px solid #bfdbfe;
            color: #1e3a8a;
            border-radius: 10px;
            padding: 0.75rem 1.1rem;
            font-weight: 500;
            margin-bottom: 1rem;
        }
        .lp-badge-ok {
            display: inline-block;
            background: #dcfce7;
            color: #166534;
            font-weight: 600;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.85rem;
        }
        .lp-badge-warn {
            display: inline-block;
            background: #fef3c7;
            color: #92400e;
            font-weight: 600;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.85rem;
        }
        .lp-badge-err {
            display: inline-block;
            background: #fee2e2;
            color: #991b1b;
            font-weight: 600;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.85rem;
        }
        /* Metric cards */
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 0.75rem 1rem;
        }
        /* Monospace math editor */
        textarea {
            font-family: "JetBrains Mono", "Fira Code", Consolas, monospace !important;
            font-size: 0.95rem !important;
            line-height: 1.5 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
