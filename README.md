# LP Solver — Interactive Linear Programming Solver

An academic, interactive web application for solving Linear Programming (LP), Integer Linear Programming (ILP), and Linear-Fractional Programming (FLP) problems **from scratch** using exact rational arithmetic (`fractions.Fraction`).

No external optimization solvers (SciPy Optimize, PuLP, OR-Tools, Pyomo) are used anywhere in the solving pipeline.

---

## Supported Algorithms

1. **Simplex Method** — Standard-form conversion, slack variables, minimum ratio test, Bland's anti-cycling rule, unboundedness detection, degeneracy handling, and multiple optimal solution detection.
2. **Dual Simplex Method** — Initial dual-feasibility validation, leaving row selection, dual ratio test, and infeasibility detection.
3. **Two-Phase Method** — Phase I auxiliary minimization of artificial variables (with infeasibility detection when $W > 0$ and degenerate artificial cleanup) followed by Phase II objective restoration.
4. **Fractional Linear Programming (Charnes-Cooper Transformation)** — Transforms $Z = \frac{c^T x + \alpha}{d^T x + \beta}$ via $t = \frac{1}{d^T x + \beta}$, $y = tx$, validates $d^T x + \beta > 0$, solves the equivalent LP, and recovers $x^* = y^* / t^*$.
5. **Cutting Plane Method (Gomory Fractional Cuts)** — Solves the LP relaxation, checks exact integrality, generates Gomory cuts using exact `Fraction` fractional parts, and re-optimizes via Dual Simplex.

---

## Mathematical Input Syntax

```text
# Comments start with # or //
Maximize Z = 3x1 + 5x2

Subject to:
x1 + x2 <= 4
2x1 + x2 <= 6
3x1 + 2x2 <= 18

x1, x2 >= 0
```

- **Operators**: `<=`, `>=`, `=`
- **Coefficients**: integers, decimals (`0.5`), and fractions (`3/4`)
- **Variable Restrictions**: `x1, x2 >= 0`, `x3 unrestricted` (or `free`), `x1, x2 integer`
- **Fractional Objectives (FLP)**: `Maximize Z = (2x1 + 3x2 + 1) / (x1 + 2x2 + 4)`

---

## Project Structure

```text
interactive-lp-solver/
├── app.py                  # Streamlit application entrypoint
├── .streamlit/config.toml  # Light workspace theme configuration
├── core/                   # Data models, safe parser, standard form, tableau, pivot, validation
├── solvers/                # From-scratch implementations of all 5 algorithms
├── ui/                     # Home, Problem Editor, Solver Workspace, Results, Comparison
├── utils/                  # Exact Fraction helpers, LaTeX/tableau formatting, export, 2D Plotly charts
├── examples/               # Curated sample problems for all algorithms
├── tests/                  # Unit & integration test suite (pytest)
└── requirements.txt
```

---

## Setup & Running

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Web Application

```bash
streamlit run app.py
```

### 3. Run the Automated Test Suite

```bash
python -m pytest -v
```
