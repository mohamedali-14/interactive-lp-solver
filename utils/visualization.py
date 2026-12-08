"""2D Plotly graphical visualization of feasible region, constraints, and optimal point."""

from __future__ import annotations

import math
import plotly.graph_objects as go

from core.problem import ConstraintOperator, LPProblem
from core.result import SolverResult


def _clip_polygon_halfplane(
    poly: list[tuple[float, float]],
    a: float,
    b: float,
    rhs: float,
    op: ConstraintOperator,
) -> list[tuple[float, float]]:
    """Sutherland-Hodgman clipping of a 2D polygon against a*x + b*y <= rhs (or >=)."""
    if not poly:
        return []

    def inside(pt: tuple[float, float]) -> bool:
        val = a * pt[0] + b * pt[1]
        if op == ConstraintOperator.LE:
            return val <= rhs + 1e-9
        if op == ConstraintOperator.GE:
            return val >= rhs - 1e-9
        return abs(val - rhs) <= 1e-9

    def intersect(p1: tuple[float, float], p2: tuple[float, float]) -> tuple[float, float]:
        d1 = (a * p1[0] + b * p1[1]) - rhs
        d2 = (a * p2[0] + b * p2[1]) - rhs
        denom = d1 - d2
        if abs(denom) < 1e-12:
            return p1
        t = d1 / denom
        return (p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1]))

    if op == ConstraintOperator.EQ:
        # Clip twice: <= rhs and >= rhs
        p_le = _clip_polygon_halfplane(poly, a, b, rhs, ConstraintOperator.LE)
        return _clip_polygon_halfplane(p_le, a, b, rhs, ConstraintOperator.GE)

    output: list[tuple[float, float]] = []
    prev = poly[-1]
    for curr in poly:
        if inside(curr):
            if not inside(prev):
                output.append(intersect(prev, curr))
            output.append(curr)
        elif inside(prev):
            output.append(intersect(prev, curr))
        prev = curr
    return output


def plot_2d_feasible_region(
    problem: LPProblem,
    result: SolverResult,
) -> go.Figure | None:
    """Create an interactive Plotly 2D graph for 2-variable problems."""
    if len(problem.variable_names) != 2:
        return None

    v1, v2 = problem.variable_names

    # Determine reasonable plot bounds
    max_coord = 12.0
    if result.is_optimal and result.variable_values:
        x_opt = float(result.variable_values.get(v1, 0))
        y_opt = float(result.variable_values.get(v2, 0))
        max_coord = max(max_coord, abs(x_opt) * 1.6 + 2.0, abs(y_opt) * 1.6 + 2.0)

    for c in problem.constraints:
        a = float(c.coeff(v1))
        b = float(c.coeff(v2))
        r = float(c.rhs)
        if abs(a) > 1e-9:
            max_coord = max(max_coord, min(abs(r / a) * 1.3 + 1.0, 50.0))
        if abs(b) > 1e-9:
            max_coord = max(max_coord, min(abs(r / b) * 1.3 + 1.0, 50.0))

    min_x = 0.0 if problem.variables[v1].non_negative else -max_coord
    min_y = 0.0 if problem.variables[v2].non_negative else -max_coord
    max_x = max_coord
    max_y = max_coord

    # Initial bounding box polygon
    poly: list[tuple[float, float]] = [
        (min_x, min_y),
        (max_x, min_y),
        (max_x, max_y),
        (min_x, max_y),
    ]

    for c in problem.constraints:
        poly = _clip_polygon_halfplane(
            poly, float(c.coeff(v1)), float(c.coeff(v2)), float(c.rhs), c.operator
        )

    fig = go.Figure()

    # Shade feasible region
    if len(poly) >= 3:
        px = [p[0] for p in poly] + [poly[0][0]]
        py = [p[1] for p in poly] + [poly[0][1]]
        fig.add_trace(
            go.Scatter(
                x=px,
                y=py,
                fill="toself",
                fillcolor="rgba(37, 99, 235, 0.14)",
                line=dict(color="rgba(37, 99, 235, 0.5)", width=1),
                name="Feasible Region",
                hoverinfo="skip",
            )
        )

    # Plot constraint lines
    palette = ["#1d4ed8", "#0f766e", "#7c3aed", "#b45309", "#be123c", "#0369a1"]
    for idx, c in enumerate(problem.constraints):
        a = float(c.coeff(v1))
        b = float(c.coeff(v2))
        r = float(c.rhs)
        color = palette[idx % len(palette)]
        xs: list[float] = []
        ys: list[float] = []
        if abs(b) > 1e-9:
            xs = [min_x, max_x]
            ys = [(r - a * x) / b for x in xs]
        elif abs(a) > 1e-9:
            x_val = r / a
            xs = [x_val, x_val]
            ys = [min_y, max_y]

        if xs:
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    line=dict(color=color, width=2),
                    name=f"{c.name}: {a:g}{v1} + {b:g}{v2} {c.operator.value} {r:g}",
                )
            )

    # Plot integer lattice points if integer problem and region is reasonable
    if problem.has_integer_variables and (max_x - min_x) <= 25 and (max_y - min_y) <= 25:
        int_xs: list[int] = []
        int_ys: list[int] = []
        for ix in range(math.ceil(min_x), math.floor(max_x) + 1):
            for iy in range(math.ceil(min_y), math.floor(max_y) + 1):
                pt = {v1: ix, v2: iy}
                if all(c.is_satisfied(pt) for c in problem.constraints):  # type: ignore[arg-type]
                    int_xs.append(ix)
                    int_ys.append(iy)
        if int_xs:
            fig.add_trace(
                go.Scatter(
                    x=int_xs,
                    y=int_ys,
                    mode="markers",
                    marker=dict(size=6, color="#64748b", symbol="circle"),
                    name="Integer Feasible Points",
                )
            )

    # Plot optimal point
    if result.is_optimal and result.variable_values:
        x_opt = float(result.variable_values.get(v1, 0))
        y_opt = float(result.variable_values.get(v2, 0))
        z_opt = float(result.optimal_value) if result.optimal_value is not None else 0.0
        fig.add_trace(
            go.Scatter(
                x=[x_opt],
                y=[y_opt],
                mode="markers+text",
                marker=dict(size=14, color="#16a34a", symbol="star", line=dict(width=1.5, color="#065f46")),
                text=[f"Optimal ({x_opt:g}, {y_opt:g})"],
                textposition="top right",
                name=f"Optimal Z* = {z_opt:g}",
            )
        )

    fig.update_layout(
        title=f"2D Feasible Region & Optimal Solution ({v1}, {v2})",
        xaxis_title=v1,
        yaxis_title=v2,
        xaxis=dict(range=[min_x - 0.5, max_x], zeroline=True, zerolinecolor="#94a3b8"),
        yaxis=dict(range=[min_y - 0.5, max_y], zeroline=True, zerolinecolor="#94a3b8"),
        template="plotly_white",
        height=480,
        legend=dict(orientation="h", yanchor="bottom", y=-0.32, xanchor="center", x=0.5),
    )
    return fig
