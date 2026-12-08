"""Export and copy-ready formatting helpers for SolverResult."""

from __future__ import annotations

import json

from core.problem import LPProblem
from core.result import SolverResult
from utils.fractions import format_fraction


def result_to_text_summary(problem: LPProblem, result: SolverResult) -> str:
    """Create a concise, copy-ready plain-text summary of the optimization result."""
    lines = [
        f"LP Solver Result — {result.algorithm}",
        f"Status: {result.status.value}",
        f"Problem Sense: {problem.sense.value}",
    ]
    if result.optimal_value is not None:
        lines.append(
            f"Optimal Objective Value (Z*): {format_fraction(result.optimal_value)} "
            f"({float(result.optimal_value):.6g})"
        )
    if result.variable_values:
        lines.append("Decision Variables:")
        for v, val in result.variable_values.items():
            lines.append(f"  {v} = {format_fraction(val)} ({float(val):.6g})")
    lines.append(f"Iterations: {result.iterations}")
    lines.append(f"Execution Time: {result.execution_time_ms:.2f} ms")
    if result.error_message:
        lines.append(f"Error: {result.error_message}")
    return "\n".join(lines)


def result_to_markdown_report(problem: LPProblem, result: SolverResult) -> str:
    """Create a full Markdown mathematical report suitable for download."""
    lines = [
        f"# LP Solver Report — {problem.name}",
        "",
        f"- **Algorithm:** {result.algorithm}",
        f"- **Status:** {result.status.value}",
        f"- **Iterations:** {result.iterations}",
        f"- **Execution Time:** {result.execution_time_ms:.2f} ms",
    ]
    if result.optimal_value is not None:
        lines.append(
            f"- **Optimal Objective Value ($Z^*$):** `{format_fraction(result.optimal_value)}` "
            f"(`{float(result.optimal_value):.6g}`)"
        )
    if result.error_message:
        lines.append(f"- **Error:** {result.error_message}")

    lines.extend(["", "## Original Problem", "```text", problem.raw_text.strip(), "```"])

    if result.standard_form_text:
        lines.extend(["", "## Standard Form", "```text", result.standard_form_text.strip(), "```"])

    if result.variable_values:
        lines.extend(["", "## Decision Variables", "| Variable | Exact Value | Decimal |", "|---|---|---|"])
        for v, val in result.variable_values.items():
            lines.append(f"| `{v}` | `{format_fraction(val)}` | `{float(val):.6g}` |")

    if result.history:
        lines.extend(["", "## Step-by-Step Solution"])
        for idx, step in enumerate(result.history, start=1):
            lines.append(f"### Step {idx}: {step.title} ({step.phase})")
            lines.append(step.explanation)
            lines.append("")

    return "\n".join(lines)


def result_to_json(problem: LPProblem, result: SolverResult) -> str:
    """Serialize problem and exact/decimal solver result to JSON."""
    payload = {
        "problem_name": problem.name,
        "sense": problem.sense.value,
        "algorithm": result.algorithm,
        "status": result.status.value,
        "optimal_value_exact": (
            format_fraction(result.optimal_value) if result.optimal_value is not None else None
        ),
        "optimal_value_decimal": (
            float(result.optimal_value) if result.optimal_value is not None else None
        ),
        "variables": {
            v: {"exact": format_fraction(val), "decimal": float(val)}
            for v, val in result.variable_values.items()
        },
        "iterations": result.iterations,
        "execution_time_ms": round(result.execution_time_ms, 3),
        "explanations": result.explanations,
        "error_message": result.error_message,
    }
    return json.dumps(payload, indent=2)
