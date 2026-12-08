"""Curated mathematical example problems covering all five supported algorithms."""

from __future__ import annotations

from dataclasses import dataclass

from core.validation import (
    ALGORITHM_CUTTING_PLANE,
    ALGORITHM_DUAL_SIMPLEX,
    ALGORITHM_FLP,
    ALGORITHM_SIMPLEX,
    ALGORITHM_TWO_PHASE,
)


@dataclass(frozen=True)
class SampleProblem:
    title: str
    recommended_algorithm: str
    description: str
    text: str


SAMPLE_PROBLEMS: list[SampleProblem] = [
    SampleProblem(
        title="Standard Maximization (Simplex)",
        recommended_algorithm=ALGORITHM_SIMPLEX,
        description="Classic 2-variable maximization LP with <= constraints.",
        text="""# Classic 2-Variable Linear Program
Maximize Z = 3x1 + 5x2

Subject to:
x1 + x2 <= 4
2x1 + x2 <= 6
3x1 + 2x2 <= 18

x1, x2 >= 0""",
    ),
    SampleProblem(
        title="Minimization with >= Constraints (Dual Simplex)",
        recommended_algorithm=ALGORITHM_DUAL_SIMPLEX,
        description="Initially dual-feasible minimization problem solved via Dual Simplex.",
        text="""# Dual Simplex Example
Minimize Z = 2x1 + 3x2

Subject to:
x1 + x2 >= 4
2x1 + x2 >= 6

x1, x2 >= 0""",
    ),
    SampleProblem(
        title="Mixed Constraints (=, >=, <=) (Two-Phase)",
        recommended_algorithm=ALGORITHM_TWO_PHASE,
        description="Requires artificial variables in Phase I before optimizing Z in Phase II.",
        text="""# Two-Phase Simplex Example
Minimize Z = 4x1 + x2

Subject to:
3x1 + x2 = 3
4x1 + 3x2 >= 6
x1 + 2x2 <= 4

x1, x2 >= 0""",
    ),
    SampleProblem(
        title="Fractional Linear Program (Charnes-Cooper)",
        recommended_algorithm=ALGORITHM_FLP,
        description="Ratio of two linear functions solved via Charnes-Cooper transformation.",
        text="""# Fractional Linear Programming Example
Maximize Z = (2x1 + 3x2 + 1) / (x1 + 2x2 + 4)

Subject to:
x1 + x2 <= 10

x1, x2 >= 0""",
    ),
    SampleProblem(
        title="Pure Integer Program (Cutting Plane)",
        recommended_algorithm=ALGORITHM_CUTTING_PLANE,
        description="Integer LP solved with Gomory Fractional Cuts and Dual Simplex.",
        text="""# Gomory Cutting Plane Example
Maximize Z = 5x1 + 4x2

Subject to:
x1 + x2 <= 5
10x1 + 6x2 <= 45

x1, x2 >= 0, integer""",
    ),
    SampleProblem(
        title="Multiple Optimal Solutions",
        recommended_algorithm=ALGORITHM_SIMPLEX,
        description="Objective parallel to a binding constraint edge, yielding infinitely many optima.",
        text="""# Multiple Optimal Solutions
Maximize Z = 2x1 + 4x2

Subject to:
x1 + 2x2 <= 8
x1 <= 4

x1, x2 >= 0""",
    ),
    SampleProblem(
        title="Unbounded Problem",
        recommended_algorithm=ALGORITHM_SIMPLEX,
        description="Demonstrates unboundedness detection when no leaving variable exists.",
        text="""# Unbounded LP
Maximize Z = 2x1 + x2

Subject to:
x1 - x2 <= 10
2x1 - x2 <= 40

x1, x2 >= 0""",
    ),
    SampleProblem(
        title="Infeasible Problem",
        recommended_algorithm=ALGORITHM_TWO_PHASE,
        description="Contradictory constraints detected in Phase I (W > 0).",
        text="""# Infeasible LP
Maximize Z = x1 + 2x2

Subject to:
x1 + x2 <= 2
x1 + x2 >= 5

x1, x2 >= 0""",
    ),
]
