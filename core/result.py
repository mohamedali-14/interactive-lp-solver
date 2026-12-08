"""Solver result, tableau snapshot, and iteration history models."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
import pandas as pd

from utils.fractions import format_fraction


class SolverStatus(str, Enum):
    OPTIMAL = "Optimal"
    MULTIPLE_OPTIMAL = "Multiple Optimal Solutions"
    INFEASIBLE = "Infeasible"
    UNBOUNDED = "Unbounded"
    ITERATION_LIMIT = "Iteration Limit Reached"
    NUMERICAL_ERROR = "Numerical Error"
    UNSUPPORTED = "Unsupported Problem"
    INVALID_INPUT = "Invalid Input"


@dataclass
class TableauSnapshot:
    """Immutable snapshot of a Simplex tableau at a single iteration."""

    row_labels: list[str]
    col_labels: list[str]
    matrix: list[list[Fraction]]
    basic_vars: list[str]
    objective_row_index: int

    def to_dataframe(self, as_float: bool = False) -> pd.DataFrame:
        """Convert tableau to a Pandas DataFrame for display."""
        if as_float:
            data = [[round(float(cell), 6) for cell in row] for row in self.matrix]
        else:
            data = [[format_fraction(cell) for cell in row] for row in self.matrix]
        return pd.DataFrame(data, index=self.row_labels, columns=self.col_labels)


@dataclass
class RatioInfo:
    """Ratio test entry for a single row."""

    basic_var: str
    row_index: int
    rhs: Fraction | None
    pivot_col_val: Fraction | None
    ratio: Fraction | None
    note: str = ""


@dataclass
class IterationStep:
    """Detailed record of a single solver iteration."""

    iteration: int
    phase: str
    title: str
    tableau: TableauSnapshot | None = None
    entering_var: str | None = None
    leaving_var: str | None = None
    pivot_row: int | None = None
    pivot_col: int | None = None
    pivot_element: Fraction | None = None
    ratios: list[RatioInfo] = field(default_factory=list)
    objective_value: Fraction | None = None
    explanation: str = ""
    latex_notes: list[str] = field(default_factory=list)


@dataclass
class SolverResult:
    """Consistent result object returned by every LP Solver algorithm."""

    algorithm: str
    status: SolverStatus
    optimal_value: Fraction | None = None
    variable_values: dict[str, Fraction] = field(default_factory=dict)
    iterations: int = 0
    initial_tableau: TableauSnapshot | None = None
    history: list[IterationStep] = field(default_factory=list)
    final_tableau: TableauSnapshot | None = None
    explanations: list[str] = field(default_factory=list)
    standard_form_text: str = ""
    error_message: str | None = None
    execution_time_ms: float = 0.0
    alternative_optima_vars: list[str] = field(default_factory=list)

    @property
    def is_optimal(self) -> bool:
        return self.status in (SolverStatus.OPTIMAL, SolverStatus.MULTIPLE_OPTIMAL)
