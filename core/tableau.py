"""Exact Fraction-based Simplex Tableau representation."""

from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
from typing import Iterable

from core.result import TableauSnapshot
from utils.fractions import to_fraction


class SimplexTableau:
    """Mutable exact-arithmetic Simplex tableau.

    Convention (Maximization form):
      - Rows 0..m-1: constraint rows A x = b
      - Row m (last row): objective row [ -c_bar | z_0 ], representing Z - c^T x = z_0.
      - Optimal / Dual-feasible when all entries in row m (excluding RHS) are >= 0.
      - Primal-feasible when all entries in RHS column (rows 0..m-1) are >= 0.
    """

    def __init__(
        self,
        var_names: list[str],
        basic_vars: list[str],
        matrix: list[list[Fraction]],
        obj_label: str = "Z",
        objective_sign: int = 1,
    ) -> None:
        if not var_names:
            raise ValueError("Tableau must have at least one variable column.")
        expected_cols = len(var_names) + 1
        expected_rows = len(basic_vars) + 1
        if len(matrix) != expected_rows:
            raise ValueError(
                f"Matrix row count ({len(matrix)}) must equal len(basic_vars)+1 ({expected_rows})."
            )
        for idx, row in enumerate(matrix):
            if len(row) != expected_cols:
                raise ValueError(
                    f"Row {idx} has {len(row)} columns, expected {expected_cols}."
                )

        self.var_names: list[str] = list(var_names)
        self.basic_vars: list[str] = list(basic_vars)
        self.matrix: list[list[Fraction]] = [
            [to_fraction(cell) for cell in row] for row in matrix
        ]
        self.obj_label: str = obj_label
        # +1 if maximizing Z directly, -1 if maximizing -Z (original Minimize)
        self.objective_sign: int = objective_sign

    @property
    def num_constraints(self) -> int:
        return len(self.basic_vars)

    @property
    def num_vars(self) -> int:
        return len(self.var_names)

    @property
    def rhs_col(self) -> int:
        return self.num_vars

    @property
    def obj_row_index(self) -> int:
        return self.num_constraints

    @property
    def obj_row(self) -> list[Fraction]:
        return self.matrix[self.obj_row_index]

    @property
    def internal_objective_value(self) -> Fraction:
        return self.matrix[self.obj_row_index][self.rhs_col]

    @property
    def objective_value(self) -> Fraction:
        return self.internal_objective_value * self.objective_sign

    def rhs_values(self) -> list[Fraction]:
        return [self.matrix[r][self.rhs_col] for r in range(self.num_constraints)]

    def is_primal_feasible(self) -> bool:
        return all(self.matrix[r][self.rhs_col] >= 0 for r in range(self.num_constraints))

    def is_dual_feasible(self) -> bool:
        return all(self.obj_row[c] >= 0 for c in range(self.num_vars))

    def is_optimal(self) -> bool:
        return self.is_primal_feasible() and self.is_dual_feasible()

    def current_solution(self) -> dict[str, Fraction]:
        sol = {name: Fraction(0) for name in self.var_names}
        for r, bvar in enumerate(self.basic_vars):
            if bvar in sol:
                sol[bvar] = self.matrix[r][self.rhs_col]
        return sol

    def snapshot(self) -> TableauSnapshot:
        return TableauSnapshot(
            row_labels=list(self.basic_vars) + [self.obj_label],
            col_labels=list(self.var_names) + ["RHS"],
            matrix=deepcopy(self.matrix),
            basic_vars=list(self.basic_vars),
            objective_row_index=self.obj_row_index,
        )

    def clone(self) -> SimplexTableau:
        return SimplexTableau(
            var_names=list(self.var_names),
            basic_vars=list(self.basic_vars),
            matrix=deepcopy(self.matrix),
            obj_label=self.obj_label,
            objective_sign=self.objective_sign,
        )

    def add_gomory_cut_row(self, cut_coeffs: list[Fraction], cut_rhs: Fraction, slack_name: str) -> None:
        """Append a new constraint row (with a new slack variable) right above the objective row."""
        if len(cut_coeffs) != self.num_vars:
            raise ValueError("Cut coefficient length does not match variable count.")
        # Insert new slack column before RHS
        self.var_names.append(slack_name)
        for row in self.matrix:
            row.insert(self.num_vars - 1, Fraction(0))

        # Build new constraint row: [cut_coeffs..., 1 (for new slack), cut_rhs]
        new_row = [to_fraction(c) for c in cut_coeffs] + [Fraction(1), to_fraction(cut_rhs)]
        self.matrix.insert(self.obj_row_index, new_row)
        self.basic_vars.append(slack_name)

    def drop_columns(self, cols_to_drop: Iterable[str]) -> None:
        """Remove specified non-basic columns (e.g. artificial variables after Phase I)."""
        drop_set = set(cols_to_drop)
        keep_indices = [i for i, name in enumerate(self.var_names) if name not in drop_set]
        self.var_names = [self.var_names[i] for i in keep_indices]
        new_matrix: list[list[Fraction]] = []
        for row in self.matrix:
            new_row = [row[i] for i in keep_indices] + [row[-1]]
            new_matrix.append(new_row)
        self.matrix = new_matrix
