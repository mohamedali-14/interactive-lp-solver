"""Exact Gauss-Jordan pivot operations and primal/dual ratio tests."""

from __future__ import annotations

from fractions import Fraction

from core.result import RatioInfo
from core.tableau import SimplexTableau


def pivot_tableau(tableau: SimplexTableau, pivot_row: int, pivot_col: int) -> Fraction:
    """Perform an exact Gauss-Jordan pivot on (pivot_row, pivot_col) in place.

    Returns the pivot element prior to normalization.
    """
    if not (0 <= pivot_row < tableau.num_constraints):
        raise IndexError(f"Invalid pivot_row {pivot_row}")
    if not (0 <= pivot_col < tableau.num_vars):
        raise IndexError(f"Invalid pivot_col {pivot_col}")

    pivot_val = tableau.matrix[pivot_row][pivot_col]
    if pivot_val == 0:
        raise ZeroDivisionError("Pivot element cannot be zero.")

    num_cols = tableau.num_vars + 1
    # Normalize pivot row
    tableau.matrix[pivot_row] = [
        tableau.matrix[pivot_row][c] / pivot_val for c in range(num_cols)
    ]

    # Eliminate pivot column in all other rows (including objective row)
    for r in range(len(tableau.matrix)):
        if r == pivot_row:
            continue
        factor = tableau.matrix[r][pivot_col]
        if factor != 0:
            tableau.matrix[r] = [
                tableau.matrix[r][c] - factor * tableau.matrix[pivot_row][c]
                for c in range(num_cols)
            ]

    # Update basic variable for the pivot row
    tableau.basic_vars[pivot_row] = tableau.var_names[pivot_col]
    return pivot_val


def select_entering_primal(
    tableau: SimplexTableau, use_blands_rule: bool = False
) -> int | None:
    """Select entering column for Primal Simplex (most negative reduced cost, or Bland's rule)."""
    obj = tableau.obj_row
    negative_cols = [c for c in range(tableau.num_vars) if obj[c] < 0]
    if not negative_cols:
        return None
    if use_blands_rule:
        return negative_cols[0]
    return min(negative_cols, key=lambda c: (obj[c], c))


def primal_ratio_test(
    tableau: SimplexTableau, pivot_col: int, use_blands_rule: bool = False
) -> tuple[int | None, list[RatioInfo]]:
    """Perform the Primal Simplex minimum ratio test on pivot_col."""
    ratios: list[RatioInfo] = []
    candidates: list[tuple[Fraction, int, int]] = []  # (ratio, var_index, row_index)

    var_index_map = {name: idx for idx, name in enumerate(tableau.var_names)}

    for r in range(tableau.num_constraints):
        bvar = tableau.basic_vars[r]
        rhs = tableau.matrix[r][tableau.rhs_col]
        a_ij = tableau.matrix[r][pivot_col]
        if a_ij > 0:
            ratio = rhs / a_ij
            ratios.append(
                RatioInfo(
                    basic_var=bvar,
                    row_index=r,
                    rhs=rhs,
                    pivot_col_val=a_ij,
                    ratio=ratio,
                    note="Valid positive denominator",
                )
            )
            bvar_idx = var_index_map.get(bvar, r)
            candidates.append((ratio, bvar_idx, r))
        else:
            note = "Denominator is zero" if a_ij == 0 else "Denominator is negative"
            ratios.append(
                RatioInfo(
                    basic_var=bvar,
                    row_index=r,
                    rhs=rhs,
                    pivot_col_val=a_ij,
                    ratio=None,
                    note=note,
                )
            )

    if not candidates:
        return None, ratios

    if use_blands_rule:
        best = min(candidates, key=lambda item: (item[0], item[1], item[2]))
    else:
        best = min(candidates, key=lambda item: (item[0], item[2]))
    return best[2], ratios


def select_leaving_dual(
    tableau: SimplexTableau, use_blands_rule: bool = False
) -> int | None:
    """Select leaving row for Dual Simplex (most negative RHS, or Bland's rule)."""
    neg_rows = [r for r in range(tableau.num_constraints) if tableau.matrix[r][tableau.rhs_col] < 0]
    if not neg_rows:
        return None
    if use_blands_rule:
        var_index_map = {name: idx for idx, name in enumerate(tableau.var_names)}
        return min(neg_rows, key=lambda r: (var_index_map.get(tableau.basic_vars[r], r), r))
    return min(neg_rows, key=lambda r: (tableau.matrix[r][tableau.rhs_col], r))


def dual_ratio_test(
    tableau: SimplexTableau, pivot_row: int, use_blands_rule: bool = False
) -> tuple[int | None, list[RatioInfo]]:
    """Perform the Dual Simplex ratio test on pivot_row: min |obj_row[j] / a[r,j]| for a[r,j] < 0."""
    ratios: list[RatioInfo] = []
    candidates: list[tuple[Fraction, int]] = []  # (ratio, col_index)

    for c in range(tableau.num_vars):
        a_rj = tableau.matrix[pivot_row][c]
        c_bar = tableau.obj_row[c]
        var_name = tableau.var_names[c]
        if a_rj < 0:
            ratio = c_bar / (-a_rj)
            ratios.append(
                RatioInfo(
                    basic_var=var_name,
                    row_index=c,
                    rhs=c_bar,
                    pivot_col_val=a_rj,
                    ratio=ratio,
                    note="Valid negative entry",
                )
            )
            candidates.append((ratio, c))
        else:
            note = "Entry is zero" if a_rj == 0 else "Entry is positive"
            ratios.append(
                RatioInfo(
                    basic_var=var_name,
                    row_index=c,
                    rhs=c_bar,
                    pivot_col_val=a_rj,
                    ratio=None,
                    note=note,
                )
            )

    if not candidates:
        return None, ratios

    best = min(candidates, key=lambda item: (item[0], item[1]))
    return best[1], ratios
