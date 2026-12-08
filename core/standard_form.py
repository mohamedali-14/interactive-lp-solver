"""Standard form conversion for LP problems (slack, surplus, artificial, unrestricted vars)."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from core.problem import (
    Constraint,
    ConstraintOperator,
    LPProblem,
    ObjectiveSense,
)
from utils.fractions import format_fraction


@dataclass
class StandardFormData:
    """Result of converting an LPProblem into standard equality form Ax = b, x >= 0."""

    var_names: list[str]
    objective_coeffs: list[Fraction]  # Maximize Z' = objective_sign * Z = c^T x + obj_constant
    objective_constant: Fraction
    objective_sign: int  # +1 for Maximize, -1 for Minimize
    constraint_matrix: list[list[Fraction]]
    rhs: list[Fraction]
    basic_vars: list[str | None]
    slack_vars: list[str]
    surplus_vars: list[str]
    artificial_vars: list[str]
    unrestricted_map: dict[str, tuple[str, str]]  # orig -> (orig_plus, orig_minus)
    description_lines: list[str]

    def to_text(self) -> str:
        return "\n".join(self.description_lines)


def _fresh_name(prefix: str, existing: set[str], counter_start: int = 1) -> str:
    idx = counter_start
    while f"{prefix}{idx}" in existing:
        idx += 1
    name = f"{prefix}{idx}"
    existing.add(name)
    return name


def _format_linear_terms(coeffs: dict[str, Fraction], ordered_vars: list[str]) -> str:
    parts: list[str] = []
    for v in ordered_vars:
        c = coeffs.get(v, Fraction(0))
        if c == 0:
            continue
        abs_c = abs(c)
        c_str = "" if abs_c == 1 else format_fraction(abs_c)
        if not parts:
            sign = "-" if c < 0 else ""
            parts.append(f"{sign}{c_str}{v}")
        else:
            sign = " - " if c < 0 else " + "
            parts.append(f"{sign}{c_str}{v}")
    return "".join(parts) if parts else "0"


def to_standard_form(
    problem: LPProblem,
    allow_negative_rhs_le: bool = False,
    add_artificials: bool = True,
) -> StandardFormData:
    """Convert an LPProblem to standard form Ax = b, x >= 0.

    Args:
        problem: Parsed LPProblem with linear objective.
        allow_negative_rhs_le: If True (used for Dual Simplex), <= constraints with negative RHS
            are kept as-is with a slack variable (giving negative RHS in the initial tableau)
            and >= constraints with positive RHS are multiplied by -1 to become <= with negative RHS.
        add_artificials: If True, add artificial variables where no natural basic variable exists.
    """
    if problem.objective is None:
        raise ValueError("Standard form conversion requires a linear objective.")

    used_names: set[str] = set(problem.variable_names)
    expanded_vars: list[str] = []
    unrestricted_map: dict[str, tuple[str, str]] = {}
    notes: list[str] = []

    # 1. Expand unrestricted variables x = x+ - x-
    for vname, spec in problem.variables.items():
        if spec.non_negative:
            expanded_vars.append(vname)
        else:
            v_plus = f"{vname}_plus"
            v_minus = f"{vname}_minus"
            while v_plus in used_names:
                v_plus += "_"
            used_names.add(v_plus)
            while v_minus in used_names:
                v_minus += "_"
            used_names.add(v_minus)
            unrestricted_map[vname] = (v_plus, v_minus)
            expanded_vars.extend([v_plus, v_minus])
            notes.append(f"Unrestricted variable {vname} replaced by {v_plus} - {v_minus} ({v_plus}, {v_minus} >= 0).")

    def expand_coeffs(raw: dict[str, Fraction]) -> dict[str, Fraction]:
        out: dict[str, Fraction] = {}
        for v, c in raw.items():
            if c == 0:
                continue
            if v in unrestricted_map:
                vp, vm = unrestricted_map[v]
                out[vp] = out.get(vp, Fraction(0)) + c
                out[vm] = out.get(vm, Fraction(0)) - c
            else:
                out[v] = out.get(v, Fraction(0)) + c
        return out

    # 2. Objective
    obj_sign = 1 if problem.sense == ObjectiveSense.MAXIMIZE else -1
    raw_obj_coeffs = expand_coeffs(problem.objective.terms)
    obj_coeffs_map = {v: obj_sign * c for v, c in raw_obj_coeffs.items()}
    obj_constant = obj_sign * problem.objective.constant

    if obj_sign == -1:
        notes.append("Objective converted from Minimize Z to Maximize Z' = -Z.")

    # 3. Constraints
    slack_vars: list[str] = []
    surplus_vars: list[str] = []
    artificial_vars: list[str] = []
    row_dicts: list[dict[str, Fraction]] = []
    rhs_list: list[Fraction] = []
    basic_vars: list[str | None] = []

    slack_idx = 1
    surplus_idx = 1
    art_idx = 1

    for c_idx, constr in enumerate(problem.constraints, start=1):
        coeffs = expand_coeffs(constr.coefficients)
        op = constr.operator
        rhs = constr.rhs

        if allow_negative_rhs_le:
            # Dual Simplex mode: convert >= to <= by multiplying by -1
            if op == ConstraintOperator.GE:
                coeffs = {k: -v for k, v in coeffs.items()}
                rhs = -rhs
                op = ConstraintOperator.LE
                notes.append(f"Constraint {c_idx} (>=) multiplied by -1 to obtain <= form.")
        else:
            # Standard Primal / Two-Phase mode: ensure RHS >= 0
            if rhs < 0:
                coeffs = {k: -v for k, v in coeffs.items()}
                rhs = -rhs
                if op == ConstraintOperator.LE:
                    op = ConstraintOperator.GE
                elif op == ConstraintOperator.GE:
                    op = ConstraintOperator.LE
                notes.append(f"Constraint {c_idx} had negative RHS; multiplied by -1 (operator flipped to {op.value}).")

        if op == ConstraintOperator.LE:
            s_name = _fresh_name("s", used_names, slack_idx)
            slack_idx += 1
            slack_vars.append(s_name)
            coeffs[s_name] = Fraction(1)
            basic_vars.append(s_name)
            notes.append(f"Constraint {c_idx} (<=): added slack variable {s_name} >= 0.")
        elif op == ConstraintOperator.GE:
            e_name = _fresh_name("e", used_names, surplus_idx)
            surplus_idx += 1
            surplus_vars.append(e_name)
            coeffs[e_name] = Fraction(-1)
            notes.append(f"Constraint {c_idx} (>=): subtracted surplus variable {e_name} >= 0.")
            if add_artificials:
                a_name = _fresh_name("a", used_names, art_idx)
                art_idx += 1
                artificial_vars.append(a_name)
                coeffs[a_name] = Fraction(1)
                basic_vars.append(a_name)
                notes.append(f"Constraint {c_idx} (>=): added artificial variable {a_name} >= 0.")
            else:
                basic_vars.append(None)
        else:  # EQ
            if add_artificials:
                a_name = _fresh_name("a", used_names, art_idx)
                art_idx += 1
                artificial_vars.append(a_name)
                coeffs[a_name] = Fraction(1)
                basic_vars.append(a_name)
                notes.append(f"Constraint {c_idx} (=): added artificial variable {a_name} >= 0.")
            else:
                basic_vars.append(None)

        row_dicts.append(coeffs)
        rhs_list.append(rhs)

    all_vars = expanded_vars + slack_vars + surplus_vars + artificial_vars
    matrix = [[row.get(v, Fraction(0)) for v in all_vars] for row in row_dicts]
    obj_coeffs = [obj_coeffs_map.get(v, Fraction(0)) for v in all_vars]

    # Build human-readable standard form text
    obj_str = _format_linear_terms(obj_coeffs_map, all_vars)
    if obj_constant != 0:
        sign = " + " if obj_constant > 0 else " - "
        obj_str += f"{sign}{format_fraction(abs(obj_constant))}"
    header = "Maximize Z' = " + obj_str if obj_sign == -1 else "Maximize Z = " + obj_str
    constr_lines = [
        f"  {_format_linear_terms(r_dict, all_vars)} = {format_fraction(r_val)}"
        for r_dict, r_val in zip(row_dicts, rhs_list)
    ]
    nonneg_line = f"  {', '.join(all_vars)} >= 0"
    full_lines = [header, "Subject to:", *constr_lines, nonneg_line]
    if notes:
        full_lines.append("")
        full_lines.append("Conversion Steps:")
        full_lines.extend(f"  - {n}" for n in notes)

    return StandardFormData(
        var_names=all_vars,
        objective_coeffs=obj_coeffs,
        objective_constant=obj_constant,
        objective_sign=obj_sign,
        constraint_matrix=matrix,
        rhs=rhs_list,
        basic_vars=basic_vars,
        slack_vars=slack_vars,
        surplus_vars=surplus_vars,
        artificial_vars=artificial_vars,
        unrestricted_map=unrestricted_map,
        description_lines=full_lines,
    )
