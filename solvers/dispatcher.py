"""Unified solver dispatch helper."""

from __future__ import annotations

from core.problem import LPProblem
from core.result import SolverResult, SolverStatus
from core.validation import (
    ALGORITHM_CUTTING_PLANE,
    ALGORITHM_DUAL_SIMPLEX,
    ALGORITHM_FLP,
    ALGORITHM_SIMPLEX,
    ALGORITHM_TWO_PHASE,
)
from solvers.cutting_plane import solve_cutting_plane
from solvers.dual_simplex import solve_dual_simplex
from solvers.fractional_lp import solve_fractional_lp
from solvers.simplex import solve_simplex
from solvers.two_phase import solve_two_phase

SOLVER_MAP = {
    ALGORITHM_SIMPLEX: solve_simplex,
    ALGORITHM_DUAL_SIMPLEX: solve_dual_simplex,
    ALGORITHM_TWO_PHASE: solve_two_phase,
    ALGORITHM_FLP: solve_fractional_lp,
    ALGORITHM_CUTTING_PLANE: solve_cutting_plane,
}


def run_solver(problem: LPProblem, algorithm: str) -> SolverResult:
    """Run the selected algorithm on a parsed LPProblem."""
    fn = SOLVER_MAP.get(algorithm)
    if fn is None:
        return SolverResult(
            algorithm=algorithm,
            status=SolverStatus.UNSUPPORTED,
            error_message=f"Unknown algorithm: {algorithm}",
        )
    return fn(problem)
