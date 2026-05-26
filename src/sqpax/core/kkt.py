"""KKT residual computation for SQP with bound multipliers.

For the NLP
    min  f(x)
    s.t. c(x) = 0          (equality only; inequalities pre-lifted via slacks)
         x_L ≤ x ≤ x_U     (variable bounds)

the plus-convention KKT conditions (consistent with the rest of sqpax) are:

    Stationarity:     g(x) + J(x)ᵀ λ − z_L + z_U = 0
    Primal eq:        c(x) = 0
    Primal bound:     x_L ≤ x ≤ x_U
    Dual:             z_L ≥ 0,  z_U ≥ 0
    Complementarity:  z_L ⊙ (x − x_L) = 0,  z_U ⊙ (x_U − x) = 0

This module computes a 3-tuple of residuals (r_stat, r_prim, r_compl) with
the Ipopt-style scaling factors s_d, s_c (Wächter–Biegler 2006 §3.1) so that
the residuals are *relative* when the multipliers are large.

Bound multipliers can be:
  • Provided by the QP solver (e.g., OSQP exposes them in y_all[m_eq:])
  • Reconstructed post-hoc from the active set when not available
    (PDHCG / dense-KKT fall into this case).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class KKTResidual:
    r_stat: float          # ‖∇L‖_∞ / s_d   (scaled stationarity)
    r_prim: float          # ‖c‖_∞          (constraint violation, unscaled)
    r_compl: float         # ‖z_L⊙(x−x_L); z_U⊙(x_U−x)‖_∞ / s_c   (scaled compl.)
    # Raw (unscaled) quantities for debugging
    r_stat_raw: float
    r_compl_raw: float
    s_d: float
    s_c: float
    # Multiplier infos
    n_active_lower: int
    n_active_upper: int
    n_free: int

    def max(self) -> float:
        """The single-number KKT measure used to decide convergence."""
        return max(self.r_stat, self.r_prim, self.r_compl)


def reconstruct_bound_multipliers(
    grad_L_full: np.ndarray,     # = g + Jᵀ λ   (without bound terms)
    x: np.ndarray,
    x_lb: Optional[np.ndarray],
    x_ub: Optional[np.ndarray],
    active_eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate (z_L, z_U) from the active set at x.

    Idea: at the optimum the stationarity condition says
        g + Jᵀλ = z_L − z_U
    With z_L, z_U ≥ 0 and complementarity, only one of them is non-zero per
    index. Splitting (g + Jᵀλ) by sign on the active set gives the standard
    "shadow price" reconstruction:

        active lower  (x_i ≈ x_L_i):  z_L_i = max(0, (g+Jᵀλ)_i),  z_U_i = 0
        active upper  (x_i ≈ x_U_i):  z_U_i = max(0, -(g+Jᵀλ)_i), z_L_i = 0
        free                       :  z_L_i = z_U_i = 0

    The 'free' case assumes the gradient itself should vanish there (a true
    KKT condition); the residual at free vars contributes to r_stat directly.
    """
    n = len(x)
    z_L = np.zeros(n, dtype=np.float64)
    z_U = np.zeros(n, dtype=np.float64)
    if x_lb is None and x_ub is None:
        return z_L, z_U

    lb = x_lb if x_lb is not None else np.full(n, -np.inf)
    ub = x_ub if x_ub is not None else np.full(n,  np.inf)

    at_lower = (x - lb) <= active_eps
    at_upper = (ub - x) <= active_eps

    # If both (degenerate), we treat as free (no multiplier helps).
    pure_lower = at_lower & ~at_upper
    pure_upper = at_upper & ~at_lower

    z_L[pure_lower] = np.maximum(0.0, grad_L_full[pure_lower])
    z_U[pure_upper] = np.maximum(0.0, -grad_L_full[pure_upper])
    return z_L, z_U


def compute_optimality_scaling(
    lambda_eq: np.ndarray,
    z_L: np.ndarray,
    z_U: np.ndarray,
    s_max: float = 100.0,
) -> Tuple[float, float]:
    """Wächter–Biegler scaling factors (s_d, s_c).

    s_d divides the stationarity residual; s_c divides complementarity.
    Both are ≥ 1; they grow when multipliers are large (so the residuals
    are reported in *relative* units).
    """
    n_bound = len(z_L) + len(z_U)
    n_mult = len(lambda_eq) + n_bound

    if n_bound == 0:
        s_c = 1.0
    else:
        avg_z = (np.sum(np.abs(z_L)) + np.sum(np.abs(z_U))) / n_bound
        s_c = max(s_max, avg_z) / s_max

    if n_mult == 0:
        s_d = 1.0
    else:
        avg = (np.sum(np.abs(lambda_eq))
               + np.sum(np.abs(z_L)) + np.sum(np.abs(z_U))) / n_mult
        s_d = max(s_max, avg) / s_max

    return s_d, s_c


def compute_kkt_residual(
    x: np.ndarray,
    g: np.ndarray,                  # ∇f(x)
    J_T_lambda: np.ndarray,         # Jᵀ λ (precomputed)
    lambda_eq: np.ndarray,
    z_L: Optional[np.ndarray],      # if None, reconstructed from active set
    z_U: Optional[np.ndarray],
    c: np.ndarray,
    x_lb: Optional[np.ndarray],
    x_ub: Optional[np.ndarray],
    s_max: float = 100.0,
    active_eps: float = 1e-6,
    perturb: float = 0.0,           # ε in "ε-perturbed" complementarity
) -> KKTResidual:
    """Full Ipopt-style KKT residual triple.

    Parameters
    ----------
    x, g, J_T_lambda, lambda_eq, c : ndarray
        Current iterate quantities. J_T_lambda = Jᵀ·λ_eq (we don't take J
        directly so the caller can use a sparse op cheaply).
    z_L, z_U : ndarray, optional
        Bound multipliers. If None → reconstructed from active set.
    x_lb, x_ub : ndarray, optional
        Variable bounds. None → treated as ±∞.
    s_max : float
        Wächter–Biegler scaling cap (typical 100).
    active_eps : float
        Tolerance for "x_i hits its bound" detection (used for reconstruction).
    perturb : float
        ε in the perturbed complementarity test: we use |z⊙(x−lb) − ε|
        instead of |z⊙(x−lb)|. Useful when the QP solver returns slightly
        non-vanishing slack-multiplier products (typical of first-order QP
        backends at ~1e-6 tolerance).
    """
    grad_L_no_bounds = g + J_T_lambda

    if z_L is None or z_U is None:
        z_L, z_U = reconstruct_bound_multipliers(
            grad_L_no_bounds, x, x_lb, x_ub, active_eps=active_eps,
        )

    # Full stationarity: ∇f + Jᵀλ − z_L + z_U
    grad_L = grad_L_no_bounds - z_L + z_U
    r_stat_raw = float(np.linalg.norm(grad_L, np.inf)) if len(grad_L) else 0.0

    # Primal feasibility on equalities (bounds are kept feasible by projection)
    r_prim = float(np.linalg.norm(c, np.inf)) if len(c) else 0.0

    # Complementarity (ε-perturbed)
    if x_lb is None and x_ub is None:
        r_compl_raw = 0.0
    else:
        lb = x_lb if x_lb is not None else np.full_like(x, -np.inf)
        ub = x_ub if x_ub is not None else np.full_like(x,  np.inf)
        # For non-finite bounds the slack term is irrelevant (z must be 0 there).
        slack_L = np.where(np.isfinite(lb), x - lb, 0.0)
        slack_U = np.where(np.isfinite(ub), ub - x, 0.0)
        compl_L = z_L * slack_L
        compl_U = z_U * slack_U
        if perturb > 0:
            compl_L = np.abs(compl_L - perturb)
            compl_U = np.abs(compl_U - perturb)
        else:
            compl_L = np.abs(compl_L)
            compl_U = np.abs(compl_U)
        r_compl_raw = float(max(
            compl_L.max() if compl_L.size else 0.0,
            compl_U.max() if compl_U.size else 0.0,
        ))

    s_d, s_c = compute_optimality_scaling(lambda_eq, z_L, z_U, s_max=s_max)

    # Active set diagnostics
    if x_lb is not None:
        n_lo = int(np.sum((x - x_lb) <= active_eps))
    else:
        n_lo = 0
    if x_ub is not None:
        n_up = int(np.sum((x_ub - x) <= active_eps))
    else:
        n_up = 0
    n_free = len(x) - n_lo - n_up

    return KKTResidual(
        r_stat=r_stat_raw / s_d,
        r_prim=r_prim,
        r_compl=r_compl_raw / s_c,
        r_stat_raw=r_stat_raw,
        r_compl_raw=r_compl_raw,
        s_d=s_d, s_c=s_c,
        n_active_lower=n_lo, n_active_upper=n_up, n_free=n_free,
    )
