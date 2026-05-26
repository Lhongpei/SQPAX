"""Filter line search with second-order correction (SOC) for SQP.

Simplified Wächter–Biegler 2006 algorithm, adapted for SQP (no barrier μ).

Acceptance modes per trial point
--------------------------------
**f-type step** (switching condition fires): the predicted descent on the
objective dominates the constraint-violation term. Then Armijo on φ alone is
enough; we do *not* add the rejected point to the filter.

**h-type step** (switching does not fire): we cannot guarantee objective
progress, so we require the trial point to be acceptable to the filter,
and we add the *current* (θ, φ) to the filter (so the next iteration
cannot drift back).

SOC
---
On the first rejection at α = 1, optionally try a second-order correction:
solve  J(x_k) · d_soc ≈ −c(x_k + d_k)  (LS), set d_trial := d_k + d_soc,
re-evaluate at α = 1. At most one SOC per outer iteration.

References
----------
Wächter, A., Biegler, L.T. (2006). §3.3 (acceptance) + §3.5 (SOC).
Maratos, N. (1978). Exact penalty function algorithms for finite-dimensional
    and control optimization problems. PhD thesis, Imperial College.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsmr

from .filter import Filter


# ------------------------------------------------------------------
# Result container
# ------------------------------------------------------------------
@dataclass
class LineSearchResult:
    alpha: float            # step length taken
    x_new: np.ndarray
    f_new: float
    c_new: np.ndarray
    theta_new: float        # ||c||_1
    phi_new: float          # f
    was_f_type: bool        # True if switching condition fired
    soc_used: bool          # True if SOC produced the accepted step
    n_backtracks: int       # how many α reductions
    status: str             # 'accepted' | 'failed'


# ------------------------------------------------------------------
# SOC helper
# ------------------------------------------------------------------
def lsmr_soc(J_k, c_trial, atol: float = 1e-8, max_iter: int = 200) -> np.ndarray:
    """Compute SOC step: d_soc = argmin ||d|| s.t. J · d = −c_trial (LS).

    Equivalent to d_soc = J⁺ · (−c_trial) where J⁺ is the Moore-Penrose
    pseudoinverse. We use LSMR which handles arbitrary sparse A.

    Returns
    -------
    d_soc : ndarray (n,)
        NaN entries are sanitized to zero (rare; happens when J is rank-0).
    """
    if sp.issparse(J_k):
        J = J_k.tocsr()
    else:
        J = sp.csr_matrix(np.asarray(J_k))
    rhs = -np.asarray(c_trial, dtype=np.float64)
    res = lsmr(J, rhs, atol=atol, btol=atol, maxiter=max_iter)
    d_soc = np.asarray(res[0], dtype=np.float64)
    if not np.all(np.isfinite(d_soc)):
        d_soc = np.nan_to_num(d_soc, nan=0.0, posinf=0.0, neginf=0.0)
    return d_soc


# ------------------------------------------------------------------
# Main line search
# ------------------------------------------------------------------
class FilterLineSearch:
    """Wächter–Biegler filter line search with optional SOC."""

    def __init__(
        self,
        # Filter margins
        gamma_theta: float = 1e-5,
        gamma_phi: float = 1e-5,
        # Switching condition exponents
        s_phi: float = 2.3,
        s_theta: float = 1.1,
        delta: float = 1.0,
        # Armijo for f-type step
        eta_phi: float = 1e-4,
        # Backtracking
        backtrack_factor: float = 0.5,
        max_backtracks: int = 30,
        alpha_min: float = 1e-12,
        # SOC
        use_soc: bool = True,
        # Filter seed
        theta_max_factor: float = 1e4,
    ):
        self.gamma_theta = gamma_theta
        self.gamma_phi = gamma_phi
        self.s_phi = s_phi
        self.s_theta = s_theta
        self.delta = delta
        self.eta_phi = eta_phi
        self.backtrack_factor = backtrack_factor
        self.max_backtracks = max_backtracks
        self.alpha_min = alpha_min
        self.use_soc = use_soc
        self.theta_max_factor = theta_max_factor

        self.filter: Optional[Filter] = None
        # Per-search diagnostics
        self.last_soc_used = False
        self.last_was_f_type = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def reset(self, theta_0: float) -> None:
        """Re-initialize filter at the start of a new SQP solve.

        theta_0 = ‖c(x_0)‖_1 sets the upper bound for the filter (auto-rejects
        anything wildly worse than the initial point).
        """
        theta_max = max(self.theta_max_factor * theta_0, 1.0)
        self.filter = Filter(self.gamma_theta, self.gamma_phi, theta_max)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _switching(self, grad_phi_d: float, theta: float) -> bool:
        """Switching condition: predicted φ-descent dominates θ.

        Fires iff   ∇φ·d < 0  and  (−∇φ·d)^{s_φ} > δ · θ^{s_θ}.
        """
        if grad_phi_d >= 0.0:
            return False
        lhs = (-grad_phi_d) ** self.s_phi
        rhs = self.delta * (theta ** self.s_theta) if theta > 0 else 0.0
        return lhs > rhs

    def _armijo_ok(self, phi_t: float, phi_0: float, alpha: float,
                   grad_phi_d: float) -> bool:
        return phi_t <= phi_0 + self.eta_phi * alpha * grad_phi_d

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def search(
        self,
        x_k: np.ndarray,
        d_k: np.ndarray,
        f_k: float,
        c_k: np.ndarray,
        g_k: np.ndarray,
        J_k,                        # sparse or dense (m, n)
        eval_obj: Callable[[np.ndarray], float],
        eval_cstr: Callable[[np.ndarray], np.ndarray],
    ) -> LineSearchResult:
        """Backtrack from α=1 with filter/Armijo acceptance and optional SOC.

        Parameters
        ----------
        x_k, d_k : ndarray
            Current iterate and search direction.
        f_k : float
            Objective value at x_k.
        c_k : ndarray (m,)
            Constraint value at x_k.
        g_k : ndarray (n,)
            Gradient of f at x_k (used for switching condition).
        J_k : sparse or dense (m, n)
            Constraint Jacobian at x_k (used for SOC).
        eval_obj, eval_cstr : callable
            x ↦ f(x), x ↦ c(x).
        """
        if self.filter is None:
            self.reset(float(np.linalg.norm(c_k, 1)))

        theta_0 = float(np.linalg.norm(c_k, 1))
        phi_0 = float(f_k)
        grad_phi_d = float(g_k @ d_k)

        # SOC: at most one per outer iteration
        d_trial = np.asarray(d_k, dtype=np.float64).copy()
        soc_attempted = False
        self.last_soc_used = False

        alpha = 1.0

        for backtrack in range(self.max_backtracks):
            x_trial = x_k + alpha * d_trial
            f_trial = float(eval_obj(x_trial))
            c_trial = np.asarray(eval_cstr(x_trial), dtype=np.float64)
            theta_t = float(np.linalg.norm(c_trial, 1))
            phi_t = f_trial

            switch_fires = self._switching(grad_phi_d, theta_0)

            if switch_fires:
                # f-type step: Armijo on φ alone. The standard W-B algorithm
                # accepts on φ-Armijo only; we tried adding a θ envelope cap
                # to help HS013-style degeneracy (cubic-flat Jacobian → QP
                # jumps far off the manifold) but the cap breaks problems
                # that start feasible (θ_0 = 0). HS013 is a known hard
                # degeneracy benchmark; left as future work (proper fix
                # needs trust-region SQP or Jacobian-regularized QP).
                if self._armijo_ok(phi_t, phi_0, alpha, grad_phi_d):
                    self.last_was_f_type = True
                    return LineSearchResult(
                        alpha=alpha, x_new=x_trial, f_new=f_trial,
                        c_new=c_trial, theta_new=theta_t, phi_new=phi_t,
                        was_f_type=True, soc_used=self.last_soc_used,
                        n_backtracks=backtrack, status='accepted',
                    )
            else:
                # h-type step: filter acceptance
                if self.filter.is_acceptable(theta_t, phi_t):
                    # Add OLD point (θ_0, φ_0) to filter — current iterate
                    # cannot be revisited.
                    self.filter.add(theta_0, phi_0)
                    self.last_was_f_type = False
                    return LineSearchResult(
                        alpha=alpha, x_new=x_trial, f_new=f_trial,
                        c_new=c_trial, theta_new=theta_t, phi_new=phi_t,
                        was_f_type=False, soc_used=self.last_soc_used,
                        n_backtracks=backtrack, status='accepted',
                    )

            # ---- Rejected at this α ----

            # First rejection at α=1: try SOC once, retry at α=1.
            if (self.use_soc and (not soc_attempted) and alpha == 1.0):
                soc_attempted = True
                try:
                    d_soc = lsmr_soc(J_k, c_trial)
                    if np.linalg.norm(d_soc) > 0 and np.all(np.isfinite(d_soc)):
                        d_trial = np.asarray(d_k, dtype=np.float64) + d_soc
                        self.last_soc_used = True
                        # Don't backtrack — re-evaluate at α=1 with corrected step.
                        continue
                except Exception:
                    pass  # SOC failed; fall through to backtrack

            # Backtrack
            alpha *= self.backtrack_factor
            if alpha < self.alpha_min:
                break
            # If SOC was tried and we are now backtracking, revert to plain d_k
            if soc_attempted and self.last_soc_used:
                d_trial = np.asarray(d_k, dtype=np.float64)
                self.last_soc_used = False

        # All trials rejected.
        return LineSearchResult(
            alpha=alpha, x_new=x_k, f_new=f_k, c_new=c_k,
            theta_new=theta_0, phi_new=phi_0,
            was_f_type=False, soc_used=False,
            n_backtracks=self.max_backtracks, status='failed',
        )
