"""Feasibility restoration phase for SQP.

Triggered when the filter line search rejects every trial (status='failed'),
which typically means the current iterate is too infeasible for the filter
to accept any objective trade-off. The restoration phase abandons the
objective and minimizes constraint violation alone, until ‖c‖ drops below
a target. Then normal SQP resumes from the restored point.

Algorithm (simplified Wächter-Biegler §3.3 + classical restoration):

    Repeat for up to max_inner iterations:
      1. Evaluate c(x), J(x).
      2. Gauss-Newton direction:   d = lsmr(J, -c)            (LS solve)
      3. Project d onto bounds.
      4. Backtracking on θ = ‖c(x + α d)‖:
           accept smallest α with θ(x + αd) < (1 − γ_r α) θ(x).
      5. x ← x + α d.
      6. If θ < target_theta → success; return x.

Returns the restored x or None if the inner loop also fails.

References
----------
Wächter, A., Biegler, L.T. (2006). §3.3 (restoration role).
Fletcher, R., Leyffer, S. (2002). §3 (feasibility step in filterSQP).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsmr


@dataclass
class RestorationResult:
    success: bool
    x_new: np.ndarray
    theta_new: float
    n_inner: int
    message: str


class FeasibilityRestoration:
    """Gauss-Newton restoration on ‖c(x)‖₁."""

    def __init__(
        self,
        max_inner_iter: int = 50,
        target_theta_factor: float = 0.5,   # target θ ≤ factor · current θ
        target_theta_abs: float = 1e-3,     # OR θ ≤ abs (whichever is larger)
        # Partial-success threshold: if θ_final ≤ partial_factor · θ_0 we still
        # report success (SQP outer loop can use the improved iterate).
        partial_success_factor: float = 0.5,
        gamma_r: float = 1e-4,              # backtracking suff. decrease coeff
        backtrack_factor: float = 0.5,
        max_backtracks: int = 20,
        alpha_min: float = 1e-10,
        lsmr_atol: float = 1e-8,
        lsmr_max_iter: int = 200,
        # Levenberg-Marquardt damping for LSMR; small + relative to ‖J‖.
        # Handles rank-deficient / symmetric-degenerate Jacobians (e.g.,
        # equality constraints both proportional to (1,1,…,1) at origin).
        lm_damp_factor: float = 1e-6,
    ):
        self.max_inner_iter = max_inner_iter
        self.target_theta_factor = target_theta_factor
        self.target_theta_abs = target_theta_abs
        self.partial_success_factor = partial_success_factor
        self.gamma_r = gamma_r
        self.backtrack_factor = backtrack_factor
        self.max_backtracks = max_backtracks
        self.alpha_min = alpha_min
        self.lsmr_atol = lsmr_atol
        self.lsmr_max_iter = lsmr_max_iter
        self.lm_damp_factor = lm_damp_factor

    # ------------------------------------------------------------------
    def _clip_to_bounds(
        self,
        x: np.ndarray,
        x_lb: Optional[np.ndarray],
        x_ub: Optional[np.ndarray],
    ) -> np.ndarray:
        if x_lb is None and x_ub is None:
            return x
        lb = x_lb if x_lb is not None else np.full_like(x, -np.inf)
        ub = x_ub if x_ub is not None else np.full_like(x,  np.inf)
        return np.minimum(np.maximum(x, lb), ub)

    def _max_alpha_to_bounds(
        self,
        x: np.ndarray, d: np.ndarray,
        x_lb: Optional[np.ndarray], x_ub: Optional[np.ndarray],
    ) -> float:
        """Largest α ∈ (0, 1] such that x + α d stays inside bounds."""
        if x_lb is None and x_ub is None:
            return 1.0
        alpha = 1.0
        if x_lb is not None:
            mask_neg = d < 0
            if np.any(mask_neg):
                lim = (x_lb[mask_neg] - x[mask_neg]) / d[mask_neg]
                if lim.size > 0:
                    alpha = min(alpha, float(np.min(lim)))
        if x_ub is not None:
            mask_pos = d > 0
            if np.any(mask_pos):
                lim = (x_ub[mask_pos] - x[mask_pos]) / d[mask_pos]
                if lim.size > 0:
                    alpha = min(alpha, float(np.min(lim)))
        return max(alpha, 0.0)

    # ------------------------------------------------------------------
    def restore(
        self,
        x_k: np.ndarray,
        eval_cstr: Callable[[np.ndarray], np.ndarray],
        eval_jac: Callable[[np.ndarray], sp.spmatrix],
        x_lb: Optional[np.ndarray] = None,
        x_ub: Optional[np.ndarray] = None,
        current_theta: Optional[float] = None,
    ) -> RestorationResult:
        """Run feasibility restoration starting at x_k.

        Parameters
        ----------
        x_k : ndarray
            Starting point (typically the one where line search just failed).
        eval_cstr, eval_jac : callable
            x → c(x), x → J(x). J may return sparse or dense.
        x_lb, x_ub : ndarray, optional
            Bounds, used to clip steps + warm-start projection.
        current_theta : float, optional
            θ(x_k) if already known (saves one eval).
        """
        x = np.asarray(x_k, dtype=np.float64).copy()
        x = self._clip_to_bounds(x, x_lb, x_ub)

        c = np.asarray(eval_cstr(x), dtype=np.float64)
        # Use L2 norm internally for backtracking (matches Gauss-Newton's
        # natural Lyapunov function ½‖c‖²). Report L1 to caller for
        # consistency with the rest of sqpax.
        theta_l1 = float(np.linalg.norm(c, 1))
        theta_l2 = float(np.linalg.norm(c, 2))
        theta = theta_l1 if current_theta is None else current_theta
        theta_0 = theta
        target = max(self.target_theta_factor * theta_0, self.target_theta_abs)

        for inner in range(self.max_inner_iter):
            if theta <= target:
                return RestorationResult(
                    success=True, x_new=x, theta_new=theta,
                    n_inner=inner,
                    message=f"theta reached target ({theta:.2e} ≤ {target:.2e})",
                )

            # Gauss-Newton direction: solve J d = -c in least-squares sense
            J = eval_jac(x)
            J_op = J.tocsr() if sp.issparse(J) else sp.csr_matrix(np.asarray(J))
            # Levenberg-Marquardt damping: scaled relative to ‖J‖_F so the
            # regularization is meaningful regardless of problem scaling.
            try:
                jf = sp.linalg.norm(J_op) if hasattr(sp.linalg, 'norm') else 0.0
            except Exception:
                jf = 0.0
            damp = self.lm_damp_factor * max(jf, 1.0)
            try:
                lsmr_res = lsmr(J_op, -c, damp=damp,
                                atol=self.lsmr_atol, btol=self.lsmr_atol,
                                maxiter=self.lsmr_max_iter)
                d = np.asarray(lsmr_res[0], dtype=np.float64)
            except Exception as e:
                return RestorationResult(
                    success=False, x_new=x, theta_new=theta, n_inner=inner,
                    message=f"lsmr failed: {e}",
                )

            if not np.all(np.isfinite(d)) or np.linalg.norm(d) == 0:
                return RestorationResult(
                    success=False, x_new=x, theta_new=theta, n_inner=inner,
                    message="degenerate Gauss-Newton direction (zero or NaN)",
                )

            # Clip to fraction-to-bound, then backtrack on θ
            alpha = self._max_alpha_to_bounds(x, d, x_lb, x_ub)
            # Always start trying ≤ 1
            alpha = min(alpha, 1.0)
            if alpha < self.alpha_min:
                return RestorationResult(
                    success=False, x_new=x, theta_new=theta, n_inner=inner,
                    message="bounded step too small",
                )

            accepted = False
            for _ in range(self.max_backtracks):
                x_trial = x + alpha * d
                c_trial = np.asarray(eval_cstr(x_trial), dtype=np.float64)
                theta_l1_trial = float(np.linalg.norm(c_trial, 1))
                theta_l2_trial = float(np.linalg.norm(c_trial, 2))
                # Sufficient decrease on L2 norm (what GN naturally minimizes).
                # Accept also if L1 strictly decreased even if L2 plateaued.
                if (theta_l2_trial < (1.0 - self.gamma_r * alpha) * theta_l2
                        or theta_l1_trial < theta_l1):
                    x = x_trial
                    c = c_trial
                    theta = theta_l1_trial
                    theta_l1 = theta_l1_trial
                    theta_l2 = theta_l2_trial
                    accepted = True
                    break
                alpha *= self.backtrack_factor
                if alpha < self.alpha_min:
                    break

            if not accepted:
                # Partial success: significant reduction is still useful
                # for the SQP outer loop.
                partial_ok = (theta_l1 <= self.partial_success_factor * theta_0)
                return RestorationResult(
                    success=partial_ok, x_new=x, theta_new=theta_l1,
                    n_inner=inner,
                    message=(f"partial reduction (θ: {theta_0:.2e} → {theta_l1:.2e})"
                             if partial_ok else
                             "no α gave θ decrease (LS direction not descent)"),
                )

        # Inner loop exhausted
        if theta <= target:
            return RestorationResult(
                success=True, x_new=x, theta_new=theta,
                n_inner=self.max_inner_iter,
                message="theta reached target on last iter",
            )
        partial_ok = (theta <= self.partial_success_factor * theta_0)
        return RestorationResult(
            success=partial_ok, x_new=x, theta_new=theta,
            n_inner=self.max_inner_iter,
            message=(f"max_inner reached; partial reduction"
                     f" (θ: {theta_0:.2e} → {theta:.2e})"
                     if partial_ok else
                     f"max_inner_iter ({self.max_inner_iter}) without θ ≤ target"),
        )
