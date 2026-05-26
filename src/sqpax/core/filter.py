"""Wächter–Biegler filter for SQP line search.

A filter F is a set of (θ, φ) pairs representing the Pareto frontier of
constraint-violation θ and objective φ over already-rejected trial points.
A new (θ_t, φ_t) is acceptable iff it is *not dominated* by any filter entry
(with small margins to prevent cycling).

References
----------
Fletcher, R., Leyffer, S. (2002). Nonlinear programming without a penalty
    function. Math. Program. 91(2), 239–269.
Wächter, A., Biegler, L.T. (2006). On the implementation of an interior-point
    filter line-search algorithm for large-scale nonlinear programming.
    Math. Program. 106(1), 25–57.   §3.2 (filter), §3.3 (acceptance).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List


@dataclass
class FilterEntry:
    """One (θ, φ) point in the filter."""
    theta: float    # constraint violation, ‖c(x)‖ (typically L1 norm)
    phi: float      # objective value, f(x) (for SQP without barrier)


class Filter:
    """Margin-based Pareto-dominance filter.

    A trial point (θ_t, φ_t) is acceptable to the filter iff for every
    entry (θ_k, φ_k):

        θ_t ≤ (1 − γ_θ) · θ_k       OR       φ_t ≤ φ_k − γ_φ · θ_k

    Both clauses contain a small margin so that *strict* improvement is
    required (prevents cycling on a near-Pareto orbit).
    """

    def __init__(
        self,
        gamma_theta: float = 1e-5,
        gamma_phi: float = 1e-5,
        theta_max: float = 1e10,
    ):
        """
        Parameters
        ----------
        gamma_theta : float in (0, 1)
            Margin on θ. Typical 1e-5.
        gamma_phi : float in (0, 1)
            Margin on φ. Typical 1e-5.
        theta_max : float
            Upper bound seed: a trial with θ > (1−γ_θ)·θ_max is auto-rejected.
            Prevents the algorithm from drifting to arbitrarily infeasible
            regions. Usually set to a large multiple of θ at x₀.
        """
        if not (0.0 < gamma_theta < 1.0):
            raise ValueError(f"gamma_theta must be in (0,1), got {gamma_theta}")
        if not (0.0 < gamma_phi < 1.0):
            raise ValueError(f"gamma_phi must be in (0,1), got {gamma_phi}")
        self.gamma_theta = float(gamma_theta)
        self.gamma_phi = float(gamma_phi)
        self.theta_max = float(theta_max)

        # Seed entry: anything with θ > (1−γ_θ)·θ_max is rejected by it,
        # regardless of φ. φ here is set to −∞ so the second clause never
        # saves a wildly infeasible point.
        self.entries: List[FilterEntry] = [
            FilterEntry(theta=self.theta_max, phi=float("-inf"))
        ]

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------
    def is_acceptable(self, theta_t: float, phi_t: float) -> bool:
        """True iff (θ_t, φ_t) is acceptable to every entry in the filter."""
        for e in self.entries:
            # Strict-decrease relative to this entry, with margins.
            theta_ok = theta_t <= (1.0 - self.gamma_theta) * e.theta
            # phi clause uses e.phi - γ_φ · e.theta; finite for non-seed entries.
            if e.phi == float("-inf"):
                phi_ok = False
            else:
                phi_ok = phi_t <= e.phi - self.gamma_phi * e.theta
            if not (theta_ok or phi_ok):
                return False
        return True

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------
    def add(self, theta: float, phi: float) -> None:
        """Add (θ, φ) and prune entries dominated by it (with margins).

        Removes any (θ_k, φ_k) such that:
            θ_k ≥ (1−γ_θ) · θ_new   AND   φ_k ≥ φ_new − γ_φ · θ_new
        i.e., the new entry blocks the same region (or larger) than the old.
        """
        margin_theta = (1.0 - self.gamma_theta) * theta
        margin_phi = phi - self.gamma_phi * theta
        kept = []
        for e in self.entries:
            # Always keep the seed (theta_max) entry.
            if e.phi == float("-inf"):
                kept.append(e)
                continue
            dominated = (e.theta >= margin_theta) and (e.phi >= margin_phi)
            if not dominated:
                kept.append(e)
        kept.append(FilterEntry(theta=float(theta), phi=float(phi)))
        self.entries = kept

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------
    def reset(self, theta_max: float = None) -> None:
        """Empty the filter, re-seed with theta_max (or keep current)."""
        if theta_max is not None:
            self.theta_max = float(theta_max)
        self.entries = [FilterEntry(theta=self.theta_max, phi=float("-inf"))]

    def size(self) -> int:
        return len(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def __repr__(self) -> str:
        return f"Filter(entries={len(self.entries)}, theta_max={self.theta_max:.3e})"
