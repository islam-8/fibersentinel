"""Weighted least-squares line fits (direct and prefix-sum accelerated).

All fits are in the one-way dB domain, ``y(x) = a + b (x - x_ref)``, with
weights ``w = 1 / sigma_y^2``.  The parameter covariance of a weighted fit is
``(X^T W X)^-1`` which gives, for the fitted level at ``x``::

    Var[y(x)] = 1 / S0 + (x - xbar)^2 / Sxx        (S0 = sum w, Sxx = sum w (x-xbar)^2)

and ``Var[b] = 1 / Sxx``.  A Birge factor ``phi = max(1, chi2/dof)`` inflates
the variances when the residuals are larger than the noise model predicts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Line:
    x_ref: float
    a: float
    b: float  # dB per metre
    s0: float
    sxx: float
    chi2: float
    n_eff: int
    phi: float = 1.0

    def value(self, x: np.ndarray | float) -> np.ndarray | float:
        return self.a + self.b * (np.asarray(x, dtype=float) - self.x_ref)

    def var(self, x: np.ndarray | float) -> np.ndarray | float:
        d = np.asarray(x, dtype=float) - self.x_ref
        return self.phi * (1.0 / self.s0 + d * d / self.sxx)

    @property
    def slope_db_km(self) -> float:
        return self.b * 1000.0

    @property
    def slope_sigma_db_km(self) -> float:
        return float(np.sqrt(self.phi / self.sxx)) * 1000.0


def fit_line(x: np.ndarray, y: np.ndarray, w: np.ndarray, min_points: int = 4) -> Line | None:
    """Weighted straight-line fit; ``None`` if under-determined."""
    m = w > 0
    n = int(m.sum())
    if n < min_points:
        return None
    x, y, w = x[m], y[m], w[m]
    s0 = float(w.sum())
    xbar = float((w * x).sum() / s0)
    d = x - xbar
    sxx = float((w * d * d).sum())
    if not sxx > 1e-12:
        return None
    ybar = float((w * y).sum() / s0)
    b = float((w * d * y).sum() / sxx)
    chi2 = float((w * (y - ybar - b * d) ** 2).sum())
    dof = n - 2
    phi = min(max(1.0, chi2 / dof), 25.0) if dof >= 5 else 1.0
    return Line(x_ref=xbar, a=ybar, b=b, s0=s0, sxx=sxx, chi2=chi2, n_eff=n, phi=phi)


class Prefix:
    """Prefix sums so that weighted line statistics of any index window are O(1)."""

    def __init__(self, x: np.ndarray, y: np.ndarray, w: np.ndarray) -> None:
        self.x0 = float(x[x.size // 2])
        u = (x - self.x0) / 1000.0  # km
        wy = w * y
        z = np.zeros(1)
        self.c0 = np.concatenate((z, np.cumsum(w)))
        self.c1 = np.concatenate((z, np.cumsum(w * u)))
        self.c2 = np.concatenate((z, np.cumsum(w * u * u)))
        self.t0 = np.concatenate((z, np.cumsum(wy)))
        self.t1 = np.concatenate((z, np.cumsum(wy * u)))
        self.cnt = np.concatenate((z, np.cumsum(w > 0)))

    def u_of(self, x: np.ndarray | float) -> np.ndarray | float:
        return (np.asarray(x, dtype=float) - self.x0) / 1000.0

    def sums(self, a: np.ndarray, b: np.ndarray):
        return (
            self.c0[b] - self.c0[a],
            self.c1[b] - self.c1[a],
            self.c2[b] - self.c2[a],
            self.t0[b] - self.t0[a],
            self.t1[b] - self.t1[a],
            self.cnt[b] - self.cnt[a],
        )


def eval_from_sums(s0, s1, s2, t0, t1, u_eval):
    """Fitted level and its variance at ``u_eval`` (km) from window sums (vectorised)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        xbar = s1 / s0
        sxx = s2 - s1 * s1 / s0
        ybar = t0 / s0
        b = (t1 - xbar * t0) / sxx
        y = ybar + b * (u_eval - xbar)
        var = 1.0 / s0 + (u_eval - xbar) ** 2 / sxx
    return y, var


def ramp_fraction(x: np.ndarray, dx: float, z: float, lp: float) -> np.ndarray:
    """Cell-averaged fraction of the pulse that lies beyond an event at ``z``.

    The instantaneous fraction is ``clip((x - z)/lp, 0, 1)``; sample cells have
    width ``dx`` and are centred on ``x``.
    """

    def phi(t: np.ndarray) -> np.ndarray:
        d = t - z
        return np.where(d <= 0.0, 0.0, np.where(d <= lp, 0.5 * d * d, 0.5 * lp * lp + lp * (d - lp)))

    return (phi(x + 0.5 * dx) - phi(x - 0.5 * dx)) / (lp * dx)


def cell_cover(x: np.ndarray, dx: float, z: float, length: float) -> np.ndarray:
    """Fraction of each sample cell (centred on ``x``, width ``dx``) covered by ``[z, z+length]``."""
    lo = np.maximum(x - 0.5 * dx, z)
    hi = np.minimum(x + 0.5 * dx, z + length)
    return np.clip(hi - lo, 0.0, dx) / dx
