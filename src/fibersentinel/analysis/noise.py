"""Robust noise-floor estimation from the tail of an OTDR trace.

Real instruments produce either *zero-mean noise clipped at the digital floor*
(about half of the tail samples sit at the clip value, observed in all public
real files we examined) or noise on a positive offset.  Both are handled by the
quantile estimators ``floor = median`` and ``sigma = (P65 - median)/0.3853``,
which are exact for Gaussian noise that is clipped below its median.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_Q65 = 0.65
_Z65 = 0.3853205  # standard-normal quantile of 0.65: sigma = (P65 - median) / _Z65
_MAX_TREND = 3.5  # |median(last quarter) - median(first quarter)| / (P65 - P50): ~1 for noise, ~5 for a smooth ramp


@dataclass
class NoiseEstimate:
    floor: float
    sigma: float
    has_floor: bool
    floor_start: int  # first sample index of the noise-floor region (n if none)


def _block_stats(seg: np.ndarray) -> tuple[float, float]:
    """Median and a spike-robust sigma estimate ``(P65 - P50)/0.3853``.

    Exact for Gaussian noise and for noise clipped below its median (the real-
    instrument case).  NaNs (samples masked as spikes) are ignored.  Returns
    ``(median, inf)`` for a block that carries no noise information (>65 % of the
    samples sit on the clip value so the spread is exactly zero): such a block can
    still be part of the floor but must not contribute to sigma.  A *smooth* block
    (signal, not noise) yields ``(nan, nan)`` and ends the floor region; a block
    that is mostly spike-masked yields ``(inf, inf)``.
    """
    ok = seg[~np.isnan(seg)]
    if ok.size < 0.5 * seg.size:
        return float("inf"), float("inf")
    med = float(np.median(ok))
    q = float(np.quantile(ok, _Q65))
    spread = q - med
    if spread <= 1e-9 * max(abs(med), abs(q), 1e-300):
        return med, float("inf")
    # A smooth signal trend spans several times the block's own spread (about 5x between the quarter
    # medians of a linear ramp); a noise block -- white, coloured or heavily clipped -- does not.
    # Quarter medians (not a least-squares slope) keep the test immune to sparse large values.
    quarter = max(seg.size // 4, 4)
    first, last = seg[:quarter], seg[-quarter:]
    if not (np.all(np.isnan(first)) or np.all(np.isnan(last))):
        if abs(float(np.nanmedian(last)) - float(np.nanmedian(first))) > _MAX_TREND * spread:
            return float("nan"), float("nan")
    return med, spread / _Z65


def _informative(blocks: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return [b for b in blocks if np.isfinite(b[1])]  # excludes uninformative (inf) and smooth (nan) blocks


def _spike_mask(p: np.ndarray, n_blocks: int, nb: int, guard: int) -> np.ndarray:
    """Samples that cannot be noise: more than 30x the *typical* tail level (+ a guard band).

    The typical level is the median of the P90 of the last blocks, so heavy-tailed
    or drifting real-instrument noise is not mistaken for spikes, whereas ghost
    echoes and far-end reflections (thousands of sigma) are.
    """
    n = p.size
    p90 = [float(np.quantile(p[n - (b + 1) * nb : n - b * nb], 0.90)) for b in range(min(8, n_blocks))]
    flagged = p > 30.0 * max(float(np.median(p90)), 1e-300)
    if guard > 0 and flagged.any():
        kernel = np.ones(2 * guard + 1, dtype=np.int8)
        flagged = np.convolve(flagged.astype(np.int8), kernel, mode="same") > 0
    return flagged


def estimate_noise(p: np.ndarray, guard: int = 12) -> NoiseEstimate:
    """Estimate floor and sigma of the linear-power trace *p*.

    Narrow spikes (ghost echoes, far-end reflections) are masked first.  The tail
    is then scanned backwards in blocks; a block belongs to the noise floor if its
    *upper* level does not exceed that of the reference block by more than ``tol``
    reference sigmas and its median is not elevated.  Blocks carrying signal
    exceed the floor by orders of magnitude (or show a smooth trend), so the test
    tolerates the non-stationary noise of real instruments (heavy clipping,
    drifting level) while rejecting any signal.  If fewer than two blocks qualify
    the trace ends while still carrying signal (range-limited) and ``has_floor``
    is False.
    """
    n = p.size
    nb = max(64, n // 64)
    n_blocks = n // nb
    if n_blocks < 4:
        med, sig = _block_stats(p[-max(16, n // 4) :])
        return NoiseEstimate(med if np.isfinite(med) else 0.0, max(sig if np.isfinite(sig) else 0.0, 1e-300), False, n)

    q = p.astype(float).copy()
    q[_spike_mask(p, n_blocks, nb, guard)] = np.nan
    blocks = [_block_stats(q[n - (b + 1) * nb : n - b * nb]) for b in range(n_blocks)]
    info = _informative(blocks[: min(8, n_blocks)])
    if not info:
        m_last = blocks[0][0]
        return NoiseEstimate(m_last if np.isfinite(m_last) else 0.0, 1e-300, False, n)
    m0 = float(np.median([t[0] for t in info]))  # the *typical* informative block near the end
    s0 = max(float(np.median([t[1] for t in info])), 1e-300)
    q0 = m0 + s0
    tol = max(3.0, 12.0 / np.sqrt(nb))
    sigs: list[float] = []
    meds: list[float] = []
    accepted = 0
    for b, (med, sig) in enumerate(blocks):
        if np.isnan(med):  # smooth block: it carries signal, not noise
            break
        if not np.isfinite(med):  # a block that is (almost) entirely spike: tolerated next to the end only
            if b <= 2:
                accepted += 1
                continue
            break
        lvl = med + (sig if np.isfinite(sig) else 0.0)
        if lvl <= q0 + tol * s0 and med <= m0 + 1.0 * s0:
            accepted += 1
            meds.append(med)
            if np.isfinite(sig):
                sigs.append(sig)
        else:
            break
    if accepted < 2 or not sigs:
        return NoiseEstimate(m0, s0, False, n)
    start = n - accepted * nb
    floor = float(np.median(meds))
    sig_arr = np.asarray(sigs)
    if len(sigs) == accepted and sig_arr.max() / sig_arr.min() < 1.8:
        _, pooled = _block_stats(q[start:])  # homogeneous: pooled quantiles are the most precise
        sigma = pooled if np.isfinite(pooled) and np.isfinite(pooled) else float(np.median(sig_arr))
    else:
        sigma = float(np.median(sig_arr))  # drifting / partly clipped noise: robust per-block median
    return NoiseEstimate(floor, max(sigma, 1e-300), True, start)
