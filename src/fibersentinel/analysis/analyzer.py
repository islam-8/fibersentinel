"""Event detection and measurement on a single OTDR trace.

Pipeline: noise floor -> narrow reflections -> end of fibre -> non-reflective
steps (iterative, weighted line fits) -> joint refinement -> ghosts -> summary.
"""

from __future__ import annotations

import math
import time

import numpy as np

from ..trace import Trace
from ..units import LN10
from .config import AnalysisConfig
from .fitting import Line, Prefix, eval_from_sums, fit_line, ramp_fraction
from .noise import estimate_noise
from .result import (
    BEYOND_DR, GAINER, GHOST, LOW_CONFIDENCE, SATURATED, UNRESOLVED,
    AnalysisResult, Event, EventKind, NoiseInfo, Segment,
)

_DB = 5.0 / LN10


class _Analyzer:
    def __init__(self, trace: Trace, cfg: AnalysisConfig) -> None:
        self.t, self.cfg = trace, cfg
        self.n, self.dx, self.lp = trace.n, trace.dx_m, trace.pulse_length_m
        self.x = trace.x_m
        self.p = trace.linear()
        self.nlp = max(1, int(math.ceil(self.lp / self.dx)))
        self.noise = estimate_noise(self.p, guard=self.nlp + 2)
        self.sigma = self.noise.sigma
        self.net = self.p - (self.noise.floor if self.noise.has_floor else 0.0)
        valid = self.net > cfg.snr_gate * self.sigma
        self.y = _DB * np.log(np.where(valid, self.net, 1.0))
        sy = _DB * self.sigma / np.where(valid, self.net, 1.0)
        self.w = np.where(valid, 1.0 / (sy**2 + cfg.systematic_sigma_db**2), 0.0)
        # measurable end: last place where most of a short window is above the gate
        k = max(8, 2 * self.nlp)
        frac = np.convolve(valid.astype(float), np.ones(k) / k, mode="same")
        bad = np.flatnonzero(frac < 0.5)
        bad = bad[bad > self.nlp + 8]
        self.meas_end = int(bad[0]) if bad.size else self.n
        self.warnings: list[str] = []
        self.window = max(cfg.min_fit_points, int(max(cfg.fit_window_m, 3 * self.lp) / self.dx))

    # -- helpers ------------------------------------------------------- #
    def level_before(self, i: int) -> float:
        """Linear back-scatter level just before sample *i* (extrapolated fit)."""
        a = max(0, i - max(30, 3 * self.nlp))
        if a == 0:
            a = min(self.nlp + 4, max(0, i - 8))
        line = fit_line(self.x[a:i], self.y[a:i], self.w[a:i])
        if line is not None:
            return float(np.exp(line.value(self.x[i]) / _DB))
        seg = self.net[max(0, i - 8) : i]
        return max(float(np.median(seg)) if seg.size else self.sigma, self.sigma)

    def recovery(self, excess_ratio: float) -> int:
        """Samples after the plateau until the receiver tail is negligible."""
        ell = 3.0 + 0.5 * self.lp
        return int(math.ceil(ell * max(0.0, math.log(max(0.1 * excess_ratio, 1.0))) / self.dx)) + 2

    # -- reflections --------------------------------------------------- #
    def reflections(self) -> list[dict]:
        cfg, p, nlp = self.cfg, self.net, self.nlp
        lag = 2
        rise = p[lag:] - p[:-lag]
        thr = np.maximum(cfg.z_reflection * self.sigma * 0.7,
                         cfg.reflection_min_rel * 0.5 * np.abs(p[:-lag]))
        cand = np.flatnonzero(rise > thr) + lag
        found: list[dict] = []
        skip_until = nlp + 4  # launch dead zone
        for c in cand:
            if c < skip_until:
                continue
            j = int(c)
            while j - 1 > skip_until and p[j - 1] - p[j - 2] > 3 * self.sigma + 0.005 * abs(p[j - 2]):
                j -= 1
            stop = min(self.n, j + nlp + 3)
            peak = float(p[j:stop].max())
            base = self.level_before(max(j - 1, 1))
            amp = peak - base
            if amp < cfg.z_reflection * self.sigma or amp < cfg.reflection_min_rel * base:
                continue
            after = p[min(self.n - 1, j + nlp + 3) : min(self.n, j + nlp + 8 + self.recovery(1.0))]
            if after.size and after.min() > base + 0.5 * amp:
                continue  # level step upwards (gainer), not a narrow peak
            # sub-sample onset from the partially covered first cell
            first = j
            while first < stop - 1 and p[first] - base < max(3 * self.sigma, 0.02 * amp):
                first += 1
            frac = min(1.0, max(0.0, (p[first] - base) / (amp if self.lp >= self.dx else amp * self.dx / self.lp)))
            z = float(self.x[first] + self.dx * (0.5 - frac))
            refl = self.t.backscatter_db + 10 * math.log10(
                self.t.pulse_width_ns * max(amp / max(base, self.sigma), 1e-9))
            end = min(self.n, first + nlp + 1 + self.recovery(amp / max(base, self.sigma)))
            skip_until = end
            if refl < cfg.reflectance_threshold_db:
                continue
            found.append(dict(z=z, i0=max(0, first - 1), i1=end, refl=min(refl, 0.0),
                              base=base, peak=peak, reflective=True))
        if len(found) > cfg.max_features:
            self.warnings.append(f"{len(found) - cfg.max_features} weak reflections dropped")
            found = sorted(sorted(found, key=lambda f: -f["peak"] / f["base"])[: cfg.max_features],
                           key=lambda f: f["z"])
        return found

    # -- end of fibre -------------------------------------------------- #
    def find_end(self, refl: list[dict]) -> tuple[dict | None, bool]:
        """Return ``(end feature, noise_limited)``."""
        cfg = self.cfg
        for f in refl:
            a = min(self.n, f["i1"] + 2)
            seg = self.net[a : a + max(16, 2 * self.nlp)]
            after = float(np.median(seg)) if seg.size else 0.0
            drop = math.inf if after <= cfg.snr_gate * self.sigma else _DB * math.log(f["base"] / after)
            if f["base"] >= cfg.end_min_snr * self.sigma and drop >= cfg.eof_threshold_db:
                return f, False
        m = self.meas_end
        if m >= self.n - self.nlp - 8:
            return None, False  # range limited
        a = max(self.nlp + 4, m - 3 * self.nlp - 30)
        b = max(a + 1, m - self.nlp - 4)
        line = fit_line(self.x[a:b], self.y[a:b], self.w[a:b])
        if line is None or math.exp(float(line.value(self.x[m])) / _DB) < cfg.end_min_snr * self.sigma:
            return None, True
        i = a
        while i < self.n - 1 and self.net[i] > 0.5 * math.exp(float(line.value(self.x[i])) / _DB):
            i += 1
        z = float(self.x[i] - 0.5 * self.lp)
        return dict(z=z, i0=max(0, i - self.nlp - 1), i1=self.n, refl=None,
                    base=math.exp(float(line.value(z)) / _DB), reflective=False), False

    # -- non-reflective steps ------------------------------------------ #
    def steps(self, fixed: list[dict], stop: int) -> list[dict]:
        cfg, n, nlp = self.cfg, self.n, self.nlp
        pre = Prefix(self.x, self.y, self.w)
        found: list[dict] = []
        start = time.monotonic()
        idx = np.arange(stop)
        while len(found) < cfg.max_features:
            if time.monotonic() - start > cfg.max_seconds:
                self.warnings.append("time budget exceeded; some steps may be missing")
                break
            bars = sorted([(0, nlp + 4), (stop, n)] + [(f["i0"], f["i1"]) for f in fixed + found])
            lo = np.array([b[0] for b in bars])
            hi = np.maximum.accumulate([b[1] for b in bars])
            k = np.searchsorted(lo, idx, side="right") - 1
            left_min = hi[k]
            nxt = lo[np.minimum(k + 1, len(lo) - 1)]
            la = np.clip(np.maximum(idx - self.window, left_min), 0, n)
            lb = np.maximum(idx, la)
            ra = np.minimum(idx + nlp + 1, n)
            rb = np.maximum(np.minimum(ra + self.window, nxt), ra)
            L, R = pre.sums(la, lb), pre.sums(ra, rb)
            u = pre.u_of(self.x[idx])
            yl, vl = eval_from_sums(*L[:5], u)
            yr, vr = eval_from_sums(*R[:5], u)
            d = yl - yr
            with np.errstate(invalid="ignore"):
                score = np.abs(d) / np.sqrt(vl + vr)
                ok = ((L[5] >= cfg.min_fit_points) & (R[5] >= cfg.min_fit_points)
                      & (np.abs(d) >= cfg.loss_threshold_db) & (score >= cfg.z_loss)
                      & (idx >= left_min))
            if not ok.any():
                break
            i = int(np.nanargmax(np.where(ok, score, 0.0)))
            found.append(dict(z=float(self.x[i]), i0=max(0, i - 1), i1=min(n, i + nlp + 1),
                              refl=None, reflective=False))
        return found

    # -- joint refinement ---------------------------------------------- #
    def window_bounds(self, f: dict, others: list[dict], stop: int) -> tuple[int, int]:
        left = max([o["i1"] for o in others if o is not f and o["z"] < f["z"]] + [self.nlp + 4])
        right = min([o["i0"] for o in others if o is not f and o["z"] > f["z"]] + [stop])
        return left, right

    def measure(self, f: dict, others: list[dict], stop: int) -> None:
        """Fill ``loss``, ``loss_sigma``, ``pos_sigma`` (and refine ``z`` for steps)."""
        cfg = self.cfg
        left, right = self.window_bounds(f, others, stop)
        i = int(np.clip(round((f["z"] - self.x[0]) / self.dx), 0, self.n - 1))
        a = max(left, i - self.window)
        b = min(right, i + self.nlp + self.window)
        f["loss"] = f["loss_sigma"] = None
        f["pos_sigma"] = cfg.position_error_floor_samples * self.dx + cfg.position_error_floor_pulse * self.lp
        f["low"] = True
        floor = math.hypot(cfg.loss_error_floor_db, cfg.loss_error_floor_db_per_km * self.lp / 1000)
        if f["reflective"]:
            la = fit_line(self.x[a:f["i0"]], self.y[a:f["i0"]], self.w[a:f["i0"]])
            s = f["i1"]
            ra = fit_line(self.x[s:b], self.y[s:b], self.w[s:b])
            if la and ra:
                f["loss"] = float(la.value(f["z"]) - ra.value(f["z"]))
                f["loss_sigma"] = math.sqrt(float(la.var(f["z"]) + ra.var(f["z"])) + floor**2)
                f["low"] = min(la.n_eff, ra.n_eff) < cfg.min_fit_points
            return
        x, y, w = self.x[a:b], self.y[a:b], self.w[a:b]
        use = w > 0
        x, y, w = x[use], y[use], w[use]
        if x.size < 8:
            return
        sw = np.sqrt(w)
        half = max(self.nlp, 4) * self.dx
        best = None
        prior = 1000.0 / cfg.slope_prior_db_km
        for z in np.arange(f["z"] - half, f["z"] + half, self.dx / 4):
            A = np.column_stack((np.ones_like(x), (x - z) / 1000,
                                 -ramp_fraction(x, self.dx, z, self.lp),
                                 np.maximum(x - z, 0) / 1000))
            Aw = np.vstack((A * sw[:, None], [0, 0, 0, prior / 1000]))
            yw = np.append(y * sw, 0.0)
            coef = np.linalg.lstsq(Aw, yw, rcond=None)[0]
            chi2 = float(((Aw @ coef - yw) ** 2).sum())
            if best is None or chi2 < best[0]:
                best = (chi2, z, coef, Aw)
        chi2, z, coef, Aw = best
        phi = min(max(1.0, chi2 / max(1, x.size - 4)), 25.0)
        cov = np.linalg.pinv(Aw.T @ Aw) * phi
        f["z"] = float(z)
        f["loss"] = float(coef[2])
        f["loss_sigma"] = math.sqrt(max(float(cov[2, 2]), 0.0) + floor**2)
        f["low"] = min((x < z).sum(), (x > z + self.lp).sum()) < cfg.min_fit_points

    # -- ghosts -------------------------------------------------------- #
    def mark_ghosts(self, feats: list[dict], limit: float) -> None:
        refl = [(0.0, None)] + [(f["z"], f) for f in feats if f["reflective"]]
        for f in feats:
            if not f["reflective"] or f.get("ghost"):
                continue
            if f["loss"] is not None and abs(f["loss"]) > max(0.1, 3 * f["loss_sigma"]):
                continue
            if f["refl"] > -35.0 and f["z"] < limit:
                continue
            tol = self.cfg.ghost_tolerance_m + self.dx + 0.05 * self.lp
            for a, (zi, _) in enumerate(refl):
                if any(zi < zj < f["z"] and abs(2 * zj - zi - f["z"]) <= tol for zj, _ in refl[a + 1:]):
                    f["ghost"] = True
                    break

    # -- assembly ------------------------------------------------------ #
    def run(self) -> AnalysisResult:
        cfg, t = self.cfg, self.t
        refl = self.reflections()
        end, noise_limited = self.find_end(refl)
        beyond: list[dict] = []
        if end is not None:
            beyond = [f for f in refl if f["z"] > end["z"] + max(self.lp, 2 * self.dx)]
            refl = [f for f in refl if f["z"] < end["z"] - max(self.lp, 2 * self.dx)]
            stop = end["i0"]
        else:
            stop = self.meas_end

        feats = refl + self.steps(refl, stop)
        feats.sort(key=lambda f: f["z"])
        for _ in range(2):
            for f in list(feats):
                self.measure(f, feats, stop)
            feats = [f for f in feats if f["reflective"] or (
                f["loss"] is not None and abs(f["loss"]) >= cfg.loss_threshold_db
                and abs(f["loss"]) >= cfg.z_loss * f["loss_sigma"])]
            feats.sort(key=lambda f: f["z"])
        self.mark_ghosts(feats, end["z"] if end else math.inf)
        ghosts = [f for f in feats if f.get("ghost")]
        feats = [f for f in feats if not f.get("ghost")]

        def snr(i: float) -> float:
            return 5 * math.log10(max(i, self.sigma * 1e-3) / self.sigma)

        def mk(f: dict, kind: EventKind, flags: tuple[str, ...], index: int = 0) -> Event:
            loss = None if kind.is_end else f.get("loss")
            return Event(
                index=index, kind=kind, position_m=f["z"],
                position_sigma_m=f.get("pos_sigma", self.dx),
                loss_db=loss, loss_sigma_db=None if loss is None else f["loss_sigma"],
                reflectance_db=f["refl"], slope_before_db_km=None,
                snr_db=snr(f["base"]) if "base" in f else None,
                footprint_m=(f["z"], float(self.x[min(f["i1"], self.n - 1)])),
                flags=flags,
            )

        # launch
        first_stop = min([f["i0"] for f in feats] + [stop])
        a = min(self.nlp + 4, first_stop)
        head = fit_line(self.x[a:min(first_stop, a + self.window)], self.y[a:min(first_stop, a + self.window)],
                        self.w[a:min(first_stop, a + self.window)])
        start_lin = math.exp(float(head.value(0.0)) / _DB) if head else max(float(self.net[a]), self.sigma)
        launch_ratio = float(self.net[: self.nlp + 2].max()) / start_lin - 1
        launch_r = (t.backscatter_db + 10 * math.log10(t.pulse_width_ns * launch_ratio)
                    if launch_ratio > cfg.reflection_min_rel else None)
        events = [Event(0, EventKind.LAUNCH, 0.0, 0.0, None, None, launch_r, None, snr(start_lin), (0.0, self.lp))]

        clip = max([f["peak"] for f in refl + ([end] if end and end["reflective"] else [])], default=0)
        n_clip = sum(1 for f in refl + ([end] if end else []) if f.get("peak", 0) > 0.998 * clip)
        for f in feats:
            flags = []
            if f["loss"] is not None and f["loss"] < -cfg.loss_threshold_db:
                flags.append(GAINER)
            if f["low"]:
                flags.append(LOW_CONFIDENCE)
            if f["reflective"] and n_clip > 1 and f["peak"] > 0.998 * clip:
                flags.append(SATURATED)
            kind = EventKind.REFLECTIVE if f["reflective"] else EventKind.NON_REFLECTIVE
            events.append(mk(f, kind, tuple(flags)))
        if end is not None:
            end.setdefault("pos_sigma", cfg.position_error_floor_samples * self.dx + 0.005 * self.lp)
            events.append(mk(end, EventKind.END_REFLECTIVE if end["reflective"] else EventKind.END_NON_REFLECTIVE, ()))
        for i, e in enumerate(events):
            e.index = i
            if i and e.position_m - events[i - 1].position_m < self.lp:
                e.flags += (UNRESOLVED,)

        # segments between events
        segments: list[Segment] = []
        lines: list[Line] = []
        bounds = [self.nlp + 4] + [f["i1"] for f in feats]
        stops = [f["i0"] for f in feats] + [stop]
        marks = [0.0] + [f["z"] for f in feats] + [end["z"] if end else float(self.x[min(stop, self.n - 1)])]
        for k, (a, b) in enumerate(zip(bounds, stops)):
            line = fit_line(self.x[a:b], self.y[a:b], self.w[a:b]) if b > a else None
            if line is None:
                continue
            lines.append(line)
            segments.append(Segment(marks[k], marks[k + 1], -line.slope_db_km, line.slope_sigma_db_km,
                                    line.n_eff, line.chi2 / max(1, line.n_eff - 2)))
            if k + 1 < len(events):
                events[k + 1].slope_before_db_km = -line.slope_db_km

        total = att = None
        if segments:
            length = sum(s.end_m - s.start_m for s in segments)
            att = sum(s.slope_db_km * (s.end_m - s.start_m) for s in segments) / max(length, 1e-9)
            if end is not None:
                total = float(lines[0].value(0.0) - lines[-1].value(end["z"]))
        last = end["i1"] if end and end["reflective"] else stop
        p0 = start_lin / (10 ** (t.backscatter_db / 10) * t.pulse_width_ns)
        energy = float(np.clip(self.net[self.nlp + 2 : last], 0, None).sum()) * self.dx / self.lp / p0
        orl = -10 * math.log10(energy) if energy > 0 else None

        ignored = [mk(f, EventKind.REFLECTIVE, (GHOST,), i) for i, f in enumerate(ghosts)]
        for f in beyond:
            ignored.append(mk(f, EventKind.REFLECTIVE, (GHOST, BEYOND_DR), len(ignored)))
        if noise_limited:
            self.warnings.append("trace is noise limited: the fibre end was not observed")
        nz = self.noise
        return AnalysisResult(
            events=events, segments=segments, ignored=ignored,
            noise=NoiseInfo(nz.floor, nz.sigma, nz.has_floor,
                            float(self.x[nz.floor_start]) if nz.floor_start < self.n else None,
                            float(np.mean(self.p <= self.p.min()))),
            end_position_m=end["z"] if end else None, noise_limited=noise_limited,
            measurable_end_m=float(self.x[min(self.meas_end, self.n - 1)]),
            total_loss_db=total, attenuation_db_km=att,
            dynamic_range_db=snr(start_lin), orl_db=orl,
            start_level_db=5 * math.log10(start_lin), warnings=self.warnings,
            meta={"label": t.label, "wavelength_nm": t.wavelength_nm, "pulse_width_ns": t.pulse_width_ns,
                  "dx_m": t.dx_m, "n_group": t.n_group, "samples": t.n},
        )


def analyze(trace: Trace, config: AnalysisConfig | None = None) -> AnalysisResult:
    """Detect and measure the events of *trace*."""
    return _Analyzer(trace, config or AnalysisConfig()).run()
