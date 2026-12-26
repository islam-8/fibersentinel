"""Baseline comparison: fibre cuts, new or degraded events, attenuation drift."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from ..analysis.result import AnalysisResult


@dataclass(frozen=True)
class MonitorConfig:
    loss_increase_db: float = 0.2
    critical_loss_db: float = 1.0
    attenuation_increase_db_km: float = 0.02
    total_loss_increase_db: float = 0.5
    match_tolerance_m: float = 20.0
    break_tolerance_m: float = 50.0


@dataclass
class Alarm:
    severity: str  # critical | warning
    code: str
    position_m: float | None
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def compare(base: AnalysisResult, cur: AnalysisResult, cfg: MonitorConfig | None = None) -> list[Alarm]:
    cfg = cfg or MonitorConfig()
    tol = max(cfg.match_tolerance_m, 0.5 * base.meta.get("pulse_width_ns", 0) * 0.1)
    out: list[Alarm] = []
    b_end, c_end = base.end_position_m, cur.end_position_m
    if b_end is not None and c_end is not None and c_end < b_end - cfg.break_tolerance_m:
        out.append(Alarm("critical", "FIBER_BREAK", c_end,
                         f"fibre ends at {c_end:.0f} m (baseline {b_end:.0f} m)"))
    if b_end is not None and c_end is None:
        out.append(Alarm("critical", "END_LOST", None, "baseline fibre end is no longer visible"))

    ref = [e for e in base.events[1:] if not e.kind.is_end]
    for e in cur.events[1:]:
        if e.kind.is_end or e.loss_db is None:
            continue
        near = [r for r in ref if abs(r.position_m - e.position_m) <= tol]
        old = min(near, key=lambda r: abs(r.position_m - e.position_m)) if near else None
        delta = e.loss_db - ((old.loss_db or 0.0) if old else 0.0)
        if delta >= cfg.loss_increase_db:
            sev = "critical" if delta >= cfg.critical_loss_db else "warning"
            code = "LOSS_INCREASE" if old else "NEW_EVENT"
            out.append(Alarm(sev, code, e.position_m, f"{delta:+.2f} dB at {e.position_m:.0f} m"))

    if base.attenuation_db_km is not None and cur.attenuation_db_km is not None:
        d = cur.attenuation_db_km - base.attenuation_db_km
        if d >= cfg.attenuation_increase_db_km:
            out.append(Alarm("warning", "ATTENUATION", None, f"mean attenuation {d:+.3f} dB/km"))
    if base.total_loss_db is not None and cur.total_loss_db is not None and c_end is not None \
            and b_end is not None and abs(c_end - b_end) <= cfg.break_tolerance_m:
        d = cur.total_loss_db - base.total_loss_db
        if d >= cfg.total_loss_increase_db:
            out.append(Alarm("warning", "TOTAL_LOSS", None, f"total loss {d:+.2f} dB"))
    return out
