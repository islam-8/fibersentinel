"""Tunable parameters of the trace analyser (all with documented defaults)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AnalysisConfig:
    """Analyser configuration.

    Loss events
    -----------
    loss_threshold_db:
        Smallest ``|loss|`` that is reported (Telcordia/instrument default 0.05 dB).
    z_loss:
        Minimum statistical significance ``|loss| / sigma_loss`` of a reported
        loss event.  With ~10^3 independent look positions per trace, 5.0 keeps
        the false-alarm rate far below one per trace (verified in the benchmark).

    Reflective events
    -----------------
    z_reflection:
        Minimum height of a narrow peak above the local back-scatter, in noise
        sigmas.
    reflection_min_rel:
        Minimum excess of the peak relative to the local back-scatter level
        (linear power ratio; 0.03 is about 0.13 dB round trip).  The noise
        criterion ``z_reflection`` is what protects against false lobes.
    reflectance_threshold_db:
        Reflections weaker than this are not reported (instrument default -65 dB).

    Statistics / robustness
    -----------------------
    snr_gate:
        Samples whose smoothed net signal is below ``snr_gate * sigma`` are
        excluded from all fits (log-domain bias and weight collapse).
    systematic_sigma_db:
        Model-error floor added (in quadrature) to every sample's log-domain
        uncertainty; keeps high-SNR traces from producing over-confident fits.
        The analyser raises it to the empirically measured scatter of the signal
        region when an instrument is noisier than the model.

    End of fibre
    ------------
    end_min_snr:
        An end event is only declared if the back-scatter just before it is at
        least this many noise sigmas (otherwise the trace is "noise limited").
    eof_threshold_db:
        A non-reflective drop of at least this size into the noise floor is
        reported as a non-reflective end of fibre.

    Fit windows
    -----------
    fit_window_m:
        Maximum length of the line-fit windows on each side of an event
        (extended automatically to ``3`` pulse lengths).  Local windows keep
        slope changes at spool boundaries from biasing the extrapolated loss.
    min_fit_points:
        Minimum number of usable samples required on each side of an event.

    Recovery tails
    --------------
    tail_decay_ratio:
        A reflection is the far end if the level a few pulse lengths behind it is
        at least this many times lower than right behind it (receiver recovery
        decays by orders of magnitude; real events change the level by a small
        factor), or if only a short run of back-scatter follows it.

    Joint fits
    ----------
    slope_prior_db_km:
        Prior standard deviation of the attenuation difference between adjacent
        fibre sections (regularises small-step / slope / position degeneracy).

    Robustness limits
    -----------------
    max_features:
        Upper bound on the number of candidate reflections kept (the strongest are
        kept; the rest are reported in ``warnings``).  Real traces with
        speckle-like noise can produce hundreds of spurious lobes.
    max_seconds:
        Soft wall-clock budget for the joint fits; once exceeded the remaining
        clusters are skipped and a warning is recorded.

    Reported uncertainties
    ----------------------
    loss_error_floor_db, loss_error_floor_db_per_km:
        Model-error floor added in quadrature to the formal loss uncertainty:
        ``sqrt(floor^2 + (floor_per_km * L_p[km])^2)``.  The formal covariance
        ignores approximations of the forward model (attenuation inside the pulse
        window, slope prior); the constants were set from the Monte-Carlo
        benchmark so that the reported 1-sigma/2-sigma intervals cover ~92 %/97 %.
    position_error_floor_samples, position_error_floor_pulse:
        Same for the event position (``0.1`` samples and ``0.5 %`` of the pulse length).

    Ghosts
    ------
    ghost_tolerance_m:
        Minimum position tolerance when matching a reflection to a predicted
        ghost echo ``2*z_j - z_i`` (the pulse length / sampling are added).
    """

    loss_threshold_db: float = 0.05
    z_loss: float = 5.0
    z_reflection: float = 10.0
    reflection_min_rel: float = 0.03
    reflectance_threshold_db: float = -65.0
    snr_gate: float = 3.0
    systematic_sigma_db: float = 0.01
    end_min_snr: float = 6.0
    eof_threshold_db: float = 5.0
    ghost_tolerance_m: float = 3.0
    fit_window_m: float = 1500.0
    min_fit_points: int = 12
    tail_decay_ratio: float = 30.0
    slope_prior_db_km: float = 0.05
    max_features: int = 120
    max_seconds: float = 60.0
    loss_error_floor_db: float = 0.003
    loss_error_floor_db_per_km: float = 0.01
    position_error_floor_samples: float = 0.1
    position_error_floor_pulse: float = 0.005
