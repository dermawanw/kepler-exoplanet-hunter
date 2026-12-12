import lightkurve as lk
import numpy as np
from scipy.stats import binned_statistic

GLOBAL_BINS = 2001
LOCAL_BINS = 201
# shortcut: window_length=101 (~2 hari pada cadence 30 menit); perlu penyesuaian jika nanti pakai short-cadence
FLATTEN_WINDOW = 101


def bin_and_normalize(
    phase: np.ndarray,
    flux: np.ndarray,
    num_bins: int,
    phase_min: float,
    phase_max: float,
) -> np.ndarray:
    if phase.size == 0 or flux.size == 0:
        raise ValueError("Array phase/flux kosong.")

    values, _, _ = binned_statistic(
        phase, flux, statistic="median", bins=num_bins, range=(phase_min, phase_max)
    )
    valid = ~np.isnan(values)
    if not np.any(valid):
        raise ValueError("Semua bin kosong pada rentang fase yang diminta.")

    if not np.all(valid):
        idx = np.arange(num_bins)
        values = np.interp(idx, idx[valid], values[valid])

    values = values - np.median(values)
    scale = abs(float(np.min(values)))
    if scale > 1e-8:
        values = values / scale

    return values.astype(np.float32)


def process_lightcurve(
    lc: lk.LightCurve,
    period_days: float,
    epoch_bkjd: float,
    duration_hours: float,
    global_bins: int = GLOBAL_BINS,
    local_bins: int = LOCAL_BINS,
) -> tuple[np.ndarray, np.ndarray]:
    duration_days = duration_hours / 24.0
    if period_days <= 0 or duration_days <= 0 or duration_days >= period_days:
        raise ValueError(
            f"Parameter transit tidak valid: period={period_days}d, duration={duration_days}d"
        )

    clean = lc.remove_nans().remove_outliers(sigma_lower=float("inf"), sigma_upper=5)
    if len(clean) < FLATTEN_WINDOW:
        raise ValueError(f"Titik data terlalu sedikit ({len(clean)} < {FLATTEN_WINDOW}).")

    transit_mask = clean.create_transit_mask(
        period=period_days, transit_time=epoch_bkjd, duration=duration_days
    )
    flat = clean.flatten(window_length=FLATTEN_WINDOW, mask=transit_mask).remove_nans()
    folded = flat.fold(period=period_days, epoch_time=epoch_bkjd)

    phase = np.asarray(np.ma.filled(folded.time.value, np.nan), dtype=np.float64)
    flux = np.asarray(np.ma.filled(folded.flux.value, np.nan), dtype=np.float64)
    finite = np.isfinite(phase) & np.isfinite(flux)
    phase, flux = phase[finite], flux[finite]

    half_period = period_days / 2.0
    half_local = min(half_period, 2.5 * duration_days)

    global_view = bin_and_normalize(phase, flux, global_bins, -half_period, half_period)
    local_view = bin_and_normalize(phase, flux, local_bins, -half_local, half_local)
    return global_view, local_view