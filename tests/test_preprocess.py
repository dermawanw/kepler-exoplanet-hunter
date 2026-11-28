import lightkurve as lk
import numpy as np
import pytest

from kepler_exoplanet_hunter.data.preprocess import (
    GLOBAL_BINS,
    LOCAL_BINS,
    bin_and_normalize,
    process_lightcurve,
)


def test_process_lightcurve_recovers_synthetic_transit():
    time = np.linspace(100.0, 160.0, 3000)
    period, epoch, duration_hours = 5.0, 102.0, 4.8  # 4.8 jam = 0.2 hari
    phase = ((time - epoch + period / 2.0) % period) - period / 2.0

    flux = np.ones_like(time) + 0.002 * np.sin(2 * np.pi * time / 25.0)
    flux[np.abs(phase) < (duration_hours / 24.0) / 2.0] -= 0.02

    lc = lk.LightCurve(time=time, flux=flux)
    g_view, l_view = process_lightcurve(lc, period, epoch, duration_hours)

    assert g_view.shape == (GLOBAL_BINS,) and g_view.dtype == np.float32
    assert l_view.shape == (LOCAL_BINS,) and l_view.dtype == np.float32
    assert not np.isnan(g_view).any() and not np.isnan(l_view).any()
    assert l_view[LOCAL_BINS // 2] < -0.8
    assert abs(float(np.median(l_view[:20]))) < 0.2


def test_bin_and_normalize_interpolates_missing_bins():
    phase = np.array([-0.4, -0.3, 0.3, 0.4])
    flux = np.array([1.0, 1.0, 0.9, 1.0])
    out = bin_and_normalize(phase, flux, num_bins=10, phase_min=-0.5, phase_max=0.5)
    assert out.shape == (10,)
    assert not np.isnan(out).any()


def test_process_lightcurve_rejects_impossible_duration():
    lc = lk.LightCurve(time=np.linspace(0, 10, 200), flux=np.ones(200))
    with pytest.raises(ValueError, match="tidak valid"):
        process_lightcurve(lc, period_days=1.0, epoch_bkjd=0.5, duration_hours=30.0)