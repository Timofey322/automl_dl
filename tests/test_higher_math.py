from __future__ import annotations

import numpy as np

from automl_dl.higher_math import (
    _fft_band_energies,
    _hurst_rs,
    _jarque_bera,
    _linreg_residual_vol,
    _shannon_entropy,
    count_higher_math_features,
)


def test_shannon_entropy_finite_for_noise() -> None:
    rng = np.random.default_rng(0)
    value = _shannon_entropy(rng.normal(size=64))
    assert np.isfinite(value)
    assert value >= 0.0


def test_jarque_bera_higher_for_heavy_tails() -> None:
    rng = np.random.default_rng(1)
    normal = _jarque_bera(rng.normal(size=200))
    heavy = _jarque_bera(rng.standard_t(df=3, size=200))
    assert np.isfinite(normal) and np.isfinite(heavy)
    assert heavy > normal


def test_fft_and_hurst_shapes() -> None:
    rng = np.random.default_rng(2)
    x = rng.normal(size=96)
    low, mid, high, peak = _fft_band_energies(x)
    assert np.isfinite([low, mid, high, peak]).all()
    assert abs((low + mid + high) - 1.0) < 1e-6
    hurst = _hurst_rs(np.cumsum(x))
    assert np.isfinite(hurst)


def test_higher_math_count_positive() -> None:
    assert count_higher_math_features() > 50


def test_linreg_residual_vol_removes_linear_trend() -> None:
    t = np.arange(64, dtype=float)
    trend = 0.01 * t
    noise = np.random.default_rng(0).normal(scale=0.02, size=64)
    raw_std = float(np.std(trend + noise, ddof=1))
    resid_vol = _linreg_residual_vol(trend + noise)
    assert np.isfinite(resid_vol)
    assert resid_vol < raw_std
    assert abs(resid_vol - 0.02) < 0.01
