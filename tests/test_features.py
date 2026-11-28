from __future__ import annotations

import numpy as np
import pandas as pd

from automl_dl.features import (
    add_market_features,
    build_rich_features,
    count_rich_features,
    feature_family,
)


def _ohlcv(n: int = 400) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    open_ = 100 + rng.normal(0, 1, n).cumsum()
    close = open_ + rng.normal(0, 0.2, n)
    high = np.maximum(open_, close) + 0.1
    low = np.minimum(open_, close) - 0.1
    volume = rng.uniform(1.0, 10.0, n)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


def test_add_market_features_has_no_lookahead_on_first_row() -> None:
    frame = _ohlcv(50)
    featured = add_market_features(frame)
    assert pd.isna(featured["log_return"].iloc[0])
    assert "volatility" in featured.columns


def test_rich_feature_count_exceeds_one_thousand() -> None:
    assert count_rich_features(include_higher_math=False) > 1000
    features = build_rich_features(_ohlcv(500), include_higher_math=False)
    assert features.shape[1] == count_rich_features(include_higher_math=False)
    assert features.shape[1] > 1000


def test_higher_math_features_are_present() -> None:
    features = build_rich_features(_ohlcv(400), include_higher_math=True)
    assert features.shape[1] == count_rich_features(include_higher_math=True)
    expected_prefixes = (
        "entropy_shannon_",
        "cumulant_k3_",
        "jb_stat_",
        "pacf_1_",
        "varratio_2_",
        "fft_low_",
        "hurst_",
        "fractal_higuchi_",
        "ks_norm_",
        "mi_ret_vol_",
        "copula_spearman_ret_vol_",
        "hilbert_amp_",
        "lrvol_logprice_",
        "lrvol_logret_",
        "lrvol_slope_logprice_",
    )
    for prefix in expected_prefixes:
        assert any(column.startswith(prefix) for column in features.columns), prefix
    assert feature_family("entropy_shannon_24") == "entropy"
    assert feature_family("hilbert_phase_48") == "hilbert"
    assert feature_family("lrvol_logprice_24") == "lrvol"


def test_rich_features_are_causal_for_shift() -> None:
    frame = _ohlcv(300)
    full = build_rich_features(frame, include_higher_math=False)
    truncated = build_rich_features(frame.iloc[:-20], include_higher_math=False)
    common = truncated.columns.intersection(full.columns)
    left = truncated[common].iloc[-1]
    right = full[common].iloc[-21]
    # Values at the same timestamp must match when future rows are removed.
    comparable = left.notna() & right.notna()
    assert comparable.any()
    np.testing.assert_allclose(left[comparable], right[comparable], rtol=1e-10, atol=1e-10)


def test_feature_family_mapping() -> None:
    assert feature_family("rsi_14") == "rsi"
    assert feature_family("lag_ret_3") == "lag_ret"
    assert feature_family("time_hour_utc") == "time"
