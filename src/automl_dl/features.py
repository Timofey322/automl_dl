from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from automl_dl.higher_math import (
    MATH_WINDOWS,
    build_higher_math_features,
    count_higher_math_features,
)

DEFAULT_WINDOWS: tuple[int, ...] = (
    2,
    3,
    4,
    5,
    6,
    8,
    10,
    12,
    15,
    18,
    20,
    24,
    30,
    36,
    48,
    60,
    72,
    96,
    120,
    168,
)
DEFAULT_LAGS: tuple[int, ...] = tuple(range(1, 49))
DEFAULT_TECH_PERIODS: tuple[int, ...] = (5, 7, 10, 14, 21, 28, 42, 55, 70, 89)


def add_market_features(frame: pd.DataFrame, volatility_window: int = 24) -> pd.DataFrame:
    """Create scale-stable features using past and current closed candles only."""
    required = {"open", "high", "low", "close", "volume"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing OHLCV columns: {sorted(missing)}")

    result = frame.copy()
    previous_close = result["close"].shift(1)
    true_range = pd.concat(
        [
            result["high"] - result["low"],
            (result["high"] - previous_close).abs(),
            (result["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    result["log_return"] = np.log(result["close"]).diff()
    result["range_pct"] = (result["high"] - result["low"]) / previous_close
    result["body_pct"] = (result["close"] - result["open"]) / result["open"]
    result["log_volume"] = np.log1p(result["volume"])
    result["volume_change"] = result["log_volume"].diff()
    result["volatility"] = result["log_return"].rolling(volatility_window).std()
    result["atr"] = true_range.rolling(volatility_window).mean()
    result["atr_pct"] = result["atr"] / result["close"]
    return result.replace([np.inf, -np.inf], np.nan)


def completed_features(frame: pd.DataFrame, volatility_window: int = 24) -> pd.DataFrame:
    return add_market_features(frame, volatility_window).dropna()


def _rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def _rolling_stats(series: pd.Series, window: int, prefix: str) -> dict[str, pd.Series]:
    roll = series.rolling(window, min_periods=max(2, window // 2))
    return {
        f"{prefix}_mean_{window}": roll.mean(),
        f"{prefix}_std_{window}": roll.std(),
        f"{prefix}_min_{window}": roll.min(),
        f"{prefix}_max_{window}": roll.max(),
        f"{prefix}_median_{window}": roll.median(),
        f"{prefix}_sum_{window}": roll.sum(),
        f"{prefix}_skew_{window}": roll.skew(),
        f"{prefix}_kurt_{window}": roll.kurt(),
        f"{prefix}_q10_{window}": roll.quantile(0.10),
        f"{prefix}_q90_{window}": roll.quantile(0.90),
    }


def feature_family(name: str) -> str:
    """Map a feature name to a coarse family for grouped importance."""
    families = (
        "lag_ret_",
        "lag_vol_",
        "lag_range_",
        "lag_body_",
        "ret_",
        "volchg_",
        "range_",
        "body_",
        "logvol_",
        "rsi_",
        "sma_ratio_",
        "ema_ratio_",
        "roc_",
        "bb_pct_",
        "bb_width_",
        "atr_pct_",
        "stoch_",
        "willr_",
        "cci_",
        "vol_sma_ratio_",
        "zscore_",
        "autocorr_",
        "entropy_",
        "cumulant_",
        "jb_",
        "pacf_",
        "varratio_",
        "fft_",
        "hurst_",
        "fractal_",
        "ks_",
        "mi_",
        "copula_",
        "hilbert_",
        "lrvol_",
        "candle_",
        "time_",
        "base_",
    )
    for family in families:
        if name.startswith(family):
            return family.rstrip("_")
    return "other"


def build_rich_features(
    frame: pd.DataFrame,
    *,
    windows: Sequence[int] = DEFAULT_WINDOWS,
    lags: Sequence[int] = DEFAULT_LAGS,
    tech_periods: Sequence[int] = DEFAULT_TECH_PERIODS,
    include_calendar: bool = True,
    include_higher_math: bool = True,
    math_windows: Sequence[int] = MATH_WINDOWS,
) -> pd.DataFrame:
    """Build a large causal tabular feature matrix from OHLCV.

    All transforms use only the current and past closed candles.
    """
    required = {"open", "high", "low", "close", "volume"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing OHLCV columns: {sorted(missing)}")

    base = add_market_features(frame)
    close = base["close"]
    high = base["high"]
    low = base["low"]
    open_ = base["open"]
    volume = base["volume"]
    log_return = base["log_return"]
    range_pct = base["range_pct"]
    body_pct = base["body_pct"]
    log_volume = base["log_volume"]
    volume_change = base["volume_change"]
    previous_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    features: dict[str, pd.Series] = {
        "base_log_return": log_return,
        "base_range_pct": range_pct,
        "base_body_pct": body_pct,
        "base_log_volume": log_volume,
        "base_volume_change": volume_change,
        "base_volatility_24": base["volatility"],
        "base_atr_pct_24": base["atr_pct"],
        "candle_upper_wick_pct": (high - pd.concat([open_, close], axis=1).max(axis=1))
        / previous_close,
        "candle_lower_wick_pct": (pd.concat([open_, close], axis=1).min(axis=1) - low)
        / previous_close,
        "candle_body_to_range": body_pct.abs() / range_pct.replace(0.0, np.nan),
        "candle_close_location": (close - low) / (high - low).replace(0.0, np.nan),
    }

    for lag in lags:
        features[f"lag_ret_{lag}"] = log_return.shift(lag)
        if lag <= 24:
            features[f"lag_vol_{lag}"] = log_volume.shift(lag)
            features[f"lag_range_{lag}"] = range_pct.shift(lag)
            features[f"lag_body_{lag}"] = body_pct.shift(lag)

    for window in windows:
        features.update(_rolling_stats(log_return, window, "ret"))
        features.update(_rolling_stats(volume_change, window, "volchg"))
        features.update(_rolling_stats(range_pct, window, "range"))
        features.update(_rolling_stats(body_pct, window, "body"))
        features.update(_rolling_stats(log_volume, window, "logvol"))

        roll_ret = log_return.rolling(window, min_periods=max(2, window // 2))
        features[f"zscore_ret_{window}"] = (log_return - roll_ret.mean()) / roll_ret.std()
        if window >= 5:
            features[f"autocorr_ret_{window}"] = log_return.rolling(window).corr(
                log_return.shift(1)
            )

    for period in tech_periods:
        sma = close.rolling(period).mean()
        ema = close.ewm(span=period, adjust=False).mean()
        features[f"sma_ratio_{period}"] = close / sma - 1.0
        features[f"ema_ratio_{period}"] = close / ema - 1.0
        features[f"roc_{period}"] = close.pct_change(period)
        features[f"rsi_{period}"] = _rsi(close, period)

        bb_mean = close.rolling(period).mean()
        bb_std = close.rolling(period).std()
        features[f"bb_pct_{period}"] = (close - bb_mean) / (2.0 * bb_std.replace(0.0, np.nan))
        features[f"bb_width_{period}"] = (4.0 * bb_std) / bb_mean

        atr = true_range.rolling(period).mean()
        features[f"atr_pct_{period}"] = atr / close

        lowest = low.rolling(period).min()
        highest = high.rolling(period).max()
        denom = (highest - lowest).replace(0.0, np.nan)
        features[f"stoch_{period}"] = 100.0 * (close - lowest) / denom
        features[f"willr_{period}"] = -100.0 * (highest - close) / denom

        typical = (high + low + close) / 3.0
        tp_mean = typical.rolling(period).mean()
        mad = (typical - tp_mean).abs().rolling(period).mean()
        features[f"cci_{period}"] = (typical - tp_mean) / (0.015 * mad.replace(0.0, np.nan))

        vol_sma = volume.rolling(period).mean()
        features[f"vol_sma_ratio_{period}"] = volume / vol_sma.replace(0.0, np.nan)

    if include_calendar and isinstance(base.index, pd.DatetimeIndex):
        hour = base.index.hour.astype(float)
        weekday = base.index.weekday.astype(float)
        month = base.index.month.astype(float)
        features["time_hour_utc"] = pd.Series(hour, index=base.index)
        features["time_weekday"] = pd.Series(weekday, index=base.index)
        features["time_month"] = pd.Series(month, index=base.index)
        features["time_is_weekend"] = pd.Series((weekday >= 5).astype(float), index=base.index)
        features["time_sin_hour"] = pd.Series(np.sin(2 * np.pi * hour / 24.0), index=base.index)
        features["time_cos_hour"] = pd.Series(np.cos(2 * np.pi * hour / 24.0), index=base.index)
        features["time_sin_weekday"] = pd.Series(
            np.sin(2 * np.pi * weekday / 7.0), index=base.index
        )
        features["time_cos_weekday"] = pd.Series(
            np.cos(2 * np.pi * weekday / 7.0), index=base.index
        )
        features["time_sin_month"] = pd.Series(np.sin(2 * np.pi * month / 12.0), index=base.index)
        features["time_cos_month"] = pd.Series(np.cos(2 * np.pi * month / 12.0), index=base.index)

    result = pd.DataFrame(features, index=base.index)
    if include_higher_math:
        math_feats = build_higher_math_features(
            frame,
            windows=math_windows,
            log_return=log_return,
            log_volume=log_volume,
        )
        result = pd.concat([result, math_feats], axis=1)
    return result.replace([np.inf, -np.inf], np.nan)


def count_rich_features(
    windows: Sequence[int] = DEFAULT_WINDOWS,
    lags: Sequence[int] = DEFAULT_LAGS,
    tech_periods: Sequence[int] = DEFAULT_TECH_PERIODS,
    include_calendar: bool = True,
    include_higher_math: bool = True,
    math_windows: Sequence[int] = MATH_WINDOWS,
) -> int:
    """Exact feature count for the default builder configuration."""
    n = 11  # base + candle
    n += len(lags)  # lag_ret
    short_lags = [lag for lag in lags if lag <= 24]
    n += 3 * len(short_lags)  # lag_vol/range/body
    n += 5 * 10 * len(windows)  # rolling stats families
    n += len(windows)  # zscore
    n += sum(1 for window in windows if window >= 5)  # autocorr
    n += 11 * len(tech_periods)  # tech indicators per period
    if include_calendar:
        n += 10
    if include_higher_math:
        n += count_higher_math_features(math_windows)
    return n


def select_numeric_feature_columns(
    frame: pd.DataFrame,
    *,
    exclude: Iterable[str] = (),
) -> list[str]:
    exclude_set = set(exclude)
    return [
        column
        for column in frame.columns
        if column not in exclude_set and pd.api.types.is_numeric_dtype(frame[column])
    ]
