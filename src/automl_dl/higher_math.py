from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

try:
    from scipy import stats as scipy_stats
    from scipy.signal import hilbert
except ImportError:  # pragma: no cover
    scipy_stats = None
    hilbert = None

MATH_WINDOWS: tuple[int, ...] = (24, 48, 96, 168)
LR_VOL_WINDOWS: tuple[int, ...] = (12, 24, 36, 48, 96, 168)


def _linreg_residual_vol(y: np.ndarray) -> float:
    """Volatility as std of residuals from OLS y ~ a + b*t inside the window."""
    finite = y[np.isfinite(y)]
    n = finite.size
    if n < 5:
        return np.nan
    t = np.arange(n, dtype=float)
    t_mean = t.mean()
    y_mean = finite.mean()
    var_t = np.sum((t - t_mean) ** 2)
    if var_t < 1e-12:
        return np.nan
    slope = np.sum((t - t_mean) * (finite - y_mean)) / var_t
    intercept = y_mean - slope * t_mean
    resid = finite - (intercept + slope * t)
    return float(np.std(resid, ddof=1))


def _linreg_slope(y: np.ndarray) -> float:
    finite = y[np.isfinite(y)]
    n = finite.size
    if n < 5:
        return np.nan
    t = np.arange(n, dtype=float)
    t_mean = t.mean()
    y_mean = finite.mean()
    var_t = np.sum((t - t_mean) ** 2)
    if var_t < 1e-12:
        return np.nan
    return float(np.sum((t - t_mean) * (finite - y_mean)) / var_t)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or b.size < 3:
        return np.nan
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _shannon_entropy(x: np.ndarray, bins: int = 10) -> float:
    finite = x[np.isfinite(x)]
    if finite.size < bins:
        return np.nan
    hist, _ = np.histogram(finite, bins=bins)
    total = hist.sum()
    if total <= 0:
        return np.nan
    probs = hist[hist > 0] / total
    return float(-(probs * np.log(probs + 1e-12)).sum())


def _approx_entropy(x: np.ndarray, m: int = 2, r_scale: float = 0.2) -> float:
    finite = x[np.isfinite(x)]
    n = finite.size
    if n < m + 2:
        return np.nan
    r = r_scale * np.std(finite)
    if r < 1e-12:
        return np.nan

    def _phi(order: int) -> float:
        count = n - order + 1
        if count <= 1:
            return np.nan
        templates = np.lib.stride_tricks.sliding_window_view(finite, order)
        # Chebyshev distance counts
        matches = 0.0
        for i in range(count):
            diff = np.max(np.abs(templates - templates[i]), axis=1)
            matches += np.sum(diff <= r)
        return np.log((matches + 1e-12) / (count * count))

    return float(_phi(m) - _phi(m + 1))


def _sample_entropy(x: np.ndarray, m: int = 2, r_scale: float = 0.2) -> float:
    finite = x[np.isfinite(x)]
    n = finite.size
    if n < m + 2:
        return np.nan
    r = r_scale * np.std(finite)
    if r < 1e-12:
        return np.nan

    def _count(order: int) -> float:
        templates = np.lib.stride_tricks.sliding_window_view(finite, order)
        count = templates.shape[0]
        total = 0.0
        for i in range(count - 1):
            diff = np.max(np.abs(templates[i + 1 :] - templates[i]), axis=1)
            total += np.sum(diff <= r)
        return total

    b = _count(m)
    a = _count(m + 1)
    if b <= 0 or a <= 0:
        return np.nan
    return float(-np.log(a / b))


def _central_moments(x: np.ndarray) -> tuple[float, float, float, float, float]:
    finite = x[np.isfinite(x)]
    if finite.size < 5:
        return (np.nan,) * 5
    mu = finite.mean()
    centered = finite - mu
    m2 = np.mean(centered**2)
    m3 = np.mean(centered**3)
    m4 = np.mean(centered**4)
    m5 = np.mean(centered**5)
    m6 = np.mean(centered**6)
    return float(m2), float(m3), float(m4), float(m5), float(m6)


def _cumulants(x: np.ndarray) -> tuple[float, float, float, float]:
    m2, m3, m4, m5, m6 = _central_moments(x)
    if not np.isfinite(m2):
        return (np.nan,) * 4
    # κ2=m2, κ3=m3, κ4=m4-3m2^2, κ5=m5-10 m3 m2, κ6 rough
    k2 = m2
    k3 = m3
    k4 = m4 - 3.0 * m2**2
    k5 = m5 - 10.0 * m3 * m2
    _ = m6  # reserved for potential κ6 extension
    return float(k2), float(k3), float(k4), float(k5)


def _jarque_bera(x: np.ndarray) -> float:
    finite = x[np.isfinite(x)]
    n = finite.size
    if n < 8:
        return np.nan
    m2, m3, m4, _, _ = _central_moments(finite)
    if m2 <= 1e-18:
        return np.nan
    s = m3 / (m2**1.5)
    k = m4 / (m2**2)
    return float(n / 6.0 * (s**2 + 0.25 * (k - 3.0) ** 2))


def _acf(x: np.ndarray, lag: int) -> float:
    if lag <= 0 or x.size <= lag + 2:
        return np.nan
    return _safe_corr(x[lag:], x[:-lag])


def _pacf_yw(x: np.ndarray, max_lag: int = 3) -> list[float]:
    finite = x[np.isfinite(x)]
    if finite.size < max_lag + 5:
        return [np.nan] * max_lag
    # Yule-Walker via Durbin-Levinson for small max_lag
    ac = np.array([1.0] + [_acf(finite, lag) for lag in range(1, max_lag + 1)], dtype=float)
    if not np.isfinite(ac).all():
        return [np.nan] * max_lag
    pacf = np.zeros(max_lag + 1)
    phi = np.zeros((max_lag + 1, max_lag + 1))
    pacf[1] = ac[1]
    phi[1, 1] = ac[1]
    for k in range(2, max_lag + 1):
        numer = ac[k] - np.sum(phi[k - 1, 1:k] * ac[1:k][::-1])
        denom = 1.0 - np.sum(phi[k - 1, 1:k] * ac[1:k])
        if abs(denom) < 1e-12:
            return [float(pacf[i]) if i > 0 else np.nan for i in range(1, max_lag + 1)]
        phi[k, k] = numer / denom
        for j in range(1, k):
            phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]
        pacf[k] = phi[k, k]
    return [float(pacf[lag]) for lag in range(1, max_lag + 1)]


def _variance_ratio(x: np.ndarray, q: int) -> float:
    finite = x[np.isfinite(x)]
    n = finite.size
    if n < q * 3:
        return np.nan
    var1 = np.var(finite, ddof=1)
    if var1 < 1e-18:
        return np.nan
    q_sum = np.lib.stride_tricks.sliding_window_view(finite, q).sum(axis=1)
    varq = np.var(q_sum, ddof=1)
    return float(varq / (q * var1))


def _fft_band_energies(x: np.ndarray) -> tuple[float, float, float, float]:
    finite = x[np.isfinite(x)]
    n = finite.size
    if n < 16:
        return (np.nan,) * 4
    centered = finite - finite.mean()
    spectrum = np.abs(np.fft.rfft(centered)) ** 2
    if spectrum.sum() <= 0:
        return (np.nan,) * 4
    freqs = np.fft.rfftfreq(n)
    # exclude DC
    spectrum = spectrum.copy()
    spectrum[0] = 0.0
    total = spectrum.sum()
    if total <= 0:
        return (np.nan,) * 4
    low = spectrum[(freqs > 0) & (freqs <= 1 / 8)].sum() / total
    mid = spectrum[(freqs > 1 / 8) & (freqs <= 1 / 4)].sum() / total
    high = spectrum[freqs > 1 / 4].sum() / total
    peak = float(freqs[int(np.argmax(spectrum))])
    return float(low), float(mid), float(high), peak


def _hurst_rs(x: np.ndarray) -> float:
    finite = x[np.isfinite(x)]
    n = finite.size
    if n < 20:
        return np.nan
    # classic R/S on single window: compare sub-period scales
    lags = [4, 8, 16]
    rs_vals = []
    lag_vals = []
    for lag in lags:
        if lag >= n:
            continue
        chunks = n // lag
        if chunks < 2:
            continue
        values = []
        for i in range(chunks):
            seg = finite[i * lag : (i + 1) * lag]
            mean = seg.mean()
            dev = np.cumsum(seg - mean)
            r = dev.max() - dev.min()
            s = seg.std(ddof=1)
            if s > 1e-12:
                values.append(r / s)
        if values:
            rs_vals.append(np.mean(values))
            lag_vals.append(lag)
    if len(rs_vals) < 2:
        return np.nan
    coeffs = np.polyfit(np.log(lag_vals), np.log(rs_vals), 1)
    return float(coeffs[0])


def _higuchi_fd(x: np.ndarray, k_max: int = 6) -> float:
    finite = x[np.isfinite(x)]
    n = finite.size
    if n < k_max * 4:
        return np.nan
    lk = []
    ks = []
    for k in range(1, k_max + 1):
        lengths = []
        for m in range(k):
            idx = np.arange(m, n, k)
            if idx.size < 2:
                continue
            diff = np.abs(np.diff(finite[idx]))
            norm = ((n - 1) / (k * (idx.size - 1))) if idx.size > 1 else np.nan
            lengths.append(diff.sum() * norm / k)
        if lengths:
            lk.append(np.mean(lengths))
            ks.append(k)
    if len(lk) < 2:
        return np.nan
    coeffs = np.polyfit(np.log(ks), np.log(lk), 1)
    return float(-coeffs[0])


def _ks_vs_normal(x: np.ndarray) -> float:
    finite = x[np.isfinite(x)]
    if finite.size < 16 or scipy_stats is None:
        return np.nan
    mu = finite.mean()
    sigma = finite.std(ddof=1)
    if sigma < 1e-12:
        return np.nan
    standardized = (finite - mu) / sigma
    stat = scipy_stats.kstest(standardized, "norm").statistic
    return float(stat)


def _binned_mutual_information(x: np.ndarray, y: np.ndarray, bins: int = 8) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < bins * 2:
        return np.nan
    c_xy = np.histogram2d(x, y, bins=bins)[0]
    p_xy = c_xy / c_xy.sum()
    p_x = p_xy.sum(axis=1)
    p_y = p_xy.sum(axis=0)
    outer = np.outer(p_x, p_y)
    nz = p_xy > 0
    return float(np.sum(p_xy[nz] * np.log((p_xy[nz] + 1e-12) / (outer[nz] + 1e-12))))


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 8:
        return np.nan
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    return _safe_corr(rx, ry)


def _kendall(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    n = x.size
    if n < 8:
        return np.nan
    # O(n^2) but window-limited
    concordant = 0
    discordant = 0
    for i in range(n - 1):
        dx = x[i + 1 :] - x[i]
        dy = y[i + 1 :] - y[i]
        prod = dx * dy
        concordant += np.sum(prod > 0)
        discordant += np.sum(prod < 0)
    denom = concordant + discordant
    if denom == 0:
        return np.nan
    return float((concordant - discordant) / denom)


def _hilbert_features(x: np.ndarray) -> tuple[float, float, float]:
    finite = x[np.isfinite(x)]
    if finite.size < 16 or hilbert is None:
        return (np.nan,) * 3
    analytic = hilbert(finite - finite.mean())
    amplitude = np.abs(analytic)
    phase = np.unwrap(np.angle(analytic))
    inst_freq = np.diff(phase)
    return (
        float(amplitude[-1]),
        float(phase[-1]),
        float(inst_freq[-1] if inst_freq.size else np.nan),
    )


def _rolling_apply_1d(
    series: pd.Series,
    window: int,
    func,
    *,
    min_periods: int | None = None,
    stride: int = 1,
) -> pd.Series:
    min_periods = min_periods or max(8, window // 2)
    values = series.to_numpy(dtype=float)
    out = np.full(values.shape[0], np.nan, dtype=float)
    start = window - 1
    for idx in range(start, values.shape[0], max(1, stride)):
        chunk = values[idx - window + 1 : idx + 1]
        if np.isfinite(chunk).sum() < min_periods:
            continue
        out[idx] = func(chunk)
    result = pd.Series(out, index=series.index)
    if stride > 1:
        result = result.ffill(limit=stride - 1)
    return result


def _rolling_apply_2d(
    a: pd.Series,
    b: pd.Series,
    window: int,
    func,
    *,
    min_periods: int | None = None,
    stride: int = 1,
) -> pd.Series:
    min_periods = min_periods or max(8, window // 2)
    x = a.to_numpy(dtype=float)
    y = b.to_numpy(dtype=float)
    out = np.full(x.shape[0], np.nan, dtype=float)
    start = window - 1
    for idx in range(start, x.shape[0], max(1, stride)):
        xa = x[idx - window + 1 : idx + 1]
        yb = y[idx - window + 1 : idx + 1]
        if np.isfinite(xa).sum() < min_periods:
            continue
        out[idx] = func(xa, yb)
    result = pd.Series(out, index=a.index)
    if stride > 1:
        result = result.ffill(limit=stride - 1)
    return result


def build_higher_math_features(
    frame: pd.DataFrame,
    *,
    windows: Sequence[int] = MATH_WINDOWS,
    log_return: pd.Series | None = None,
    log_volume: pd.Series | None = None,
) -> pd.DataFrame:
    """Causal higher-math / information-theoretic features on closed candles."""
    if log_return is None:
        log_return = np.log(frame["close"]).diff()
    if log_volume is None:
        log_volume = np.log1p(frame["volume"])

    features: dict[str, pd.Series] = {}
    for window in windows:
        # Stride keeps causal rolling stats tractable on multi-year hourly data.
        light_stride = max(2, window // 16)
        heavy_stride = max(8, window // 8)

        features[f"entropy_shannon_{window}"] = _rolling_apply_1d(
            log_return,
            window,
            _shannon_entropy,
            min_periods=max(10, window // 2),
            stride=light_stride,
        )
        # Approximate/sample entropy are O(W^2) per step — stride heavily.
        if window in {24, 48}:
            features[f"entropy_approx_{window}"] = _rolling_apply_1d(
                log_return,
                window,
                _approx_entropy,
                min_periods=window,
                stride=heavy_stride,
            )
            features[f"entropy_sample_{window}"] = _rolling_apply_1d(
                log_return,
                window,
                _sample_entropy,
                min_periods=window,
                stride=heavy_stride,
            )

        def _k3(arr: np.ndarray) -> float:
            return _cumulants(arr)[1]

        def _k4(arr: np.ndarray) -> float:
            return _cumulants(arr)[2]

        def _k5(arr: np.ndarray) -> float:
            return _cumulants(arr)[3]

        features[f"cumulant_k3_{window}"] = _rolling_apply_1d(
            log_return, window, _k3, stride=light_stride
        )
        features[f"cumulant_k4_{window}"] = _rolling_apply_1d(
            log_return, window, _k4, stride=light_stride
        )
        features[f"cumulant_k5_{window}"] = _rolling_apply_1d(
            log_return, window, _k5, stride=light_stride
        )
        features[f"jb_stat_{window}"] = _rolling_apply_1d(
            log_return, window, _jarque_bera, stride=light_stride
        )

        def _pacf1(arr: np.ndarray) -> float:
            return _pacf_yw(arr, 3)[0]

        def _pacf2(arr: np.ndarray) -> float:
            return _pacf_yw(arr, 3)[1]

        def _pacf3(arr: np.ndarray) -> float:
            return _pacf_yw(arr, 3)[2]

        features[f"pacf_1_{window}"] = _rolling_apply_1d(
            log_return, window, _pacf1, stride=light_stride
        )
        features[f"pacf_2_{window}"] = _rolling_apply_1d(
            log_return, window, _pacf2, stride=light_stride
        )
        features[f"pacf_3_{window}"] = _rolling_apply_1d(
            log_return, window, _pacf3, stride=light_stride
        )

        features[f"varratio_2_{window}"] = _rolling_apply_1d(
            log_return, window, lambda arr: _variance_ratio(arr, 2), stride=light_stride
        )
        features[f"varratio_4_{window}"] = _rolling_apply_1d(
            log_return, window, lambda arr: _variance_ratio(arr, 4), stride=light_stride
        )

        def _fft_low(arr: np.ndarray) -> float:
            return _fft_band_energies(arr)[0]

        def _fft_mid(arr: np.ndarray) -> float:
            return _fft_band_energies(arr)[1]

        def _fft_high(arr: np.ndarray) -> float:
            return _fft_band_energies(arr)[2]

        def _fft_peak(arr: np.ndarray) -> float:
            return _fft_band_energies(arr)[3]

        features[f"fft_low_{window}"] = _rolling_apply_1d(
            log_return, window, _fft_low, stride=light_stride
        )
        features[f"fft_mid_{window}"] = _rolling_apply_1d(
            log_return, window, _fft_mid, stride=light_stride
        )
        features[f"fft_high_{window}"] = _rolling_apply_1d(
            log_return, window, _fft_high, stride=light_stride
        )
        features[f"fft_peak_{window}"] = _rolling_apply_1d(
            log_return, window, _fft_peak, stride=light_stride
        )

        features[f"hurst_{window}"] = _rolling_apply_1d(
            log_return, window, _hurst_rs, stride=heavy_stride
        )
        features[f"fractal_higuchi_{window}"] = _rolling_apply_1d(
            log_return, window, _higuchi_fd, stride=heavy_stride
        )
        features[f"ks_norm_{window}"] = _rolling_apply_1d(
            log_return, window, _ks_vs_normal, stride=light_stride
        )

        features[f"mi_ret_vol_{window}"] = _rolling_apply_2d(
            log_return,
            log_volume,
            window,
            _binned_mutual_information,
            stride=heavy_stride,
        )
        features[f"copula_spearman_ret_vol_{window}"] = _rolling_apply_2d(
            log_return, log_volume, window, _spearman, stride=heavy_stride
        )
        # Kendall is O(W^2); keep only moderate windows.
        if window <= 48:
            features[f"copula_kendall_ret_vol_{window}"] = _rolling_apply_2d(
                log_return, log_volume, window, _kendall, stride=heavy_stride
            )

        def _h_amp(arr: np.ndarray) -> float:
            return _hilbert_features(arr)[0]

        def _h_phase(arr: np.ndarray) -> float:
            return _hilbert_features(arr)[1]

        def _h_freq(arr: np.ndarray) -> float:
            return _hilbert_features(arr)[2]

        features[f"hilbert_amp_{window}"] = _rolling_apply_1d(
            log_return, window, _h_amp, stride=light_stride
        )
        features[f"hilbert_phase_{window}"] = _rolling_apply_1d(
            log_return, window, _h_phase, stride=light_stride
        )
        features[f"hilbert_freq_{window}"] = _rolling_apply_1d(
            log_return, window, _h_freq, stride=light_stride
        )

    # Linear-regression residual volatility: detrended vol of log-price and log-return.
    log_price = np.log(frame["close"].astype(float))
    for window in LR_VOL_WINDOWS:
        stride = max(1, window // 16)
        features[f"lrvol_logprice_{window}"] = _rolling_apply_1d(
            log_price,
            window,
            _linreg_residual_vol,
            min_periods=max(5, window // 2),
            stride=stride,
        )
        features[f"lrvol_logret_{window}"] = _rolling_apply_1d(
            log_return,
            window,
            _linreg_residual_vol,
            min_periods=max(5, window // 2),
            stride=stride,
        )
        # Slope of the local linear trend (companion to residual vol).
        features[f"lrvol_slope_logprice_{window}"] = _rolling_apply_1d(
            log_price,
            window,
            _linreg_slope,
            min_periods=max(5, window // 2),
            stride=stride,
        )

    return pd.DataFrame(features, index=frame.index).replace([np.inf, -np.inf], np.nan)


def count_higher_math_features(windows: Sequence[int] = MATH_WINDOWS) -> int:
    n = 0
    for window in windows:
        n += 1  # shannon
        if window in {24, 48}:
            n += 2  # approx + sample
        n += 3  # cumulants k3/k4/k5
        n += 1  # jb
        n += 3  # pacf
        n += 2  # varratio
        n += 4  # fft
        n += 2  # hurst/fractal
        n += 1  # ks
        n += 2  # mi + spearman
        if window <= 48:
            n += 1  # kendall
        n += 3  # hilbert
    n += 3 * len(LR_VOL_WINDOWS)  # residual vols + slope
    return n
