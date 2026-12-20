import math

import numpy as np
import pandas as pd
import pytest

from automl_dl.backtest import (
    barrier_outcomes,
    benjamini_hochberg,
    bootstrap_mean_test,
    close_barrier_outcomes,
    holm,
    make_signal,
    path_trade_outcomes,
    simulate,
    stationary_bootstrap_indices,
)


def frame_from(bars: list[tuple[float, float, float, float]], atr: float = 1.0) -> pd.DataFrame:
    """Bars are (open, high, low, close); ATR is constant."""
    frame = pd.DataFrame(bars, columns=["open", "high", "low", "close"])
    frame["atr"] = atr
    return frame


def test_take_profit_first_for_long_is_stop_for_short() -> None:
    frame = frame_from(
        [
            (100, 100, 100, 100),
            (100, 100.5, 99.5, 100),
            (100, 102.5, 99.8, 102),
            (102, 102, 102, 102),
        ]
    )
    out = barrier_outcomes(frame, k=2.0, horizon=3)
    assert out.label[0] == 1
    assert out.offset[0] == 2
    assert out.long_ret[0] == pytest.approx(math.log(102 / 100))
    assert out.short_ret[0] == pytest.approx(math.log(100 / 102))


def test_stop_first_for_long_is_take_for_short() -> None:
    frame = frame_from([(100, 100, 100, 100), (100, 100.2, 97.5, 98), (98, 98, 98, 98)])
    out = barrier_outcomes(frame, k=2.0, horizon=2)
    assert out.label[0] == -1
    assert out.offset[0] == 1
    assert out.long_ret[0] == pytest.approx(math.log(98 / 100))
    assert out.short_ret[0] == pytest.approx(math.log(100 / 98))


def test_both_barriers_in_one_bar_books_the_stop_for_both_sides() -> None:
    frame = frame_from([(100, 100, 100, 100), (100, 103, 97, 100), (100, 100, 100, 100)])
    out = barrier_outcomes(frame, k=2.0, horizon=2)
    assert out.label[0] == 0
    assert out.long_ret[0] == pytest.approx(math.log(98 / 100))
    assert out.short_ret[0] == pytest.approx(math.log(100 / 102))


def test_close_path_fills_at_first_price_beyond_barrier() -> None:
    close = np.array([100.0, 101.0, 102.5, 98.9, 100.0])
    out = close_barrier_outcomes(close, np.full(5, 1.0), k=2.0, horizon=3)
    assert out.label[0] == 1
    assert out.offset[0] == 2
    assert out.long_ret[0] == pytest.approx(math.log(102.5 / 100))
    assert out.short_ret[0] == pytest.approx(math.log(100 / 102.5))
    assert out.label[1] == -1
    assert out.offset[1] == 2
    assert out.long_ret[1] == pytest.approx(math.log(98.9 / 101))


def test_close_path_without_touch_times_out() -> None:
    close = np.array([100.0, 101.0, 99.5, 100.5, 100.0])
    out = close_barrier_outcomes(close, np.full(5, 1.0), k=2.0, horizon=3)
    assert out.label[0] == 0
    assert out.offset[0] == 3
    assert out.long_ret[0] == pytest.approx(math.log(100.5 / 100))
    assert np.isnan(out.label[-3:]).all()


def test_path_trade_outcomes_first_touch_and_timeout() -> None:
    close = np.array([100.0, 100.5, 99.0, 103.0, 101.0, 100.0, 100.0])
    width = np.full(3, math.log(1.02))
    ret, offset = path_trade_outcomes(close, np.array([0, 1, 4]), width, horizon=2)
    assert ret[0] == pytest.approx(math.log(99 / 100))
    assert offset[0] == 2
    assert ret[1] == pytest.approx(math.log(103 / 100.5))
    assert offset[1] == 2
    assert ret[2] == pytest.approx(math.log(100 / 101))
    assert offset[2] == 2


def test_path_trade_outcomes_jump_fills_at_observed_price_and_tail_is_nan() -> None:
    close = np.array([100.0, 110.0, 100.0, 100.0])
    ret, offset = path_trade_outcomes(
        close, np.array([0, 2]), np.full(2, math.log(1.02)), horizon=2
    )
    assert ret[0] == pytest.approx(math.log(1.1))
    assert offset[0] == 1
    assert np.isnan(ret[1])


def test_gap_beyond_barrier_fills_at_open() -> None:
    frame = frame_from([(100, 100, 100, 100), (95, 96, 94, 95), (95, 95, 95, 95)])
    out = barrier_outcomes(frame, k=2.0, horizon=2)
    assert out.label[0] == -1
    assert out.long_ret[0] == pytest.approx(math.log(95 / 100))
    assert out.short_ret[0] == pytest.approx(math.log(100 / 95))


def test_timeout_closes_at_horizon_close() -> None:
    frame = frame_from([(100, 100, 100, 100), (100, 101, 99, 100.5), (100.5, 101, 100, 101)])
    out = barrier_outcomes(frame, k=2.0, horizon=2)
    assert out.label[0] == 0
    assert out.offset[0] == 2
    assert out.long_ret[0] == pytest.approx(math.log(101 / 100))
    assert out.short_ret[0] == pytest.approx(-math.log(101 / 100))


def test_tail_and_missing_atr_have_no_outcome() -> None:
    frame = frame_from([(100, 100, 100, 100)] * 5)
    frame.loc[1, "atr"] = np.nan
    out = barrier_outcomes(frame, k=1.0, horizon=2)
    assert np.isfinite(out.label[0])
    assert np.isnan(out.label[1])
    assert np.isnan(out.label[3:]).all()
    assert np.isnan(out.long_ret[3:]).all()


def test_barriers_scale_with_atr() -> None:
    bars = [(100, 100, 100, 100), (100, 101.5, 99.9, 101), (101, 101, 101, 101)]
    assert barrier_outcomes(frame_from(bars, atr=1.0), k=1.0, horizon=2).label[0] == 1
    assert barrier_outcomes(frame_from(bars, atr=2.0), k=1.0, horizon=2).label[0] == 0


def test_make_signal_threshold_and_sides() -> None:
    prob = np.array([[0.1, 0.2, 0.7], [0.7, 0.2, 0.1], [0.3, 0.4, 0.3]])
    atr = np.full(3, 0.01)
    assert make_signal(prob, atr, 2.0, 0.005).tolist() == [1, -1, 0]
    assert make_signal(prob, atr, 2.0, 0.02).tolist() == [0, 0, 0]
    assert make_signal(prob, atr, 2.0, 0.005, "long").tolist() == [1, 0, 0]
    assert make_signal(prob, atr, 2.0, 0.005, "short").tolist() == [0, -1, 0]
    with pytest.raises(ValueError):
        make_signal(prob, atr, 2.0, 0.005, "sideways")


def test_simulate_one_position_at_a_time() -> None:
    signal = np.array([1, 1, -1, 0, 1, 1])
    long_ret = np.array([0.02, 0.03, 0.01, 0.0, -0.01, np.nan])
    short_ret = -long_ret
    offset = np.array([2, 1, 1, 1, 1, 1])
    entries, sides, rets = simulate(signal, long_ret, short_ret, offset, cost=0.001)
    # Row 1 is inside the first trade; row 2 is its exit bar and may enter again.
    assert entries.tolist() == [0, 2, 4]
    assert sides.tolist() == [1, -1, 1]
    assert rets == pytest.approx([0.019, -0.011, -0.011])


def test_simulate_without_signals_is_empty() -> None:
    entries, sides, rets = simulate(
        np.zeros(4, dtype=np.int64), np.zeros(4), np.zeros(4), np.ones(4, dtype=np.int64), 0.001
    )
    assert len(entries) == len(sides) == len(rets) == 0


def test_stationary_bootstrap_indices_are_valid() -> None:
    paths = stationary_bootstrap_indices(50, 5.0, 200, np.random.default_rng(0))
    assert paths.shape == (200, 50)
    assert paths.min() >= 0 and paths.max() < 50
    steps = np.diff(paths, axis=1)
    continued = (steps == 1) | (steps == -49)
    assert 0.7 < continued.mean() < 0.9


def test_bootstrap_detects_positive_mean_and_not_noise() -> None:
    rng = np.random.default_rng(1)
    strong = rng.normal(0.01, 0.02, 500)
    noise = rng.normal(0.0, 0.02, 500)
    result = bootstrap_mean_test(np.column_stack([strong, noise]), draws=2000)
    p = result["p_value"]
    assert isinstance(p, np.ndarray)
    assert p[0] < 0.01
    assert p[1] > 0.05
    assert float(result["reality_check_p"]) < 0.01


def test_reality_check_is_not_fooled_by_many_noise_strategies() -> None:
    rng = np.random.default_rng(2)
    noise = rng.normal(0.0, 0.02, (300, 40))
    result = bootstrap_mean_test(noise, draws=2000)
    assert float(result["reality_check_p"]) > 0.05


def test_holm_and_bh_adjustments() -> None:
    p = np.array([0.01, 0.04, 0.03, 0.20])
    assert holm(p) == pytest.approx([0.04, 0.09, 0.09, 0.20])
    assert benjamini_hochberg(p) == pytest.approx([0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.20])
    assert (holm(p) >= p).all()
    assert (benjamini_hochberg(p) <= holm(p) + 1e-12).all()
