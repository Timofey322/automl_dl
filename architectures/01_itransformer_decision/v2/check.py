"""Run before the CFD pilot: deterministic mechanics and a learnable toy market."""

import numpy as np
import pandas as pd
import torch
from market import FEE, features, outcomes
from models import SCALE, Entry, candidate, choose, continuation, neural, wait_net, walk


def mechanics():
    # Entry bar hits both levels; its extremes precede execution and must be ignored.
    p = np.full((4, 5, 1), 100.0)
    high, low = p.copy(), p.copy()
    high[:, 1], low[:, 1] = 102, 98
    high[[0, 2], 2], low[[1, 2], 2] = 102, 98
    spread = np.full_like(p, 1e-4)
    spread[:, 2] = 3e-4
    net, cost = outcomes(p, high, low, spread, np.full((4, 1), 100.0))
    np.testing.assert_allclose(cost[:, 0, 0], [2 + FEE] * 3 + [1 + FEE])
    np.testing.assert_allclose(
        net[:, 0, 0] + cost[:, 0], [[100, -100], [-100, 100], [-100, -100], [0, 0]]
    )
    q = np.array([[[2, 1], [0, 3], [8, 1]], [[-1, -1], [0, 0], [1, 1]]], dtype=float)
    np.testing.assert_array_equal(continuation(q, q)[..., 0], [[3, 8, 0], [0, 0, 0]])
    np.testing.assert_array_equal(choose(q, [[3, 2, 9], [1, 1, 1]]), [[1, -1], [1, -1]])
    np.testing.assert_array_equal(candidate(q, 100)[:, -1], [0, -1])


def reference():
    """Check vectorized labels against sequential stop-first execution."""
    rng = np.random.default_rng(6)
    price = 100 + rng.normal(0, 0.2, (10, 120, 3)).cumsum(1)
    spread = rng.uniform(0.0001, 0.0004, price.shape)
    risk = rng.uniform(5, 200, (10, 3))
    high, low = price + 0.1, price - 0.1
    net, _ = outcomes(price, high, low, spread, risk)
    for day, t, j, side in np.ndindex(net.shape):
        entry = price[day, t + 1, j]
        direction = 1 if side == 0 else -1
        width = risk[day, j]
        for i in range(t + 2, price.shape[1]):
            moves = direction * 1e4 * (np.array([high[day, i, j], low[day, i, j]]) / entry - 1)
            if min(moves) <= -width:
                change = -width
                break
            if max(moves) >= width:
                change = width
                break
        else:
            change = direction * 1e4 * (price[day, -1, j] / entry - 1)
        cost = 5e3 * (spread[day, t + 1, j] + spread[day, i, j]) + FEE
        assert abs(net[day, t, j, side] - (change - cost)) < 0.0001


def causality():
    rng = np.random.default_rng(7)
    p = 100 + rng.normal(0, 0.1, (3, 90, 3))
    model = Entry(8).eval()

    def predict():
        x = features(p, p + 0.1, p - 0.1, np.full_like(p, 0.0002), np.full((3, 3), 4.5))
        with torch.no_grad():
            return model(torch.from_numpy(x))[:, :45].numpy()

    before = predict()
    p[:, 45:] *= 1.5
    np.testing.assert_allclose(predict(), before)


def deferred_entry():
    """Isolate the wait learner: a positive first offer is sometimes worth declining."""
    rng = np.random.default_rng(28)
    n, split = 1600, 1200
    later = rng.integers(0, 2, n).astype(bool)
    offers = np.full((n, 2, 2), -10, dtype="float32")
    offers[:, 0, 0] = 20
    offers[later, 1, 1] = 60
    # A known regime flag, not the next quote, distinguishes the two markets.
    state = np.zeros((n, 2, 3), dtype="float32")
    state[:, 0, 0] = np.where(later, 1, -1)
    state[:, :, 1:] = offers / SCALE
    target = continuation(offers, offers)
    preds, _ = neural(state, target, split, n, wait_net)
    when, action = choose(offers[split:], preds.mean(0)[..., 0])
    accuracy = ((when == later[split:]) & (action == later[split:])).mean()
    print(f"wait test: correct immediate/deferred decisions={accuracy:.3f}")
    assert accuracy > 0.95


def toy():
    # A visible pulse on one asset; 1/3 days have no signal. Wrong trades cost money.
    rng = np.random.default_rng(100)
    n, t = 1200, 32
    dates = pd.to_datetime(np.repeat(["2018", "2019", "2020"], [600, 300, 300]))
    x = rng.normal(0, 0.05, (n, t, 3, 8)).astype("float32")
    y = np.full((n, t, 6), -12, dtype="float32")
    rows = np.arange(n)[np.arange(n) % 3 != 0]
    minute = rng.integers(3, t, len(rows))
    action = rng.integers(0, 6, len(rows))
    x[rows, minute, action // 2, 0] = np.where(action % 2, -4, 4)
    y[rows, minute, action] = 70
    q, w, _ = walk(dates, x, y, "tcn")
    when, side = choose(q, w)
    test = rows >= 900
    k = rows[test]
    hit = ((side[k] == action[test]) & (when[k] == minute[test])).mean()
    skip = (side[900::3] == -1).mean()
    print(f"toy: correct time/asset/side={hit:.3f}, correct skips={skip:.3f}", flush=True)
    assert hit > 0.9 and skip > 0.9


if __name__ == "__main__":
    mechanics()
    reference()
    causality()
    deferred_entry()
    toy()
