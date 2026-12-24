"""The model picks its own entry minute and side inside the session.

At every checkpoint the network values three actions for each index, in units of
the session width and after costs: enter long, enter short, wait. The value of
waiting is what the model's own later decisions earned in training (optimal
stopping). It enters at the first checkpoint where the better side is worth more
than waiting and more than zero, so there is no entry time or threshold to choose.

    python session_entry/policy.py --check            planted-signal check
    python session_entry/policy.py --block dev        2020 onward
    python session_entry/policy.py --block clean      2016-2019, read once
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

import evidence as ev
from config import RUN_DIR
from range_model import ITransformerRange
from range_regression import NY, minute_channels

STEP = 15          # minutes between looks; the model decides which look to use
LAST = 30          # no entry later than this many minutes before the close
WINDOW = 256
N = ev.N
SEEDS = (0, 1, 2, 3, 4)
EPOCHS, PATIENCE, BATCH = 12, 3, 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def checkpoints(ses: pd.DataFrame) -> np.ndarray:
    """Row of each look, padded with -1. The trade opens one row later."""
    looks = [np.arange(s.start + STEP - 1, s.end - LAST, STEP) for s in ses.itertuples()]
    out = np.full((len(ses), max(map(len, looks))), -1)
    for i, r in enumerate(looks):
        out[i, : len(r)] = r
    return out


def widths(panel, ses, m, looks) -> tuple[np.ndarray, np.ndarray]:
    """HAR session width, and the barrier: HAR times the usual share still ahead at that clock time."""
    year = pd.DatetimeIndex(ses["day"]).year.to_numpy()
    real = np.maximum(np.maximum(m["up"], m["down"]), 1.0)
    feats = ev.width_features(m, False)
    har = np.full(real.shape, np.nan)
    for y in np.unique(year):
        train = year < y if (year < y).sum() >= 200 else year <= y
        har[year == y] = np.exp(ev.ols(feats, np.log(real), train))[year == y]
    local = panel["index"].tz_convert(NY)
    slot = ((np.asarray(local.hour) * 60 + np.asarray(local.minute) - 1080) % 1440) // STEP
    ahead = np.full((*looks.shape, N), np.nan)
    for i, s in enumerate(ses.itertuples()):
        hi = np.maximum.accumulate(panel["high"][s.start : s.end + 1][::-1], axis=0)[::-1]
        lo = np.minimum.accumulate(panel["low"][s.start : s.end + 1][::-1], axis=0)[::-1]
        r = looks[i][looks[i] >= 0] + 1
        px = panel["close"][r]
        ahead[i, : len(r)] = 1e4 * np.maximum(hi[r - s.start] / px - 1, 1 - lo[r - s.start] / px)
    share = ahead / har[:, None]
    slots = np.where(looks >= 0, slot[looks], -1)
    barrier = np.full(ahead.shape, np.nan)
    for y in np.unique(year):
        train = year < y if (year < y).sum() >= 200 else year <= y
        table = np.array([np.nanmedian(share[train][slots[train] == k]) if (slots[train] == k).any() else np.nan
                          for k in range(1440 // STEP)])
        table = pd.Series(table).interpolate(limit_direction="both").to_numpy()
        rows = year == y
        barrier[rows] = har[rows][:, None] * table[slots[rows]][..., None]
    return har, np.where(looks[..., None] >= 0, np.maximum(barrier, 5.0), np.nan)


def outcomes(panel, ses, looks, barrier) -> np.ndarray:
    """Net bp of [session, look, index, long/short]. A minute touching both barriers is a stop."""
    out = np.full((*looks.shape, N, 2), np.nan)
    far = 10**9
    for i, s in enumerate(ses.itertuples()):
        for j in range(N):
            hi, lo = panel["high"][: s.end + 1, j], panel["low"][: s.end + 1, j]
            for c, look in enumerate(looks[i]):
                if look < 0 or not np.isfinite(barrier[i, c, j]):
                    continue
                a = look + 1
                px, d = panel["close"][a, j], barrier[i, c, j] / 1e4
                up, dn = hi[a + 1 :] >= px * (1 + d), lo[a + 1 :] <= px * (1 - d)
                u = int(up.argmax()) if up.any() else far
                v = int(dn.argmax()) if dn.any() else far
                for k, (take, stop, side) in enumerate(((u, v, 1), (v, u, -1))):
                    if min(take, stop) == far:
                        row, move = s.end, side * (panel["close"][s.end, j] / px - 1)
                    else:
                        row, move = a + 1 + min(take, stop), (-d if stop <= take else d)
                    cost = 0.5e4 * (panel["spread"][a, j] + panel["spread"][row, j]) + ev.COMMISSION_BP
                    out[i, c, j, k] = 1e4 * move - cost
    return out


def tokens(panel, ses, m, looks, har) -> tuple[torch.Tensor, torch.Tensor]:
    """Minute series on the device and per-look slow tokens. Everything is known at the look."""
    close = pd.DataFrame(panel["close"])
    lr = np.log(close / close.shift(1))
    vol = (lr.rolling(1320, min_periods=1320).std() * 1e4).to_numpy()
    ctx = [(1e4 * (close / close.rolling(p, min_periods=p).mean() - 1)).to_numpy() / vol for p in ev.MA_PERIODS]
    ctx += [np.log((lr.rolling(s, min_periods=s).std() * 1e4).to_numpy() / vol) for s in (60, 336)]
    chan = minute_channels(panel)
    chan[:, N : 2 * N] = np.log(np.maximum(chan[:, N : 2 * N] * 1e4, 0.05))
    chan[:, 2 * N :] = np.log1p(np.maximum(chan[:, 2 * N :], 0))
    series = np.clip(np.concatenate([chan, *ctx], axis=1), -30, 30).astype(np.float32)
    slow = np.full((*looks.shape, 4 * N + 2), np.nan, dtype=np.float32)
    asym = ev.lag((m["up"] - m["down"]) / np.maximum(m["up"] + m["down"], 1))
    for i, s in enumerate(ses.itertuples()):
        r = looks[i][looks[i] >= 0]
        c, px0 = len(r), panel["close"][s.start]
        hi = np.maximum.accumulate(panel["high"][s.start : s.end + 1], axis=0)[r - s.start]
        lo = np.minimum.accumulate(panel["low"][s.start : s.end + 1], axis=0)[r - s.start]
        slow[i, :c] = np.concatenate([
            1e4 * (panel["close"][r] / px0 - 1) / har[i], 1e4 * (hi - lo) / px0 / har[i],
            np.broadcast_to(np.log(har[i]) - 4.5, (c, N)), np.broadcast_to(asym[i], (c, N)),
            ((r - s.start) / 700.0 - 1)[:, None], ((s.end - r) / 700.0 - 1)[:, None]], axis=1)
    return torch.from_numpy(series).to(DEVICE), torch.from_numpy(slow).to(DEVICE)


class Policy:
    """Data on the device plus fit and predict."""

    def __init__(self, series, slow, looks, reward):
        self.series, self.slow = series, slow
        self.looks = torch.from_numpy(looks).to(DEVICE)
        self.reward = torch.from_numpy(np.nan_to_num(reward).astype(np.float32)).to(DEVICE)
        cum = torch.cumsum((~torch.isfinite(series)).any(1).int(), 0)
        ok = (self.looks >= WINDOW) & torch.isfinite(slow).all(-1)
        ok &= torch.from_numpy(np.isfinite(reward).all((2, 3))).to(DEVICE)
        ok &= (cum[self.looks.clamp(min=0)] - cum[(self.looks - WINDOW).clamp(min=0)]) == 0
        self.ok = ok
        self.usable = ok.any(1).cpu().numpy()

    def values(self, model, rows, mu, sd) -> torch.Tensor:
        """[session, look, index, (long, short, wait)]; long and short are -inf where there is no look."""
        rows = torch.as_tensor(rows, device=DEVICE)
        ok = self.ok[rows]
        ends = self.looks[rows][ok]
        win = self.series[ends[:, None] + torch.arange(-WINDOW + 1, 1, device=DEVICE)]
        x = torch.cat([((win - mu) / sd).transpose(1, 2),
                       self.slow[rows][ok][:, :, None].expand(-1, -1, WINDOW)], dim=1)
        with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
            enter, wait = model.forward_parts(x)
        out = torch.full((*ok.shape, N, 3), -torch.inf, device=DEVICE)
        out[ok] = torch.cat([enter.float(), wait.float()[..., None]], -1)
        return out

    def loss(self, v, rows) -> tuple[torch.Tensor, torch.Tensor]:
        """Squared error of the two entry values, and of waiting against the model's own later result."""
        rows = torch.as_tensor(rows, device=DEVICE)
        ok, reward = self.ok[rows], self.reward[rows]
        with torch.no_grad():
            top, side = v[..., :2].max(-1)
            go = top > v[..., 2].clamp(min=0)
            gain = reward.gather(-1, side[..., None])[..., 0]
            later, target = torch.zeros_like(gain[:, 0]), torch.zeros_like(gain)
            for c in range(gain.shape[1] - 1, -1, -1):
                target[:, c] = later
                later = torch.where(go[:, c], gain[:, c], later)
        return ((v[ok][..., :2] - reward[ok]) ** 2).mean(), ((v[ok][..., 2] - target[ok]) ** 2).mean()

    def fit(self, train, seed):
        torch.manual_seed(seed)
        idx = np.flatnonzero(train & self.usable)
        cut = int(len(idx) * 0.85)
        fit_idx, held = idx[:cut], idx[cut:]
        a, b = int(self.looks[fit_idx[0]].max(0).values), int(self.looks[fit_idx[-1]].max())
        part = self.series[a:b:7]
        part = part[torch.isfinite(part).all(1)]
        mu, sd = part.mean(0), part.std(0).clamp(min=1e-3)
        model = ITransformerRange(WINDOW, n_tokens=self.series.shape[1] + self.slow.shape[2], n_assets=N,
                                  d_model=64, n_heads=4, n_layers=2, dropout=0.1).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
        rng = np.random.default_rng(seed)
        best, state, wait = -np.inf, None, 0
        for _ in range(EPOCHS):
            model.train()
            order = rng.permutation(fit_idx)
            for s in range(0, len(order), BATCH):
                rows = order[s : s + BATCH]
                opt.zero_grad(set_to_none=True)
                sum(self.loss(self.values(model, rows, mu, sd), rows)).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            score = -float(self.loss(self.predict(model, held, mu, sd), held)[0])
            if score > best:
                best, wait, state = score, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
        model.load_state_dict(state)
        return model, mu, sd

    @torch.no_grad()
    def predict(self, model, rows, mu, sd) -> torch.Tensor:
        model.eval()
        return torch.cat([self.values(model, rows[s : s + 32], mu, sd) for s in range(0, len(rows), 32)])


class Linear:
    """The same three values from a ridge on each index's own features. No seeds, no epochs."""

    GRID = (0.003, 0.03, 0.3, 3.0)

    def __init__(self, series, slow, looks, reward):
        base = Policy(series, slow, looks, reward)
        self.ok, self.usable = base.ok.cpu().numpy(), base.usable
        self.reward = np.nan_to_num(reward)
        at = np.maximum(looks, 0)
        n_ctx = len(ev.MA_PERIODS) + 2
        ctx = series[:, -n_ctx * N :].cpu().numpy()[at].reshape(*looks.shape, n_ctx, N)
        ret = torch.nan_to_num(series[:, :N]).double().cumsum(0).cpu().numpy()
        past = np.stack([ret[at] - ret[np.maximum(at - k, 0)] for k in (15, 60, 240)], 2)
        s = slow.cpu().numpy()
        own = np.concatenate([ctx, past, s[..., : 4 * N].reshape(*looks.shape, 4, N)], 2).transpose(0, 1, 3, 2)
        joint = np.broadcast_to(own.mean(2, keepdims=True), own.shape)
        gone, left = s[..., -2] + 1, s[..., -1] + 1
        day_part = (left * 700 <= 450).astype(float)                 # US cash hours
        clock = np.stack([gone, left, day_part, np.sin(np.pi * gone), np.cos(np.pi * gone)], -1)
        clock = np.broadcast_to(clock[:, :, None], (*looks.shape, N, clock.shape[-1]))
        which = np.broadcast_to(np.eye(N)[None, None], (*looks.shape, N, N))
        x = np.concatenate([own, joint, own * day_part[..., None, None], clock, which], -1)
        self.x = np.nan_to_num(x).astype(np.float32)

    def _ridge(self, rows, target, lam):
        """target is [session, look, index, output] aligned with rows."""
        ok = self.ok[rows]
        x, y = self.x[rows][ok].reshape(-1, self.x.shape[-1]).astype(float), target[ok].reshape(-1, target.shape[-1])
        mu, sd, my = x.mean(0), np.maximum(x.std(0), 1e-6), y.mean(0)
        z = np.clip((x - mu) / sd, -5, 5)
        coef = np.linalg.solve(z.T @ z / len(z) + lam * np.eye(z.shape[1]), z.T @ (y - my) / len(z))
        return mu, sd, my, coef

    def _apply(self, fit, rows):
        mu, sd, my, coef = fit
        return np.clip((self.x[rows] - mu) / sd, -5, 5) @ coef + my

    def fit(self, train, seed):
        idx = np.flatnonzero(train & self.usable)
        cut = int(len(idx) * 0.85)
        a, b = idx[:cut], idx[cut:]
        ok = self.ok[b]
        errors = [((self._apply(self._ridge(a, self.reward[a], lam), b)[ok] - self.reward[b][ok]) ** 2).mean()
                  for lam in self.GRID]
        lam = self.GRID[int(np.argmin(errors))]
        q = np.empty_like(self.reward[idx])                          # out-of-fold values for the waiting target
        for part in np.array_split(np.arange(len(idx)), 5):
            rest = np.setdiff1d(np.arange(len(idx)), part)
            q[part] = self._apply(self._ridge(idx[rest], self.reward[idx[rest]], lam), idx[part])
        top, side, ok = q.max(-1), q.argmax(-1), self.ok[idx]
        gain = np.take_along_axis(self.reward[idx], side[..., None], -1)[..., 0]
        wait = np.zeros_like(top)
        for _ in range(6):
            go = (top > np.maximum(wait, 0)) & ok[..., None]
            target, later = np.zeros_like(top), np.zeros_like(top[:, 0])
            for c in range(top.shape[1] - 1, -1, -1):
                target[:, c] = later
                later = np.where(go[:, c], gain[:, c], later)
            hold = self._ridge(idx, target[..., None], lam)
            wait = self._apply(hold, idx)[..., 0]
        print(f"  ridge {lam}", flush=True)
        return self._ridge(idx, self.reward[idx], lam), hold, None

    def predict(self, model, rows, hold, _):
        v = np.concatenate([self._apply(model, rows), self._apply(hold, rows)], -1)
        v[~self.ok[rows]] = -np.inf
        return torch.from_numpy(v)


def decide(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Entry look (-1 is a skip) and side (0 long, 1 short) for each session and index."""
    top = v[..., :2].max(-1)
    go = top > np.maximum(np.where(np.isfinite(v[..., 2]), v[..., 2], 0), 0)
    look = np.where(go.any(1), go.argmax(1), -1)
    at = np.take_along_axis(v[..., :2], np.maximum(look, 0)[:, None, :, None], axis=1)[:, 0]
    return look, at.argmax(-1)


def pick(net, look, side) -> np.ndarray:
    i, j = np.indices(look.shape)
    return np.where(look >= 0, net[i, np.maximum(look, 0), j, side], np.nan)


def report(name, days, net, har, p, seeds_p, looks, ses, rows) -> dict:
    look, side = decide(p)
    n, h = net[rows], har[rows]
    got = pick(n, look, side)
    zero = np.where(np.isfinite(got), got, 0.0)                      # a skip earns nothing
    first = pick(n, np.where(look >= 0, 0, -1), side)                # same side, no timing
    long0 = n[:, 0, :, 0]
    trades = np.isfinite(got)
    minute = looks[rows][np.arange(len(rows))[:, None], np.maximum(look, 0)] - ses["start"].to_numpy()[rows][:, None]
    out = {
        "sessions": len(rows), "trades": int(trades.sum()), "coverage": float(trades.mean()),
        "long": int((trades & (side == 0)).sum()), "short": int((trades & (side == 1)).sum()),
        "win": float((got[trades] > 0).mean()) if trades.any() else None,
        "net_bp_per_trade": ev.nw(ev.by_session(got)) if trades.any() else None,
        "R_per_session": ev.nw((zero / h).mean(1)),
        "long_bp": float(got[trades & (side == 0)].mean()) if (trades & (side == 0)).any() else None,
        "short_bp": float(got[trades & (side == 1)].mean()) if (trades & (side == 1)).any() else None,
        "timing_gain_bp": ev.nw(ev.by_session(got - first)) if trades.any() else None,
        "always_long_bp": ev.nw(ev.by_session(long0)), "always_long_R": ev.nw((long0 / h).mean(1)),
        "gain_over_always_long_R": ev.nw(((zero - long0) / h).mean(1)),
        "minute_quartiles": np.percentile(minute[trades], [25, 50, 75]).tolist() if trades.any() else None,
        "sum_bp": float(zero.sum()),
        "by_year": {int(y): [int(trades[days.year == y].sum()), round(float(zero[days.year == y].sum()), 0)]
                    for y in np.unique(days.year)},
        "seeds": [],
    }
    for q in seeds_p:
        lk, sd = decide(q)
        g = pick(n, lk, sd)
        out["seeds"].append([int(np.isfinite(g).sum()), round(float(np.nanmean(g)), 2) if np.isfinite(g).any() else None])
    print(f"\n=== {name}", json.dumps(out, ensure_ascii=False), flush=True)
    return out


def main(argv=None) -> tuple:
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", choices=("dev", "clean"))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--model", choices=("linear", "net"), default="linear")
    args = parser.parse_args(argv)
    panel = ev.load_panel()
    ses = ev.sessions_of(panel)
    m = ev.build(panel, ses)
    looks = checkpoints(ses)
    har, barrier = widths(panel, ses, m, looks)
    net = outcomes(panel, ses, looks, barrier)
    series, slow = tokens(panel, ses, m, looks, har)
    day = pd.DatetimeIndex(ses["day"])
    reward = net / har[:, None, :, None]
    print(f"sessions {len(ses)} looks {looks.shape[1]} mean cost-inclusive long {np.nanmean(net[..., 0]):+.2f} "
          f"short {np.nanmean(net[..., 1]):+.2f} bp", flush=True)
    if args.check:
        # A weak hint about the long-minus-short result is written into the asymmetry tokens.
        gap = np.nan_to_num(reward[..., 0] - reward[..., 1])
        noise = np.random.default_rng(0).standard_normal(gap.shape)
        slow[..., 3 * N : 4 * N] = torch.from_numpy((0.15 * gap / gap.std() + noise).astype(np.float32)).to(DEVICE)
    pol = (Linear if args.model == "linear" else Policy)(series, slow, looks, reward)
    names = ("check",) if args.check else ("dev", "burned") if args.block == "dev" else ("clean",)
    spans = {**ev.BLOCKS, "check": ev.BLOCKS["dev"]}
    first, last = spans[names[0]][0], spans[names[-1]][1]
    seeds = (0,) if args.model == "linear" else SEEDS[:2] if args.check else SEEDS
    p_all = np.full((len(seeds), *looks.shape, N, 3), -np.inf, dtype=np.float32)
    for year in range(pd.Timestamp(first).year, (pd.Timestamp(last) - pd.Timedelta(days=1)).year + 1):
        rows = np.flatnonzero((day.year == year) & (day >= first) & (day < last) & pol.usable)
        if not len(rows):
            continue
        train = np.asarray(day < pd.Timestamp(year, 1, 1))
        for k, seed in enumerate(seeds):
            p_all[k, rows] = pol.predict(*[(q := pol.fit(train, seed))[0], rows, q[1], q[2]]).cpu().numpy()
        print(f"year {year} train {int(train.sum())} forecast {len(rows)}", flush=True)
    result = {}
    for name in names:
        a, b = spans[name]
        rows = np.flatnonzero((day >= a) & (day < b) & pol.usable)
        result[name] = report(name, day[rows], net, har, p_all[:, rows].mean(0), p_all[:, rows], looks, ses, rows)
    tag = ("check" if args.check else args.block) + ("" if args.model == "linear" else "_net")
    (RUN_DIR / f"policy_{tag}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez_compressed(RUN_DIR / f"policy_{tag}_values.npz", day=ses["day"].to_numpy(), p=p_all)
    return result, day, m, har


if __name__ == "__main__":
    main()
