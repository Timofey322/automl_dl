"""One causal pass per session; independent portfolio continuation regression."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = range(5)
SCALE = 100.0


class Entry(nn.Module):
    def __init__(self, features, attention=True, width=32, dropout=0.1):
        super().__init__()
        heads = 4 if width % 4 == 0 else 2
        self.width = width
        self.input = nn.Linear(features, width)
        self.layers = nn.ModuleList(
            nn.Conv1d(width, width, 3, dilation=d) for d in (1, 2, 4, 8, 16)
        )
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(width)
        self.attention = (
            nn.MultiheadAttention(width, heads, batch_first=True) if attention else None
        )
        self.head = nn.Linear(width + features, 2)
        nn.init.normal_(self.head.weight, std=0.005)
        nn.init.constant_(self.head.bias, -0.025)

    def forward(self, x):
        b, t, a, _ = x.shape
        w = self.width
        h = self.input(x).permute(0, 2, 3, 1).reshape(b * a, w, t)
        for layer in self.layers:
            h = h + self.drop(F.gelu(layer(F.pad(h, (2 * layer.dilation[0], 0)))))
        h = h.view(b, a, w, t).permute(0, 3, 1, 2).reshape(b * t, a, w)
        h = self.norm(h)
        if self.attention is not None:
            h = h + self.attention(h, h, h, need_weights=False)[0]
        return self.head(torch.cat((h.view(b, t, a, w), x), -1)).flatten(2)


def wait_net(features, dropout=0.1):
    return nn.Sequential(
        nn.Linear(features, 32),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(32, 16),
        nn.GELU(),
        nn.Linear(16, 1),
    )


def neural(x, y, fit_end, end, build, seeds=SEEDS, lr=0.001, weight_decay=0.0, batch=48):
    """Chronological early stopping. No test targets transferred to the device."""
    split = int(0.85 * fit_end)
    xx = torch.as_tensor(x[:end], device=DEVICE)
    yy = torch.as_tensor(y[:fit_end], device=DEVICE) / SCALE
    preds, epochs = [], []

    @torch.no_grad()
    def predict(start, stop):
        model.eval()
        return torch.cat([model(part) for part in xx[start:stop].split(batch)])

    for seed in seeds:
        torch.manual_seed(seed)
        model = build(x.shape[-1]).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        best, epoch, state = np.inf, 0, None
        for e in range(1, 11):
            model.train()
            for ix in torch.randperm(split, device=DEVICE).split(batch):
                opt.zero_grad(set_to_none=True)
                F.mse_loss(model(xx[ix]), yy[ix]).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            error = F.mse_loss(predict(split, fit_end), yy[split:]).item()
            if error < best:
                best, epoch = error, e
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            elif e - epoch >= 2:
                break
        model.load_state_dict(state)
        epochs.append(epoch)
        preds.append(predict(fit_end, end).cpu().numpy() * SCALE)
    return np.stack(preds), epochs


def tabular(x, y, fit_end, end, kind):
    """Common design for ridge and trees; training moments only."""
    a = x[:fit_end].reshape(-1, x.shape[-1])
    b = y[:fit_end].reshape(-1, y.shape[-1])
    z = x[fit_end:end].reshape(-1, x.shape[-1])
    if kind == "ridge":
        mu, sd = a.mean(0, dtype=float), a.std(0, dtype=float).clip(min=1e-5)
        xm, ym = (a - mu) / sd, b.mean(0, dtype=float)
        coef = np.linalg.solve(xm.T @ xm + len(a) * 0.1 * np.eye(a.shape[1]), xm.T @ (b - ym))
        pred = (z - mu) / sd @ coef + ym
    else:
        from catboost import CatBoostRegressor

        reg = CatBoostRegressor(
            iterations=60,
            depth=4,
            learning_rate=0.05,
            random_seed=0,
            loss_function="MultiRMSE",
            verbose=False,
            thread_count=8,
            allow_writing_files=False,
        )
        reg.fit(a, b)
        pred = reg.predict(z)
    return pred.astype("float32").reshape((end - fit_end, *y.shape[1:]))


def tab_features(x):
    # Same observations; compress the 63-minute window for tabular regressors.
    runs = [x.reshape(*x.shape[:2], -1)]
    for window in (5, 20, 63):
        history = np.cumsum(x[..., :4], axis=1, dtype=float)
        history[:, window:] -= history[:, :-window].copy()
        history /= np.minimum(np.arange(1, x.shape[1] + 1), window)[None, :, None, None]
        runs.append(history.astype("float32").reshape(*x.shape[:2], -1))
    return np.concatenate(runs, -1)


def candidate(q, wait=0):
    """A tie is not actionable. At the last opportunity waiting is worth zero."""
    best = q.max(-1)
    unique = (q == best[..., None]).sum(-1) == 1
    cutoff = np.broadcast_to(np.maximum(0, wait), best.shape).copy()
    cutoff[:, -1] = 0
    return np.where(unique & (best > cutoff), q.argmax(-1), -1)


def continuation(q, net):
    action = candidate(q)
    gains = np.take_along_axis(net, action[..., None], axis=-1)[..., 0]
    later = np.zeros(len(net), dtype="float32")
    target = np.empty_like(gains)
    for t in reversed(range(net.shape[1])):
        target[:, t] = later
        later = np.where(action[:, t] >= 0, gains[:, t], later)
    return target[..., None]


def choose(q, wait=0):
    actions = candidate(q, wait)
    first = (actions >= 0).argmax(1)
    side = actions[np.arange(len(q)), first]
    return np.where(side >= 0, first, -1), side


def walk(days, x, net, kind, start=2019):
    """Only prior out-of-year predictions feed the wait learner."""
    dl = kind.startswith("tcn")
    if kind == "tcn_no_har":
        x = x[..., :-1].copy()
    inputs = x if dl else tab_features(x)
    features = x.reshape(*x.shape[:2], -1)
    first = np.searchsorted(days.year, start)
    q = np.zeros_like(net)
    wait = np.zeros(net.shape[:2], dtype="float32")
    log = {}
    for year in range(start, days.year.max() + 1):
        left, right = np.searchsorted(days.year, [year, year + 1])
        if left == right:
            continue
        if dl:
            votes, epochs = neural(
                inputs, net, left, right, lambda n: Entry(n, attention=kind != "tcn_no_attn")
            )
            q[left:right] = votes.mean(0)
            log[str(year)] = {"entry": epochs}
        else:
            q[left:right] = tabular(inputs, net, left, right, kind)
        if year == start:
            continue
        target = continuation(q[first:left], net[first:left])
        state = np.concatenate([features[first:right], q[first:right] / SCALE], axis=-1)
        if dl:
            votes, epochs = neural(state, target, left - first, right - first, wait_net)
            wait[left:right] = votes.mean(0)[..., 0]
            log[str(year)]["wait"] = epochs
        else:
            wait[left:right] = tabular(state, target, left - first, right - first, kind)[..., 0]
    return q, wait, log
