"""Run after check.py. Only CFD development dates; no search or ETF holdout."""

import json
from time import perf_counter

import numpy as np
import torch
from market import HERE, prepare
from models import DEVICE, Entry, walk

RUNS = HERE / "runs"
KINDS = ("tcn", "ridge", "catboost", "tcn_no_attn", "tcn_no_har")


def main():
    start = perf_counter()
    RUNS.mkdir(exist_ok=True)
    days, x, net, cost = prepare()
    test = days.year >= 2020
    np.savez(RUNS / "market.npz", days=days.values[test], net=net[test], cost=cost[test])
    info = {
        "device": torch.cuda.get_device_name() if DEVICE.type == "cuda" else "cpu",
        "entry_parameters": sum(p.numel() for p in Entry(x.shape[-1]).parameters()),
        "days": int(test.sum()),
        "opportunities": int(test.sum() * x.shape[1]),
    }
    print(info, flush=True)
    for kind in KINDS:
        t = perf_counter()
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        q, wait, epochs = walk(days, x, net, kind)
        assert np.isfinite(q[test]).all() and np.isfinite(wait[test]).all()
        np.savez(RUNS / f"{kind}.npz", q=q[test], wait=wait[test], days=days.values[test])
        peak = torch.cuda.max_memory_allocated() if DEVICE.type == "cuda" else 0
        elapsed = round(perf_counter() - t, 2)
        info[kind] = {"seconds": elapsed, "peak_mib": round(peak / 2**20, 1), "epochs": epochs}
        info["total_seconds"] = round(perf_counter() - start, 2)
        (RUNS / "training.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(kind, elapsed, "s", info[kind]["peak_mib"], "MiB", flush=True)


if __name__ == "__main__":
    main()
