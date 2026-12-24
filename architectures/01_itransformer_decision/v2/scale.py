"""Synthetic latency benchmark only. No retraining or return estimates."""

import json
from time import perf_counter

import numpy as np
import torch
from models import DEVICE, SCALE, SEEDS, Entry, wait_net
from pilot import RUNS


@torch.inference_mode()
def measure(assets):
    torch.manual_seed(0)
    x = torch.randn(1, 63, assets, 8, device=DEVICE)
    entries = [Entry(8).to(DEVICE).eval() for _ in SEEDS]
    waits = [wait_net(10 * assets).to(DEVICE).eval() for _ in SEEDS]

    def forward():
        values = torch.stack([m(x)[:, -1] for m in entries]).mean(0)
        inputs = torch.cat((x[:, -1].flatten(1), values), -1)
        wait = torch.stack([m(inputs) for m in waits]).mean(0)
        # Synchronize each observation and include the device-to-host result.
        return (torch.cat((values, wait), -1) * SCALE).cpu().numpy()

    for _ in range(15):
        forward()
    times = []
    for _ in range(100):
        start = perf_counter()
        forward()
        times.append(1000 * (perf_counter() - start))
    p50, p95 = np.percentile(times, [50, 95]).round(3).tolist()
    return {"p50_ms": p50, "p95_ms": p95}


if __name__ == "__main__":
    RUNS.mkdir(exist_ok=True)
    results = {n: measure(n) for n in (3, 4, 16, 64)}
    print(DEVICE, results)
    (RUNS / "scale.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
