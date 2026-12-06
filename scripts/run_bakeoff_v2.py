"""Run bakeoff_v2 for every period and model under a shared CPU thread budget.

Tasks start strictly in queue order, so a large task is never starved by small ones.
Finished tasks (meta.json present) are skipped on restart.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

PERIODS = ("2022-23", "2023-24", "2024-25", "2025-26")
DATA = os.environ.get("BAKEOFF_DATA", "ohlc")
OUT = Path("artifacts/bakeoff_v2" if DATA == "ohlc" else "artifacts/bakeoff_close")
THREAD_BUDGET = 24
# model -> (optuna worker processes, torch threads per process)
RESOURCES = {
    "logreg": (1, 2),
    "knn": (1, 2),
    "hgb": (1, 4),
    "transformer": (4, 3),
    "patchtst": (2, 3),
    "lstm": (2, 3),
}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    queue = [
        (period, model)
        for model in RESOURCES
        for period in PERIODS
        if not (OUT / period / model / "meta.json").exists()
    ]
    running: list[tuple[subprocess.Popen[bytes], str, str, int]] = []
    while queue or running:
        for item in list(running):
            if item[0].poll() is not None:
                running.remove(item)
                log(f"finished {item[1]} {item[2]} code={item[0].returncode}")
        free = THREAD_BUDGET - sum(item[3] for item in running)
        while queue:
            period, model = queue[0]
            jobs, threads = RESOURCES[model]
            cost = jobs * threads
            if cost > free:
                break
            folder = OUT / period / model
            folder.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ)
            env.update(
                {
                    "PYTHONPATH": "scripts",
                    "PYTHONUNBUFFERED": "1",
                    "BAKEOFF_OUT": str(OUT),
                    "BAKEOFF_JOBS": str(jobs),
                    "BAKEOFF_THREADS": str(threads),
                    "OMP_NUM_THREADS": str(threads),
                    "MKL_NUM_THREADS": str(threads),
                }
            )
            stdout = open(folder / "run.log", "wb")  # noqa: SIM115
            stderr = open(folder / "run.err", "wb")  # noqa: SIM115
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "scripts/bakeoff_v2.py",
                    "run",
                    "--model",
                    model,
                    "--period",
                    period,
                ],
                env=env,
                stdout=stdout,
                stderr=stderr,
            )
            running.append((proc, period, model, cost))
            queue.pop(0)
            free -= cost
            log(f"started {period} {model} threads={cost} free={free}")
        time.sleep(30)
    log("all done")


if __name__ == "__main__":
    main()
