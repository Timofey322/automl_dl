"""Run the PnL bake-off on several test years with a shared CPU thread budget."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

PERIODS = {
    "2023": "2023-11-15 07:00",
    "2024": "2024-11-15 07:00",
    "2025": "2025-11-15 07:00",
}
ROOT = Path("artifacts/pnl_bakeoff_periods")
THREAD_BUDGET = 24
# model -> (optuna worker processes, torch threads per process)
RESOURCES = {
    "logreg": (1, 2),
    "knn": (1, 2),
    "hgb": (1, 2),
    "transformer": (3, 4),
    "lstm": (2, 3),
    "patchtst": (2, 3),
}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    queue = [(period, model) for model in RESOURCES for period in PERIODS]
    queue = [
        task
        for task in queue
        if not (ROOT / task[0] / task[1] / "meta.json").exists()
    ]
    running: list[tuple[subprocess.Popen[bytes], str, str, int]] = []
    while queue or running:
        for proc, period, model, cost in list(running):
            if proc.poll() is not None:
                running.remove((proc, period, model, cost))
                log(f"finished {period} {model} code={proc.returncode}")
        free = THREAD_BUDGET - sum(item[3] for item in running)
        for period, model in list(queue):
            jobs, threads = RESOURCES[model]
            cost = jobs * threads
            if cost > free:
                continue
            out = ROOT / period
            (out / "logs").mkdir(parents=True, exist_ok=True)
            env = dict(os.environ)
            env.update(
                {
                    "PYTHONPATH": "scripts",
                    "PYTHONUNBUFFERED": "1",
                    "BAKEOFF_OUT": str(out),
                    "BAKEOFF_TEST_END": PERIODS[period],
                    "BAKEOFF_JOBS": str(jobs),
                    "BAKEOFF_THREADS": str(threads),
                    "OMP_NUM_THREADS": str(threads),
                    "MKL_NUM_THREADS": str(threads),
                }
            )
            stdout = open(out / "logs" / f"{model}.log", "wb")  # noqa: SIM115
            stderr = open(out / "logs" / f"{model}.err", "wb")  # noqa: SIM115
            proc = subprocess.Popen(
                [sys.executable, "scripts/pnl_bakeoff.py", "run", "--model", model],
                env=env,
                stdout=stdout,
                stderr=stderr,
            )
            running.append((proc, period, model, cost))
            queue.remove((period, model))
            free -= cost
            log(f"started {period} {model} threads={cost} free={free}")
        time.sleep(30)
    log("all periods done")


if __name__ == "__main__":
    main()
