"""Finish the open checks: no cross-attention, and the edge of the search grid."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import RUN_DIR, Config  # noqa: E402
from search import _every, walk  # noqa: E402
from train import fit_stopped, make_model  # noqa: E402

from data import iter_samples, load_panel, split_bounds  # noqa: E402

# Current winner sits on these edges: batch 512, width 512, heads 2, layers 1.
EDGE = (
    {"d_model": 1024, "n_heads": 2, "batch": 512},
    {"d_model": 1024, "n_heads": 4, "batch": 512},
    {"d_model": 1024, "n_heads": 8, "batch": 512},
    {"d_model": 512, "n_heads": 1, "batch": 512},
    {"d_model": 512, "n_heads": 2, "batch": 1024},
    {"d_model": 1024, "n_heads": 8, "batch": 1024},
)


def main() -> None:
    cfg = Config()
    chosen = json.loads((RUN_DIR / "chosen_inaction_v2.json").read_text(encoding="utf-8"))
    print("loading bid and ask", flush=True)
    frame = load_panel(cfg)
    print(f"open minutes {len(frame)}", flush=True)

    print("walk without cross-attention", flush=True)
    walk(frame, cfg, chosen, tag="no_attention", cross_attention=False)

    samples = iter_samples(frame, replace(cfg, window=int(chosen["window"])), cfg.eval_stride)
    val_start, test_start = split_bounds(samples.index, cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for number, edge in enumerate(EDGE):
        trial_cfg = replace(
            cfg,
            window=int(chosen["window"]),
            stride=int(chosen["stride"]),
            batch=int(edge["batch"]),
            d_model=int(edge["d_model"]),
            n_heads=int(edge["n_heads"]),
            n_layers=int(chosen["n_layers"]),
            dropout=float(chosen["dropout"]),
            lr=float(chosen["lr"]),
            weight_decay=float(chosen["weight_decay"]),
        )
        train_at = _every(
            np.flatnonzero(samples.label_time < val_start),
            trial_cfg.stride // cfg.eval_stride,
        )
        val_at = np.flatnonzero(
            (samples.index >= val_start) & (samples.label_time < test_start)
        )
        torch.manual_seed(cfg.seed + 100 + number)
        model = make_model(trial_cfg).to(device)
        try:
            report, best_epoch = fit_stopped(model, samples, train_at, val_at, trial_cfg, device)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            torch.cuda.empty_cache()
            print(f"edge {edge} out of memory", flush=True)
            continue
        epoch = report["history"][best_epoch]
        row = {
            **edge,
            "best_epoch": best_epoch,
            "val_custom_bp": report["val_best_bp"],
            "val_se_bp": epoch["val_se_bp"],
            "val_raw_bp": epoch["raw_bp"],
            "val_activity": epoch["activity"],
        }
        rows.append(row)
        print(
            f"edge width {edge['d_model']} heads {edge['n_heads']} batch {edge['batch']} "
            f"custom {row['val_custom_bp']:.3f} raw {row['val_raw_bp']:.3f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    summary = {
        "baseline_val_custom_bp": chosen["val_custom_bp"],
        "baseline_val_raw_bp": chosen["val_raw_bp"],
        "edge": rows,
    }
    better = [row for row in rows if row["val_custom_bp"] > chosen["val_custom_bp"]]
    if better:
        winner = max(better, key=lambda row: row["val_custom_bp"])
        widened = dict(chosen)
        widened.update(
            {
                "d_model": winner["d_model"],
                "n_heads": winner["n_heads"],
                "batch": winner["batch"],
                "best_epoch": winner["best_epoch"],
                "val_custom_bp": winner["val_custom_bp"],
                "val_se_bp": winner["val_se_bp"],
                "val_raw_bp": winner["val_raw_bp"],
                "val_activity": winner["val_activity"],
            }
        )
        summary["edge_winner"] = widened
        print("edge winner beat the old validation score, walking the test", flush=True)
        walk(frame, cfg, widened, tag="edge")
    else:
        summary["edge_winner"] = None
        print("no edge config beat the old validation score", flush=True)
    (RUN_DIR / "continue_research.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
