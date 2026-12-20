"""Pick hyperparameters on the validation span, then walk the test 5% at a time.

The test is the last 20% of the calendar. It is not used to choose a trial.
After each 5% of that test, the chosen network trains one more epoch on every
bar whose label is already known, then scores the next 5%.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

import numpy as np
import optuna
import torch
from config import RUN_DIR, Config
from train import fit_stopped, make_model, run_epochs, score_rows

from data import Samples, iter_samples, load_panel, split_bounds

WINDOWS = (128, 336, 672, 1335)
STRIDES = (15, 30, 60)
BATCHES = (32, 64, 128, 256, 512)
WIDTHS = (64, 128, 256, 512)
LAYERS = (1, 2, 3, 4)
HEADS = (2, 4, 8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--walk-only", action="store_true")
    args = parser.parse_args()
    cfg = Config()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    print("loading bid and ask", flush=True)
    frame = load_panel(cfg)
    print(f"open minutes {len(frame)}  from {frame.index[0]} to {frame.index[-1]}", flush=True)
    if not args.walk_only:
        chosen = search(frame, cfg, args.trials or cfg.search_trials)
    else:
        chosen = json.loads((RUN_DIR / "chosen_inaction_v2.json").read_text(encoding="utf-8"))
    walk(frame, cfg, chosen)


def search(frame, cfg: Config, n_trials: int) -> dict:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=cfg.seed, n_startup_trials=8),
        storage=f"sqlite:///{(RUN_DIR / 'study_inaction_v2.db').as_posix()}",
        study_name="itransformer_inaction_v2",
        load_if_exists=True,
    )
    cache: dict[int, Samples] = {}

    def objective(trial: optuna.Trial) -> float:
        window = int(trial.suggest_categorical("window", list(WINDOWS)))
        stride = int(trial.suggest_categorical("stride", list(STRIDES)))
        width = int(trial.suggest_categorical("d_model", list(WIDTHS)))
        heads = int(trial.suggest_categorical("n_heads", list(HEADS)))
        if width % heads:
            raise optuna.TrialPruned()
        trial_cfg = replace(
            cfg,
            window=window,
            stride=stride,
            batch=int(trial.suggest_categorical("batch", list(BATCHES))),
            d_model=width,
            n_heads=heads,
            n_layers=int(trial.suggest_categorical("n_layers", list(LAYERS))),
            dropout=float(trial.suggest_float("dropout", 0.0, 0.3)),
            lr=float(trial.suggest_float("lr", 1e-4, 3e-3, log=True)),
            weight_decay=float(trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)),
        )
        samples = cache.get(window)
        if samples is None:
            samples = iter_samples(frame, trial_cfg, cfg.eval_stride)
            cache.clear()
            cache[window] = samples
        val_start, test_start = split_bounds(samples.index, trial_cfg)
        train_at = _every(
            np.flatnonzero(samples.label_time < val_start), stride // cfg.eval_stride
        )
        val_at = np.flatnonzero((samples.index >= val_start) & (samples.label_time < test_start))
        if len(train_at) == 0 or len(val_at) < 2:
            raise optuna.TrialPruned()
        torch.manual_seed(cfg.seed + trial.number)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = make_model(trial_cfg).to(device)
        try:
            report, best_epoch = fit_stopped(model, samples, train_at, val_at, trial_cfg, device)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            torch.cuda.empty_cache()
            raise optuna.TrialPruned() from exc
        chosen_epoch = report["history"][best_epoch]
        trial.set_user_attr("best_epoch", best_epoch)
        trial.set_user_attr("val_se_bp", chosen_epoch["val_se_bp"])
        trial.set_user_attr("raw_bp", chosen_epoch["raw_bp"])
        trial.set_user_attr("activity", chosen_epoch["activity"])
        print(
            f"trial {trial.number} window {window} stride {stride} batch {trial_cfg.batch} "
            f"width {width} layers {trial_cfg.n_layers} heads {heads} "
            f"custom {report['val_best_bp']:.3f} bp  raw {chosen_epoch['raw_bp']:.3f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()
        return float(report["val_best_bp"])

    study.optimize(objective, n_trials=n_trials)
    best = study.best_trial
    chosen = {
        "window": int(best.params["window"]),
        "stride": int(best.params["stride"]),
        "batch": int(best.params["batch"]),
        "d_model": int(best.params["d_model"]),
        "n_heads": int(best.params["n_heads"]),
        "n_layers": int(best.params["n_layers"]),
        "dropout": float(best.params["dropout"]),
        "lr": float(best.params["lr"]),
        "weight_decay": float(best.params["weight_decay"]),
        "best_epoch": int(best.user_attrs["best_epoch"]),
        "val_custom_bp": float(best.value),
        "val_se_bp": float(best.user_attrs["val_se_bp"]),
        "val_raw_bp": float(best.user_attrs["raw_bp"]),
        "val_activity": float(best.user_attrs["activity"]),
    }
    (RUN_DIR / "chosen_inaction_v2.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    print(f"chosen {json.dumps(chosen)}", flush=True)
    return chosen


def walk(
    frame, cfg: Config, chosen: dict, tag: str = "inaction_v2", cross_attention: bool = True
) -> None:
    """Refit before the test, then fine-tune after every 5% of the test."""
    trial_cfg = replace(
        cfg,
        window=int(chosen["window"]),
        stride=int(chosen["stride"]),
        batch=int(chosen["batch"]),
        d_model=int(chosen["d_model"]),
        n_heads=int(chosen["n_heads"]),
        n_layers=int(chosen["n_layers"]),
        dropout=float(chosen["dropout"]),
        lr=float(chosen["lr"]),
        weight_decay=float(chosen["weight_decay"]),
        cross_attention=cross_attention,
    )
    samples = iter_samples(frame, trial_cfg, cfg.eval_stride)
    _val_start, test_start = split_bounds(samples.index, trial_cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    model = make_model(trial_cfg).to(device)
    past = _every(
        np.flatnonzero(samples.label_time < test_start),
        trial_cfg.stride // cfg.eval_stride,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=trial_cfg.lr, weight_decay=trial_cfg.weight_decay
    )
    epochs = int(chosen["best_epoch"]) + 1
    print(f"refit {epochs} epochs on {len(past)} bars before the test", flush=True)
    run_epochs(model, samples, past, trial_cfg, device, epochs, optimizer)

    test_end = samples.index[-1]
    span = test_end - test_start
    steps = int(round(1.0 / cfg.finetune_fraction))
    chunks: list[dict[str, float]] = []
    pooled_custom: list[np.ndarray] = []
    pooled_raw: list[np.ndarray] = []
    pooled_activity: list[np.ndarray] = []
    for step in range(steps):
        left = test_start + span * (step / steps)
        right = test_start + span * ((step + 1) / steps)
        rows = np.flatnonzero((samples.index >= left) & (samples.index < right))
        custom, raw, activity = score_rows(model, samples, rows, trial_cfg, device)
        pooled_custom.append(custom)
        pooled_raw.append(raw)
        pooled_activity.append(activity)
        chunks.append(_chunk_row(left, right, custom, raw, activity))
        print(
            f"test slice {step + 1}/{steps} custom {chunks[-1]['custom_bp']:.3f} bp"
            f"  raw {chunks[-1]['raw_bp']:.3f} bp  n {chunks[-1]['n']}",
            flush=True,
        )
        if step + 1 == steps:
            break
        learned = _every(
            np.flatnonzero(samples.label_time < right),
            trial_cfg.stride // cfg.eval_stride,
        )
        tuner = torch.optim.AdamW(
            model.parameters(),
            lr=trial_cfg.lr * cfg.finetune_lr_scale,
            weight_decay=trial_cfg.weight_decay,
        )
        run_epochs(model, samples, learned, trial_cfg, device, cfg.finetune_epochs, tuner)

    custom_bp = np.concatenate([values for values in pooled_custom if len(values)]) * 1e4
    raw_bp = np.concatenate([values for values in pooled_raw if len(values)]) * 1e4
    activity = np.concatenate([values for values in pooled_activity if len(values)])
    se = float(custom_bp.std(ddof=1) / np.sqrt(len(custom_bp)))
    raw_se = float(raw_bp.std(ddof=1) / np.sqrt(len(raw_bp)))
    report = {
        "chosen": chosen,
        "test_start": str(test_start),
        "test_end": str(test_end),
        "slices": chunks,
        "test_custom_bp": float(custom_bp.mean()),
        "test_custom_se_bp": se,
        "test_raw_bp": float(raw_bp.mean()),
        "test_raw_se_bp": raw_se,
        "test_activity": float(activity.mean()),
        "test_n": int(len(custom_bp)),
    }
    (RUN_DIR / f"walk_{tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    torch.save(
        {"model": model.state_dict(), "cfg": trial_cfg.__dict__}, RUN_DIR / f"walk_{tag}.pt"
    )
    print(
        f"test custom {report['test_custom_bp']:.3f} bp  se {se:.3f}"
        f"  raw {report['test_raw_bp']:.3f} bp  se {raw_se:.3f}"
        f"  activity {report['test_activity']:.3f}  n {report['test_n']}",
        flush=True,
    )


def _every(rows: np.ndarray, step: int) -> np.ndarray:
    return rows[:: max(step, 1)]


def _chunk_row(
    left, right, custom: np.ndarray, raw: np.ndarray, activity: np.ndarray
) -> dict[str, float]:
    custom_bp = custom * 1e4
    raw_bp = raw * 1e4
    if len(custom_bp) < 2:
        se = float("nan")
    else:
        se = float(custom_bp.std(ddof=1) / np.sqrt(len(custom_bp)))
    mean = float("nan") if len(custom_bp) == 0 else float(custom_bp.mean())
    raw_mean = float("nan") if len(raw_bp) == 0 else float(raw_bp.mean())
    active = float("nan") if len(activity) == 0 else float(activity.mean())
    return {
        "start": str(left),
        "end": str(right),
        "n": int(len(custom_bp)),
        "custom_bp": mean,
        "se_bp": se,
        "raw_bp": raw_mean,
        "activity": active,
    }


if __name__ == "__main__":
    main()
