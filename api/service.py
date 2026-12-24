"""HAR width forecast and experiment records. No HTTP and no SQL here."""

from math import exp, log

from sqlalchemy import select
from sqlalchemy.orm import Session

from api.models import Experiment
from api.schemas import ExperimentIn

SEED = [
    ("HAR, ошибка ширины", "har", "done", "log_mae", 0.398, None, "2020-01-01/2025-07-27",
     "Медиана прошлых лет даёт 0.578. Прогноз ширины работает."),
    ("Ridge, сделки", "ridge", "done", "net_bp_per_trade", 3.35, 4.10, "2020-01-01/2025-07-27",
     "Плюс меньше своей ошибки. Преимущество не установлено."),
    ("Ridge, поздний отрезок", "ridge", "reference", "net_bp_per_trade", -5.85, 4.55,
     "2025-07-28/2026-12-17", "Отрезок раньше уже читали другие версии."),
    ("TCN v2, пилот", "tcn", "done", "net_bp_per_session", -1.20, 2.02, "2020-01-08/2025-07-25",
     "До издержек +0.47 bp на сделку, издержки 1.90 bp."),
    ("Noise Area, SPX", "noise_area", "done", "net_bp_per_session", 0.09, 0.69,
     "2015-01-02/2026-12-17", "После публикации среднее отрицательное."),
    ("Noise Area, NDX", "noise_area", "done", "net_bp_per_session", -1.87, 2.29,
     "2013-11-14/2014-12-30", "Непрочитанный отрезок CFD. Издержки выше валового дохода."),
    ("MASTER, остаток", "master", "closed", "net_bp_per_trade", -1.46, 0.02, "test",
     "Ошибка посчитана по сделкам и занижена."),
    ("SMT, тест", "smt", "closed", "net_bp_per_trade", -1.50, 0.195, "test",
     "Победитель валидации контроль не обошёл."),
]


def har_forecast(widths: list[float]) -> float:
    """Fit log-HAR on the submitted history and forecast the next session width."""
    if any(width <= 0 for width in widths):
        raise ValueError("ширина должна быть больше нуля")
    logs = [log(width) for width in widths]
    rows, target = [], []
    for end in range(22, len(logs)):
        rows.append(
            (1.0, logs[end - 1], sum(logs[end - 5 : end]) / 5, sum(logs[end - 22 : end]) / 22)
        )
        target.append(logs[end])
    beta = _ols(rows, target)
    last = (1.0, logs[-1], sum(logs[-5:]) / 5, sum(logs[-22:]) / 22)
    return exp(sum(weight * value for weight, value in zip(beta, last, strict=True)))


def _ols(rows: list[tuple[float, float, float, float]], target: list[float]) -> list[float]:
    xtx = [[0.0] * 4 for _ in range(4)]
    xty = [0.0] * 4
    for row, y in zip(rows, target, strict=True):
        for i in range(4):
            xty[i] += row[i] * y
            for j in range(4):
                xtx[i][j] += row[i] * row[j]
    return _solve(xtx, xty)


def _solve(matrix: list[list[float]], vector: list[float]) -> list[float]:
    n = len(vector)
    aug = [row[:] + [vector[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(aug[row][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        if abs(scale) < 1e-12:
            raise ValueError("история ширины вырождена")
        for j in range(col, n + 1):
            aug[col][j] /= scale
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            for j in range(col, n + 1):
                aug[row][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def list_experiments(
    db: Session, model: str | None, status: str | None, limit: int, offset: int
) -> list[Experiment]:
    query = select(Experiment)
    if model is not None:
        query = query.where(Experiment.model == model)
    if status is not None:
        query = query.where(Experiment.status == status)
    query = query.order_by(Experiment.id).limit(limit).offset(offset)
    return list(db.scalars(query))


def get_experiment(db: Session, experiment_id: int) -> Experiment | None:
    return db.get(Experiment, experiment_id)


def add_experiment(db: Session, payload: ExperimentIn) -> Experiment:
    row = Experiment(**payload.model_dump())
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def delete_experiment(db: Session, experiment_id: int) -> bool:
    row = db.get(Experiment, experiment_id)
    if row is None:
        return False
    db.delete(row)
    db.commit()
    return True


def seed_if_empty(db: Session) -> int:
    if db.scalar(select(Experiment.id).limit(1)) is not None:
        return 0
    for name, model, status, metric, value, se, period, note in SEED:
        db.add(
            Experiment(
                name=name,
                model=model,
                status=status,
                metric=metric,
                value=value,
                se=se,
                period=period,
                note=note,
            )
        )
    db.commit()
    return len(SEED)
