from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from api.auth import current_user, issue_token, require_admin
from api.db import get_db
from api.schemas import (
    ConfigOut,
    ExperimentIn,
    ExperimentOut,
    InfoOut,
    TokenIn,
    TokenOut,
    WidthIn,
    WidthOut,
)
from api.service import (
    add_experiment,
    delete_experiment,
    get_experiment,
    har_forecast,
    list_experiments,
)

router = APIRouter()


@router.get("/info", response_model=InfoOut)
def info() -> InfoOut:
    return InfoOut(
        service="cfd-research-api",
        project="Предсказание стоимости акций: торговля индексными CFD",
        scenario="Сохранённые метрики опытов и прогноз ширины сессии моделью HAR",
        docs="/docs",
    )


@router.post("/auth/token", response_model=TokenOut)
def token(payload: TokenIn) -> dict:
    return issue_token(payload.username, payload.password)


@router.get("/config", response_model=ConfigOut)
def config() -> ConfigOut:
    return ConfigOut(
        assets=["SPX", "NDX", "DJI"],
        width_model="HAR по ширине за 1, 5 и 22 прошлые сессии",
        entry_rule="Каждые 15 минут ridge выбирает лонг, шорт или ожидание",
        cost="половина спреда входа, половина спреда выхода и 1.05 bp",
        conclusion="Прибыль после издержек не найдена",
    )


@router.post("/evaluate", response_model=WidthOut)
def evaluate(payload: WidthIn) -> WidthOut:
    try:
        forecast = har_forecast(payload.widths_bp)
    except ValueError as error:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(error)) from error
    return WidthOut(forecast_bp=forecast, history_used=len(payload.widths_bp), model="har")


@router.get("/experiments", response_model=list[ExperimentOut])
def experiments(
    db: Annotated[Session, Depends(get_db)],
    model: str | None = None,
    status_filter: Annotated[str | None, Query(alias="status")] = None,
    limit: int = 20,
    offset: int = 0,
) -> list:
    if limit <= 0 or offset < 0:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "limit > 0 и offset >= 0")
    return list_experiments(db, model, status_filter, limit, offset)


@router.get("/experiments/{experiment_id}", response_model=ExperimentOut)
def experiment(experiment_id: int, db: Annotated[Session, Depends(get_db)]):
    row = get_experiment(db, experiment_id)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Запись не найдена")
    return row


@router.post("/experiments", response_model=ExperimentOut, status_code=status.HTTP_201_CREATED)
def create_experiment(
    payload: ExperimentIn,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[dict, Depends(require_admin)],
):
    return add_experiment(db, payload)


@router.delete("/experiments/{experiment_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_experiment(
    experiment_id: int,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[dict, Depends(require_admin)],
) -> None:
    if not delete_experiment(db, experiment_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Запись не найдена")


@router.get("/me")
def me(user: Annotated[dict, Depends(current_user)]) -> dict:
    return user
