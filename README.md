# AutoML для временных рядов с использованием глубокого обучения

Годовой проект магистерской программы «Искусственный интеллект» НИУ ВШЭ.

## Информация о проекте

- **Тема № 17:** Предсказание стоимости акций
- **Команда:** Курлянд Тимофей Александрович (индивидуальный проект)
- **Куратор:** Дмитрий Янышев

## Цель

Разработать и исследовать AutoML-подход к прогнозированию стоимости криптовалют и ценных бумаг по временным рядам с применением моделей глубокого обучения.

## План работы на год

| № | Чекпойнт | Результат | Статус |
|---|---|---|---|
| 1 | Старт и планирование | Тема, куратор, репозиторий, README с планом | выполнен |
| 2 | Разведочный анализ данных | [`notebooks/EDA.ipynb`](notebooks/EDA.ipynb): данные Binance, разметка triple barrier, признаки, стационарность, baseline | выполнен |
| 3 | Первые ML-модели | [`notebooks/ML.ipynb`](notebooks/ML.ipynb): Dummy, KNN, логистическая регрессия, LSTM, подбор гиперпараметров, анализ ошибок | в работе |
| 4 | ML-сервис на FastAPI | REST API: приём последних свечей, инференс модели, сигнал `LONG` / `SHORT` / `NO TRADE` с вероятностями | запланирован |
| 5 | DL-модели и AutoML | PatchTST, Temporal Transformer, LSTM; Optuna с walk-forward валидацией и OOT-holdout; сравнение с бустингом | запланирован |
| 6 | Pretrained-модели | Сравнение Kronos, Chronos-2, Granite TTM с обучаемыми моделями на одинаковых разбиениях | запланирован |
| 7 | MVP | Streamlit-интерфейс поверх API, Docker, бэктест Risk Engine с комиссиями | запланирован |
| 8 | Защита проекта | Итоговый отчёт, презентация, демонстрация сервиса | запланирован |

## Поддерживаемые тикеры

Источником данных служит Binance через CCXT. Система работает с торговыми парами:

- **BTC/USDT** — Bitcoin;
- **ETH/USDT** — Ethereum;
- **BNB/USDT** — BNB;
- **SOL/USDT** — Solana.

## Архитектура

Система строится как исследовательский конвейер:

1. Инкрементальная загрузка закрытых минутных свечей OHLCV.
2. Построение таймфреймов `5m`, `15m`, `1h`, `4h`, `1d`, `1w`, `1M`.
3. Расчёт причинных признаков и разметки triple barrier.
4. Мультитаймфреймный Patch Transformer с отдельным энкодером каждого масштаба.
5. Прогноз направления, квантилей доходности, волатильности и ценовых экстремумов.
6. Risk Engine, формирующий `LONG`, `SHORT` или `NO TRADE`, а также `TP` и `SL`.
7. Walk-forward валидация и бэктест с комиссиями и проскальзыванием.

Pretrained-модели Kronos, Chronos-2 и Granite TTM планируется сравнивать с основной
обучаемой архитектурой на одинаковых временных разбиениях.

## Быстрый старт

Требуются Python 3.11 и [uv](https://docs.astral.sh/uv/).

```powershell
uv sync --extra dev
uv run automl-dl download --symbol BTC/USDT --since 2025-01-01
uv run automl-dl backfill-all --since 2021-01-01
uv run automl-dl resample --symbol BTC/USDT
uv run automl-dl prepare --symbol BTC/USDT --timeframe 1h --horizon 24
uv run automl-dl baseline --symbol BTC/USDT --decision-timeframe 15m --horizon 16
```

Данные сохраняются локально в Parquet и не добавляются в Git. Результаты
walk-forward экспериментов сохраняются в `artifacts/baseline/`.

## Чекпойнт 2: EDA

Файл чекпойнта: [`notebooks/EDA.ipynb`](notebooks/EDA.ipynb).

Он включает:
- статистики, пропуски, ошибочные значения и выбросы;
- баланс классов triple-barrier и связи признаков с таргетом;
- корреляции, `pairplot`, сводные таблицы;
- стационарность ADF/KPSS и ACF;
- простой HGB-baseline с permutation importance;
- расширенный causal feature store (>1000 признаков) и исследование важности;
- разбор аугментаций и практическую применимость задачи.

```powershell
uv sync --extra dev --extra eda
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/EDA.ipynb
```

Сравнение свечей и сделок BTC (октябрь 2024):
[`notebooks/EDA_candles_trades.ipynb`](notebooks/EDA_candles_trades.ipynb).

Как использовать сделки в системе:
[`notebooks/EDA_trades_usage.ipynb`](notebooks/EDA_trades_usage.ipynb).

```powershell
uv run automl-dl download-aggtrades --symbol BTC/USDT --month 2024-10
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/EDA_candles_trades.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/EDA_trades_usage.ipynb
```

## Чекпойнт 3: первые ML-модели

Файл чекпойнта: [`notebooks/ML.ipynb`](notebooks/ML.ipynb).

Задача: по часовым свечам BTC/USDT предсказать, какой барьер triple barrier
(тейк 2 ATR, стоп 1 ATR, горизонт 24 часа) будет достигнут первым. Последний год —
отложенный тест, гиперпараметры подбираются только на истории до него.
Ключевая метрика — balanced accuracy.

| Модель | Признаки | Balanced accuracy на тесте |
|---|---|---:|
| Константа (самый частый класс) | — | 0.333 |
| KNN | базовые | 0.343 |
| Логистическая регрессия | базовые | 0.411 |
| KNN | инженерные | 0.406 |
| Логистическая регрессия, `C = 0.01` | инженерные | 0.514 |
| LSTM (1 слой, 32 нейрона), 5 seed | инженерные | 0.534 ± 0.006 |

В ноутбуке также матрица ошибок и худшие примеры, кривая качества по объёму
данных и проверка аугментаций. Результаты лежат в `reports/checkpoint3/`,
поэтому ноутбук выполняется без скачивания данных.

Отдельный раздел ноутбука сравнивает шесть моделей по прибыли после комиссии:
вложенный walk-forward на последнем году, одинаковый бюджет подбора (25 попыток
Optuna перед первым и третьим кварталом), стоп/тейк, горизонт и порог входа
подбираются для каждой модели. Код — `scripts/pnl_bakeoff.py`, результаты —
`reports/pnl_bakeoff/`.

| Модель | Доходность за тестовый год | Сделок |
|---|---:|---:|
| Логистическая регрессия | +20.1% | 60 |
| LSTM (3 seed) | −11.7% | 26 |
| Transformer (3 seed) | −16.2% | 85 |
| KNN | −25.7% | 123 |
| HGB | −29.1% | 135 |
| PatchTST (3 seed) | −31.0% | 196 |
| Buy & hold BTC | −33.4% | — |

```powershell
uv run python scripts/checkpoint3_ml.py
uv run python scripts/build_ml_notebook.py
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/ML.ipynb
```

## Проверка

```powershell
uv run ruff check .
uv run mypy
uv run pytest
```
