from fastapi import FastAPI

from api.routes import router

app = FastAPI(
    title="CFD research API",
    description="Сохранённые метрики опытов годового проекта и прогноз ширины сессии.",
    version="1.0.0",
)
app.include_router(router)
