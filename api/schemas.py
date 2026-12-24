from pydantic import BaseModel, ConfigDict, Field


class InfoOut(BaseModel):
    service: str
    project: str
    scenario: str
    docs: str


class TokenIn(BaseModel):
    username: str
    password: str


class TokenOut(BaseModel):
    access_token: str
    token_type: str
    user_id: int
    expires_in: int


class ConfigOut(BaseModel):
    assets: list[str]
    width_model: str
    entry_rule: str
    cost: str
    conclusion: str


class ExperimentIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    model: str = Field(min_length=1, max_length=40)
    status: str = Field(min_length=1, max_length=20)
    metric: str = Field(min_length=1, max_length=40)
    value: float
    se: float | None = Field(default=None, ge=0)
    period: str = Field(min_length=1, max_length=80)
    note: str = ""


class ExperimentOut(ExperimentIn):
    model_config = ConfigDict(from_attributes=True)

    id: int


class WidthIn(BaseModel):
    widths_bp: list[float] = Field(min_length=30)


class WidthOut(BaseModel):
    forecast_bp: float
    history_used: int
    model: str
