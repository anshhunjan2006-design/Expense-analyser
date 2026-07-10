"""Pydantic request and response models used by the API."""
from __future__ import annotations

from datetime import date as Date
from typing import Literal

from pydantic import BaseModel, Field, field_validator


KNOWN_CATEGORIES = (
    "Housing",
    "Food & Dining",
    "Transport",
    "Shopping",
    "Subscriptions",
    "Utilities",
    "Health & Wellness",
    "Entertainment",
    "Education",
    "Other",
)


class ExpenseCreate(BaseModel):
    name: str = Field(min_length=2, max_length=160, examples=["Swiggy dinner"])
    amount: float = Field(gt=0, le=10_000_000, examples=[542])
    date: Date = Field(examples=["2026-07-10"])
    category: str | None = Field(default=None, examples=["Food & Dining"])

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("name cannot be blank")
        return value

    @field_validator("category")
    @classmethod
    def valid_category(cls, value: str | None) -> str | None:
        if value in (None, "", "Auto"):
            return None
        if value not in KNOWN_CATEGORIES:
            raise ValueError(f"category must be one of: {', '.join(KNOWN_CATEGORIES)}")
        return value


class ExpenseUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=160)
    amount: float | None = Field(default=None, gt=0, le=10_000_000)
    date: Date | None = None
    category: str | None = None

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str | None) -> str | None:
        return " ".join(value.split()) if value else value

    @field_validator("category")
    @classmethod
    def valid_category(cls, value: str | None) -> str | None:
        if value in (None, "", "Auto"):
            return None
        if value not in KNOWN_CATEGORIES:
            raise ValueError(f"category must be one of: {', '.join(KNOWN_CATEGORIES)}")
        return value


class ExpenseRead(BaseModel):
    id: int
    name: str
    amount: float
    date: Date
    category: str
    classification_source: str
    confidence: float | None = None
    created_at: str


class CategorizationResponse(BaseModel):
    category: str
    confidence: float = Field(ge=0, le=1)
    model: str


class PredictionRequest(BaseModel):
    months_ahead: int = Field(default=1, ge=1, le=12)


class ForecastPoint(BaseModel):
    month: str
    amount: float


class PredictionResponse(BaseModel):
    forecast_month: str
    predicted_amount: float
    model: str
    training_months: int
    trend_per_month: float
    history: list[ForecastPoint]


class AnomalyRead(BaseModel):
    expense_id: int
    name: str
    amount: float
    date: Date
    category: str
    score: float
    reason: str


class AnalyticsResponse(BaseModel):
    month: str
    total_spent: float
    transaction_count: int
    daily_average: float
    category_breakdown: list[dict]
    weekly_spending: list[dict]
    monthly_spending: list[dict]
    anomalies: list[AnomalyRead]


class ImportResponse(BaseModel):
    imported: int
    skipped: int
    errors: list[str]


HealthStatus = Literal["ok"]
