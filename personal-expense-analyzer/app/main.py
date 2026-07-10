"""FastAPI REST API for the AI/ML Personal Expense Analyzer."""
from __future__ import annotations

import csv
import io
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import database
from .ml_service import categorize_expense, detect_anomalies, forecast_expenses, monthly_totals
from .schemas import (
    AnalyticsResponse,
    CategorizationResponse,
    ExpenseCreate,
    ExpenseRead,
    ExpenseUpdate,
    ImportResponse,
    KNOWN_CATEGORIES,
    PredictionRequest,
    PredictionResponse,
)

APP_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = APP_ROOT / "static"

app = FastAPI(
    title="Personal Expense Analyzer API",
    description=(
        "AI/ML-powered expense API with automatic categorisation, spending analytics, "
        "Linear Regression forecasts and Isolation Forest anomaly detection."
    ),
    version="1.0.0",
    contact={"name": "Expense Analyzer Team"},
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict this to your frontend URL in production.
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

BUDGETS = {
    "Housing": 14000,
    "Food & Dining": 6000,
    "Transport": 3000,
    "Shopping": 3500,
    "Subscriptions": 1500,
    "Utilities": 2200,
    "Health & Wellness": 1800,
    "Entertainment": 2000,
    "Education": 1200,
    "Other": 1000,
}


@app.on_event("startup")
def startup() -> None:
    database.init_database()


@app.get("/api/health", tags=["System"])
def health() -> dict[str, str]:
    """Liveness endpoint suitable for deployment checks."""
    return {"status": "ok", "service": "personal-expense-analyzer", "version": app.version}


@app.get("/api/categories", tags=["Machine Learning"])
def categories() -> dict[str, list[str]]:
    return {"categories": list(KNOWN_CATEGORIES)}


@app.post("/api/categorize", response_model=CategorizationResponse, tags=["Machine Learning"])
def categorize(description: Annotated[str, Query(min_length=2, max_length=160)]) -> dict[str, str | float]:
    """Classify a merchant description without creating an expense record."""
    result = categorize_expense(description)
    return {"category": result.category, "confidence": result.confidence, "model": result.model}


@app.post("/api/expenses", response_model=ExpenseRead, status_code=status.HTTP_201_CREATED, tags=["Expenses"])
def create_expense(expense: ExpenseCreate) -> dict:
    """Create an expense. Leave category empty to use the text-classification model."""
    if expense.category:
        category = expense.category
        source = "manual"
        confidence = 1.0
    else:
        classification = categorize_expense(expense.name)
        category = classification.category
        source = classification.model
        confidence = classification.confidence
    return database.create_expense(
        name=expense.name,
        amount=expense.amount,
        date=expense.date.isoformat(),
        category=category,
        classification_source=source,
        confidence=confidence,
    )


@app.get("/api/expenses", response_model=list[ExpenseRead], tags=["Expenses"])
def get_expenses(
    start_date: date | None = None,
    end_date: date | None = None,
    category: str | None = Query(default=None, description="Exact expense category"),
    limit: int = Query(default=200, ge=1, le=5000),
) -> list[dict]:
    if category and category not in KNOWN_CATEGORIES:
        raise HTTPException(status_code=422, detail="Unknown category")
    return database.list_expenses(
        start_date=start_date.isoformat() if start_date else None,
        end_date=end_date.isoformat() if end_date else None,
        category=category,
        limit=limit,
    )


@app.get("/api/expenses/{expense_id}", response_model=ExpenseRead, tags=["Expenses"])
def get_expense(expense_id: int) -> dict:
    expense = database.fetch_expense(expense_id)
    if not expense:
        raise HTTPException(status_code=404, detail="Expense not found")
    return expense


@app.put("/api/expenses/{expense_id}", response_model=ExpenseRead, tags=["Expenses"])
def update_expense(expense_id: int, update: ExpenseUpdate) -> dict:
    current = database.fetch_expense(expense_id)
    if not current:
        raise HTTPException(status_code=404, detail="Expense not found")

    values = update.model_dump(exclude_unset=True)
    # Explicit null / "Auto" category means re-run classification with the new or current name.
    if "category" in values and values["category"] is None:
        classification = categorize_expense(values.get("name", current["name"]))
        values["category"] = classification.category
        values["classification_source"] = classification.model
        values["confidence"] = classification.confidence
    elif "category" in values:
        values["classification_source"] = "manual"
        values["confidence"] = 1.0

    if "date" in values and values["date"] is not None:
        values["date"] = values["date"].isoformat()
    return database.update_expense(expense_id, values)  # type: ignore[return-value]


@app.delete("/api/expenses/{expense_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Expenses"])
def remove_expense(expense_id: int) -> None:
    if not database.delete_expense(expense_id):
        raise HTTPException(status_code=404, detail="Expense not found")


def _parse_csv_date(raw: str) -> date | None:
    raw = raw.strip()
    for pattern in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(raw, pattern).date()
        except ValueError:
            pass
    return None


def _lookup(row: dict[str, str], *names: str) -> str:
    normalised = {str(key).strip().lower(): (value or "").strip() for key, value in row.items() if key}
    for name in names:
        if name in normalised:
            return normalised[name]
    return ""


@app.post("/api/expenses/import", response_model=ImportResponse, tags=["Expenses"])
async def import_expenses(file: Annotated[UploadFile, File(description="CSV with date, name/description, amount, category")]) -> dict:
    """Import a CSV. Accepted headers include date, name/description/merchant, amount and category."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=415, detail="Please upload a .csv file")
    try:
        text = (await file.read()).decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise HTTPException(status_code=422, detail="CSV must be UTF-8 encoded") from error

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise HTTPException(status_code=422, detail="CSV needs a header row")

    imported, skipped = 0, 0
    errors: list[str] = []
    for line_number, row in enumerate(reader, start=2):
        name = _lookup(row, "name", "description", "merchant", "transaction")
        raw_amount = _lookup(row, "amount", "expense", "value").replace(",", "")
        raw_amount = "".join(char for char in raw_amount if char.isdigit() or char == ".")
        transaction_date = _parse_csv_date(_lookup(row, "date", "transaction_date"))
        supplied_category = _lookup(row, "category")
        try:
            amount = float(raw_amount)
        except ValueError:
            amount = 0
        if not name or not transaction_date or amount <= 0:
            skipped += 1
            if len(errors) < 10:
                errors.append(f"Row {line_number}: requires a name, positive amount and valid date")
            continue
        if supplied_category in KNOWN_CATEGORIES:
            category, source, confidence = supplied_category, "csv", 1.0
        else:
            classified = categorize_expense(name)
            category, source, confidence = classified.category, classified.model, classified.confidence
        database.create_expense(
            name=name,
            amount=amount,
            date=transaction_date.isoformat(),
            category=category,
            classification_source=source,
            confidence=confidence,
        )
        imported += 1
    return {"imported": imported, "skipped": skipped, "errors": errors}


@app.post("/api/predict", response_model=PredictionResponse, tags=["Machine Learning"])
def predict(request: PredictionRequest | None = None) -> dict:
    """Forecast total spending using a Linear Regression model fitted to monthly totals."""
    request = request or PredictionRequest()
    return forecast_expenses(database.all_expenses(), request.months_ahead)


def _month_window(month: str | None, expenses: list[dict]) -> tuple[str, date, date]:
    if month:
        try:
            selected = datetime.strptime(month, "%Y-%m").date().replace(day=1)
        except ValueError as error:
            raise HTTPException(status_code=422, detail="month must be in YYYY-MM format") from error
    elif expenses:
        selected = max(date.fromisoformat(str(item["date"])) for item in expenses).replace(day=1)
    else:
        selected = date.today().replace(day=1)
    end = (selected.replace(day=28) + timedelta(days=4)).replace(day=1)
    return selected.isoformat()[:7], selected, end


@app.get("/api/analytics", response_model=AnalyticsResponse, tags=["Analytics"])
def analytics(month: str | None = Query(default=None, examples=["2026-07"])) -> dict:
    """Monthly, weekly and category-wise spend summaries plus anomaly results."""
    all_records = database.all_expenses()
    month_key, start, end = _month_window(month, all_records)
    records = [item for item in all_records if start <= date.fromisoformat(str(item["date"])) < end]
    total = sum(float(item["amount"]) for item in records)
    category_totals: dict[str, float] = defaultdict(float)
    weekly_totals: dict[str, float] = defaultdict(float)
    for item in records:
        item_date = date.fromisoformat(str(item["date"]))
        category_totals[str(item["category"])] += float(item["amount"])
        week_start = item_date - timedelta(days=item_date.weekday())
        weekly_totals[week_start.isoformat()] += float(item["amount"])

    all_anomalies = detect_anomalies(all_records)
    record_ids = {int(item["id"]) for item in records}
    current_anomalies = [item for item in all_anomalies if item["expense_id"] in record_ids]
    return {
        "month": month_key,
        "total_spent": round(total, 2),
        "transaction_count": len(records),
        "daily_average": round(total / max(start.day, (end - start).days), 2),
        "category_breakdown": [
            {"category": category, "amount": round(amount, 2), "percentage": round(amount / total * 100, 2) if total else 0}
            for category, amount in sorted(category_totals.items(), key=lambda item: item[1], reverse=True)
        ],
        "weekly_spending": [
            {"week_start": week, "amount": round(amount, 2)} for week, amount in sorted(weekly_totals.items())
        ],
        "monthly_spending": [
            {"month": month_date.isoformat()[:7], "amount": round(amount, 2)}
            for month_date, amount in monthly_totals(all_records)[-12:]
        ],
        "anomalies": current_anomalies,
    }


@app.get("/api/recommendations", tags=["Analytics"])
def recommendations(month: str | None = Query(default=None, examples=["2026-07"])) -> dict:
    """Return transparent, rule-based budget suggestions from analysed monthly data."""
    records = database.all_expenses()
    month_key, start, end = _month_window(month, records)
    selected = [item for item in records if start <= date.fromisoformat(str(item["date"])) < end]
    totals: dict[str, float] = defaultdict(float)
    for item in selected:
        totals[str(item["category"])] += float(item["amount"])

    items: list[dict] = []
    for category, limit in BUDGETS.items():
        spent = totals.get(category, 0.0)
        ratio = spent / limit if limit else 0.0
        if ratio >= 1:
            items.append({
                "priority": "high",
                "category": category,
                "title": f"{category} is over budget",
                "message": f"You have spent ₹{spent:,.0f} against a ₹{limit:,.0f} plan. Pause non-essential purchases in this category.",
                "potential_saving": round(max(0, spent - limit), 2),
            })
        elif ratio >= 0.75:
            items.append({
                "priority": "medium",
                "category": category,
                "title": f"Watch your {category} spending",
                "message": f"You have used {ratio * 100:.0f}% of the ₹{limit:,.0f} monthly limit.",
                "potential_saving": round(limit - spent, 2),
            })

    forecast = forecast_expenses(records)
    current_total = sum(totals.values())
    if forecast["predicted_amount"] > current_total:
        items.append({
            "priority": "info",
            "category": "Overall",
            "title": "Next month is trending higher",
            "message": f"The Linear Regression forecast is ₹{forecast['predicted_amount']:,.0f}. Move a small amount to savings now to prepare.",
            "potential_saving": round(max(0, forecast["predicted_amount"] - current_total), 2),
        })
    if not items:
        items.append({
            "priority": "positive",
            "category": "Overall",
            "title": "Your spending is on track",
            "message": "All monitored categories remain below 75% of their monthly budget.",
            "potential_saving": 0,
        })
    return {"month": month_key, "recommendations": items[:5]}


# This is deliberately mounted last so /api/* and /docs remain available.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="frontend")
