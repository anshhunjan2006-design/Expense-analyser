"""Small, explainable ML services used by the expense API.

The categoriser is trained on a compact labelled merchant corpus with TF-IDF +
Multinomial Naive Bayes. Forecasting uses Linear Regression on monthly totals.
Anomaly detection combines Isolation Forest with category-relative statistics so
routine high-value recurring costs such as rent are not falsely flagged.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from math import exp
from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.naive_bayes import MultinomialNB


TRAINING_SAMPLES: dict[str, list[str]] = {
    "Food & Dining": [
        "swiggy dinner", "zomato food order", "starbucks coffee", "restaurant bill",
        "bigbasket groceries", "blinkit grocery delivery", "pizza order", "cafe lunch",
    ],
    "Transport": [
        "uber ride", "ola cab", "rapido bike taxi", "metro card recharge", "petrol fuel", "parking fee",
    ],
    "Shopping": [
        "amazon india order", "flipkart purchase", "apple store", "myntra fashion", "nike shoes", "zara clothing",
    ],
    "Subscriptions": [
        "netflix monthly subscription", "spotify premium", "youtube premium", "adobe creative cloud", "amazon prime",
    ],
    "Housing": [
        "apartment rent", "house rent", "society maintenance", "landlord payment", "home repair",
    ],
    "Utilities": [
        "electricity bill", "water bill", "jio fiber", "airtel broadband", "mobile recharge", "gas bill",
    ],
    "Health & Wellness": [
        "apollo pharmacy", "doctor consultation", "hospital payment", "cult fit gym", "medical tests", "medicine bill",
    ],
    "Entertainment": [
        "inox cinema", "pvr movie", "bookmyshow tickets", "concert ticket", "video game purchase",
    ],
    "Education": [
        "udemy course", "coursera subscription", "text book", "school fees", "online class",
    ],
    "Other": ["bank service charge", "cash withdrawal", "miscellaneous payment", "unknown merchant"],
}

# Deterministic merchant terms improve accuracy on common finance transaction narration.
KEYWORD_RULES: dict[str, tuple[str, ...]] = {
    "Food & Dining": ("swiggy", "zomato", "restaurant", "cafe", "café", "starbucks", "bigbasket", "blinkit", "zepto", "grocery", "pizza", "domino"),
    "Transport": ("uber", "ola", "rapido", "metro", "petrol", "fuel", "parking", "irctc"),
    "Shopping": ("amazon", "flipkart", "apple", "myntra", "ajio", "nike", "zara"),
    "Subscriptions": ("netflix", "spotify", "youtube", "prime", "hotstar", "adobe"),
    "Housing": ("rent", "landlord", "maintenance", "apartment"),
    "Utilities": ("electricity", "water bill", "jio", "airtel", "wifi", "fiber", "broadband", "gas bill", "mobile recharge"),
    "Health & Wellness": ("apollo", "pharmacy", "doctor", "hospital", "cult", "gym", "medical", "medicine"),
    "Entertainment": ("inox", "pvr", "bookmyshow", "cinema", "movie", "concert", "game"),
    "Education": ("udemy", "coursera", "school", "course", "textbook"),
}


@dataclass(frozen=True)
class Classification:
    category: str
    confidence: float
    model: str


class ExpenseCategorizer:
    """A reusable supervised text classification pipeline."""

    def __init__(self) -> None:
        texts: list[str] = []
        labels: list[str] = []
        for category, examples in TRAINING_SAMPLES.items():
            texts.extend(examples)
            labels.extend([category] * len(examples))
        self.vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)
        self.classifier = MultinomialNB(alpha=0.25)
        matrix = self.vectorizer.fit_transform(texts)
        self.classifier.fit(matrix, labels)

    def predict(self, description: str) -> Classification:
        normalised = description.lower().strip()
        for category, keywords in KEYWORD_RULES.items():
            if any(keyword in normalised for keyword in keywords):
                return Classification(category=category, confidence=0.99, model="keyword-rule + ML fallback")
        matrix = self.vectorizer.transform([normalised])
        probabilities = self.classifier.predict_proba(matrix)[0]
        index = int(np.argmax(probabilities))
        return Classification(
            category=str(self.classifier.classes_[index]),
            confidence=round(float(probabilities[index]), 4),
            model="tf-idf + multinomial-naive-bayes",
        )


categorizer = ExpenseCategorizer()


def categorize_expense(description: str) -> Classification:
    return categorizer.predict(description)


def _add_months(source: date, months: int) -> date:
    month_index = source.month - 1 + months
    year = source.year + month_index // 12
    month = month_index % 12 + 1
    return date(year, month, 1)


def monthly_totals(expenses: list[dict[str, Any]]) -> list[tuple[date, float]]:
    totals: dict[date, float] = defaultdict(float)
    for expense in expenses:
        expense_date = date.fromisoformat(str(expense["date"]))
        month = expense_date.replace(day=1)
        totals[month] += float(expense["amount"])
    return sorted(totals.items(), key=lambda pair: pair[0])


def forecast_expenses(expenses: list[dict[str, Any]], months_ahead: int = 1) -> dict[str, Any]:
    """Forecast monthly expense total with a fitted Linear Regression model."""
    history = monthly_totals(expenses)
    if not history:
        target = _add_months(date.today().replace(day=1), months_ahead)
        return {
            "forecast_month": target.isoformat()[:7],
            "predicted_amount": 0.0,
            "model": "linear-regression (awaiting history)",
            "training_months": 0,
            "trend_per_month": 0.0,
            "history": [],
        }

    target_month = _add_months(history[-1][0], months_ahead)
    amounts = np.array([value for _, value in history], dtype=float)
    if len(history) == 1:
        prediction = float(amounts[0])
        slope = 0.0
        model_name = "baseline (one month available)"
    else:
        x = np.arange(len(amounts), dtype=float).reshape(-1, 1)
        model = LinearRegression().fit(x, amounts)
        prediction = float(model.predict([[len(amounts) - 1 + months_ahead]])[0])
        slope = float(model.coef_[0])
        model_name = "linear-regression"

    return {
        "forecast_month": target_month.isoformat()[:7],
        "predicted_amount": round(max(0.0, prediction), 2),
        "model": model_name,
        "training_months": len(history),
        "trend_per_month": round(slope, 2),
        "history": [{"month": month.isoformat()[:7], "amount": round(amount, 2)} for month, amount in history[-12:]],
    }


def detect_anomalies(expenses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Find unusual high expenses using Isolation Forest plus category context.

    Isolation Forest supplies an unsupervised ML score. A category's own average
    and standard deviation decide whether a value is relevantly unusual, which
    prevents recurring rent from being labelled anomalous merely for being high.
    """
    if len(expenses) < 5:
        return []

    amounts = np.array([float(expense["amount"]) for expense in expenses], dtype=float)
    # Amount is log-scaled; weekday contributes a light temporal feature.
    weekdays = np.array([date.fromisoformat(str(item["date"])).weekday() for item in expenses], dtype=float)
    features = np.column_stack((np.log1p(amounts), weekdays / 6.0))
    forest = IsolationForest(n_estimators=160, contamination="auto", random_state=42)
    labels = forest.fit_predict(features)
    forest_scores = -forest.decision_function(features)

    by_category: dict[str, list[float]] = defaultdict(list)
    for item in expenses:
        by_category[str(item["category"])].append(float(item["amount"]))

    anomalies: list[dict[str, Any]] = []
    for index, expense in enumerate(expenses):
        category_values = np.asarray(by_category[str(expense["category"])], dtype=float)
        amount = float(expense["amount"])
        mean = float(category_values.mean())
        std = float(category_values.std())
        # Need natural variation before flagging a predictable repeating payment.
        relative_outlier = len(category_values) >= 3 and std > 1 and amount > mean + 1.25 * std
        ml_outlier = labels[index] == -1 and amount > float(np.median(category_values))
        if not (relative_outlier or (ml_outlier and amount > mean * 1.35)):
            continue

        z_score = (amount - mean) / std if std > 0 else 0.0
        severity = 1 / (1 + exp(-(max(z_score, 0.0) + float(forest_scores[index]) * 4 - 1)))
        extra_percent = ((amount / mean) - 1) * 100 if mean else 0.0
        reason = (
            f"{round(extra_percent)}% above your usual {expense['category']} amount"
            if extra_percent > 0
            else "Detected by the Isolation Forest anomaly model"
        )
        anomalies.append(
            {
                "expense_id": int(expense["id"]),
                "name": str(expense["name"]),
                "amount": round(amount, 2),
                "date": str(expense["date"]),
                "category": str(expense["category"]),
                "score": round(float(severity), 3),
                "reason": reason,
            }
        )
    return sorted(anomalies, key=lambda item: item["score"], reverse=True)
