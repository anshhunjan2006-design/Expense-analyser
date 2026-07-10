"""SQLite persistence layer for the Personal Expense Analyzer."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Iterable

DATABASE_PATH = Path(__file__).resolve().parent.parent / "data" / "expenses.db"


# Demo records intentionally cover several months. They let forecasting and anomaly
# detection produce meaningful results on a fresh install.
DEMO_EXPENSES: list[dict[str, Any]] = [
    {"name": "Apartment Rent", "amount": 14000, "date": "2026-07-01", "category": "Housing"},
    {"name": "Swiggy", "amount": 542, "date": "2026-07-09", "category": "Food & Dining"},
    {"name": "Uber", "amount": 286, "date": "2026-07-09", "category": "Transport"},
    {"name": "Netflix", "amount": 649, "date": "2026-07-08", "category": "Subscriptions"},
    {"name": "Café Delhi Heights", "amount": 810, "date": "2026-07-08", "category": "Food & Dining"},
    {"name": "Apple Store", "amount": 5890, "date": "2026-07-07", "category": "Shopping"},
    {"name": "BigBasket", "amount": 1635, "date": "2026-07-06", "category": "Food & Dining"},
    {"name": "JioFiber", "amount": 999, "date": "2026-07-05", "category": "Utilities"},
    {"name": "INOX Cinemas", "amount": 720, "date": "2026-07-04", "category": "Entertainment"},
    {"name": "Apollo Pharmacy", "amount": 455, "date": "2026-07-03", "category": "Health & Wellness"},
    {"name": "Metro Card", "amount": 400, "date": "2026-07-02", "category": "Transport"},
    {"name": "Apartment Rent", "amount": 14000, "date": "2026-06-01", "category": "Housing"},
    {"name": "Amazon India", "amount": 1260, "date": "2026-06-30", "category": "Shopping"},
    {"name": "Zomato", "amount": 380, "date": "2026-06-28", "category": "Food & Dining"},
    {"name": "Cult.fit", "amount": 999, "date": "2026-06-25", "category": "Health & Wellness"},
    {"name": "Electricity Bill", "amount": 1680, "date": "2026-06-19", "category": "Utilities"},
    {"name": "BookMyShow", "amount": 590, "date": "2026-06-16", "category": "Entertainment"},
    {"name": "Apartment Rent", "amount": 14000, "date": "2026-05-01", "category": "Housing"},
    {"name": "Swiggy", "amount": 610, "date": "2026-05-27", "category": "Food & Dining"},
    {"name": "Airtel Broadband", "amount": 999, "date": "2026-05-21", "category": "Utilities"},
    {"name": "Uber", "amount": 405, "date": "2026-05-18", "category": "Transport"},
    {"name": "Myntra", "amount": 2100, "date": "2026-05-15", "category": "Shopping"},
    {"name": "Apartment Rent", "amount": 14000, "date": "2026-04-01", "category": "Housing"},
    {"name": "BigBasket", "amount": 1410, "date": "2026-04-26", "category": "Food & Dining"},
    {"name": "Spotify", "amount": 119, "date": "2026-04-17", "category": "Subscriptions"},
    {"name": "Apollo Pharmacy", "amount": 320, "date": "2026-04-12", "category": "Health & Wellness"},
    {"name": "Apartment Rent", "amount": 14000, "date": "2026-03-01", "category": "Housing"},
    {"name": "Zomato", "amount": 495, "date": "2026-03-24", "category": "Food & Dining"},
    {"name": "JioFiber", "amount": 999, "date": "2026-03-15", "category": "Utilities"},
]


def get_connection() -> sqlite3.Connection:
    """Return an independent connection, safe for FastAPI request handling."""
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_database() -> None:
    """Create the table and install a useful demo data set on the first launch."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS expenses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                amount REAL NOT NULL CHECK(amount > 0),
                date TEXT NOT NULL,
                category TEXT NOT NULL,
                classification_source TEXT NOT NULL DEFAULT 'manual',
                confidence REAL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        count = conn.execute("SELECT COUNT(*) AS count FROM expenses").fetchone()["count"]
        if count == 0:
            conn.executemany(
                """
                INSERT INTO expenses (name, amount, date, category, classification_source, confidence)
                VALUES (:name, :amount, :date, :category, 'seed-data', 1.0)
                """,
                DEMO_EXPENSES,
            )


def to_expense(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite row into the JSON shape returned by the REST API."""
    result = dict(row)
    result["amount"] = float(result["amount"])
    if result["confidence"] is not None:
        result["confidence"] = round(float(result["confidence"]), 4)
    return result


def create_expense(
    *,
    name: str,
    amount: float,
    date: str,
    category: str,
    classification_source: str,
    confidence: float | None,
) -> dict[str, Any]:
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO expenses (name, amount, date, category, classification_source, confidence)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (name, amount, date, category, classification_source, confidence),
        )
        row = conn.execute("SELECT * FROM expenses WHERE id = ?", (cursor.lastrowid,)).fetchone()
    return to_expense(row)


def list_expenses(
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    category: str | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if start_date:
        clauses.append("date >= ?")
        params.append(start_date)
    if end_date:
        clauses.append("date <= ?")
        params.append(end_date)
    if category:
        clauses.append("category = ?")
        params.append(category)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"SELECT * FROM expenses {where} ORDER BY date DESC, id DESC LIMIT ?"
    params.append(limit)
    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
    return [to_expense(row) for row in rows]


def fetch_expense(expense_id: int) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM expenses WHERE id = ?", (expense_id,)).fetchone()
    return to_expense(row) if row else None


def update_expense(expense_id: int, values: dict[str, Any]) -> dict[str, Any] | None:
    if not values:
        return fetch_expense(expense_id)
    allowed = {"name", "amount", "date", "category", "classification_source", "confidence"}
    values = {key: value for key, value in values.items() if key in allowed}
    if not values:
        return fetch_expense(expense_id)
    assignments = ", ".join(f"{key} = ?" for key in values)
    with get_connection() as conn:
        cursor = conn.execute(
            f"UPDATE expenses SET {assignments} WHERE id = ?",
            [*values.values(), expense_id],
        )
        if cursor.rowcount == 0:
            return None
        row = conn.execute("SELECT * FROM expenses WHERE id = ?", (expense_id,)).fetchone()
    return to_expense(row)


def delete_expense(expense_id: int) -> bool:
    with get_connection() as conn:
        cursor = conn.execute("DELETE FROM expenses WHERE id = ?", (expense_id,))
    return cursor.rowcount > 0


def all_expenses() -> list[dict[str, Any]]:
    """Return all records in ascending order for time-series ML features."""
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM expenses ORDER BY date, id").fetchall()
    return [to_expense(row) for row in rows]


def clear_expenses() -> None:
    """Utility used by tests and optional local reset workflows."""
    with get_connection() as conn:
        conn.execute("DELETE FROM expenses")
