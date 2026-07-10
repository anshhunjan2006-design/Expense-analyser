# Personal Expense Analyzer — Python AI/ML Project

A full-stack expense-analysis project built from the supplied problem statement. It provides a polished browser dashboard, a documented FastAPI REST API, SQLite persistence, and practical machine-learning features.

## Features

- **Expense CRUD** — create, list, update, and delete expense records.
- **CSV import** — accepts a spreadsheet export and categorises records automatically.
- **Automatic categorisation** — TF-IDF text features + Multinomial Naive Bayes, with explainable merchant-keyword rules for common transaction descriptions.
- **Analytics** — monthly, weekly, and category-level summaries.
- **Forecasting** — a scikit-learn `LinearRegression` model predicts a future monthly spend total from historic monthly data.
- **Anomaly detection** — `IsolationForest` flags unusual transactions, then category-relative statistics avoid flagging recurring costs such as rent.
- **Recommendations** — transparent budget recommendations based on category limits and the forecast.
- **Interactive frontend** — responsive vanilla HTML/CSS/JS dashboard served directly by FastAPI. Add/edit/delete/import actions use the Python REST API rather than browser-only mock data.
- **Interactive OpenAPI docs** — FastAPI automatically provides Swagger UI at `/docs`.

## Technology

| Layer | Technology |
| --- | --- |
| API | FastAPI + Pydantic |
| Storage | SQLite (`data/expenses.db`) |
| Machine learning | scikit-learn, NumPy |
| Frontend | HTML, CSS, JavaScript |
| Server | Uvicorn |

## Run locally

Requires **Python 3.10+**.

```bash
cd personal-expense-analyzer
python -m venv .venv
```

Activate the environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies and run the development server:

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Then open:

- Dashboard: **http://127.0.0.1:8000/**
- API Swagger documentation: **http://127.0.0.1:8000/docs**
- API health check: **http://127.0.0.1:8000/api/health**

On its first launch, the application creates `data/expenses.db` and installs a useful demo dataset spanning March–July 2026. Delete that file to reset the application to the seeded data.

## REST endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Service health check |
| `GET` | `/api/categories` | Supported categories |
| `POST` | `/api/categorize?description=...` | Test categorisation without saving |
| `POST` | `/api/expenses` | Add an expense; omit `category` for ML classification |
| `GET` | `/api/expenses` | List expenses; supports `start_date`, `end_date`, `category`, `limit` |
| `GET` | `/api/expenses/{id}` | Read an expense |
| `PUT` | `/api/expenses/{id}` | Update an expense |
| `DELETE` | `/api/expenses/{id}` | Delete an expense |
| `POST` | `/api/expenses/import` | Import a CSV file |
| `POST` | `/api/predict` | Forecast next month (`{"months_ahead": 1}`) |
| `GET` | `/api/analytics?month=2026-07` | Analytics and anomalies |
| `GET` | `/api/recommendations?month=2026-07` | Budget suggestions |

### Create an automatically categorised expense

```bash
curl -X POST http://127.0.0.1:8000/api/expenses \
  -H "Content-Type: application/json" \
  -d '{"name":"Swiggy dinner","amount":542,"date":"2026-07-10"}'
```

Example response fields include `category`, `classification_source`, and `confidence` so the AI decision is observable.

## CSV format

Use UTF-8 CSV files with a header. `name`, `description`, or `merchant` are accepted as the transaction field.

```csv
date,name,amount,category
2026-07-10,Swiggy order,542,
2026-07-10,Uber ride,286,Transport
10/07/2026,Electricity Bill,1600,Utilities
```

A valid named category is kept; blank or unknown categories are classified by the ML pipeline.

## Project structure

```text
personal-expense-analyzer/
├── app/
│   ├── main.py          # FastAPI routes, CSV import, analytics, recommendations
│   ├── database.py      # SQLite schema, seed data and repository functions
│   ├── ml_service.py    # Categorisation, forecasting, anomaly detection
│   └── schemas.py       # Typed request/response models
├── static/
│   └── index.html       # Responsive dashboard, served by the Python app
├── data/                # SQLite database created at first run
├── requirements.txt
└── README.md
```

## ML design notes

1. **Text categorisation** — The app fits a `TfidfVectorizer(ngram_range=(1, 2))` and `MultinomialNB` on labelled merchant/description examples at startup. Keyword rules provide high-confidence classifications for recognisable merchants; otherwise the Naive Bayes probability is returned.
2. **Forecast** — Transactions are aggregated into monthly totals. `LinearRegression` receives an ordinal month index and predicts the requested future month. When there is only one month of data, the API safely falls back to that monthly baseline.
3. **Anomalies** — `IsolationForest` receives log-scaled expense amount and weekday features. Its result is combined with category mean/standard deviation to provide an explainable, high-value outlier list.

> For production, add authentication, per-user database ownership, encrypted backups, model monitoring/retraining, strict CORS origins, and a PostgreSQL database.
