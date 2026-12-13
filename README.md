# PredictLab

PredictLab is a web application that makes predictions from your own data. Upload a CSV or
Excel file, choose the column you want to predict, and the app trains several machine
learning models, compares them and explains the result in plain language. You can then
predict new rows or forecast future values.

It is written in Python with Django. There is no hand-written JavaScript: pages are Django
templates with Bootstrap 5, and charts are generated on the server with Plotly.

## Features

- **Explore:** paginated preview, column types, missing values, distributions and a
  correlation heatmap for a target column you choose.
- **Train:** a three-step wizard picks the target, the input columns and the options.
  Identifier columns are left out and the problem type is detected automatically.
- **Compare:** a leaderboard, evaluation charts, feature importance and a short summary such as
  "The best model is Random Forest. On average its price predictions are off by 12,400."
- **Predict:** a form generated from the training columns for single rows, or a CSV file
  for many rows. All predictions are kept in a history.
- **Forecast:** Holt-Winters, SARIMA and a naive baseline, with a 95% interval and CSV download.
- **Manage models:** rename, delete, set the active model of a dataset, download the fitted
  pipeline (`.joblib`) and a model card.

Every user sees only their own datasets, models, predictions and forecasts.

## Screenshots

| Page | Image |
| --- | --- |
| Dataset charts | _add `docs/dataset.png`_ |
| Leaderboard | _add `docs/leaderboard.png`_ |
| Single prediction | _add `docs/prediction.png`_ |
| Forecast | _add `docs/forecast.png`_ |

## Run with Docker

You need Docker with Compose.

```bash
docker compose up --build
```

Open <http://localhost:8000>. Migrations run automatically. To load the demo data, run this in
a second terminal:

```bash
docker compose exec web python manage.py seed_demo
```

Then log in with the demo account:

| Username | Password |
| --- | --- |
| `demo` | `demo-predictlab` |

The command uploads the three sample datasets, trains models for house prices and customer
churn, and forecasts monthly sales. It skips whatever already exists; add `--reset` to start
again. Set `DEMO_PASSWORD` to choose another password.

## Run locally

You need Python 3.12 or newer. PostgreSQL 16 and Redis are the default services.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
python manage.py migrate
python manage.py seed_demo
python manage.py runserver
```

Start the worker in a second terminal:

```bash
celery -A config worker --loglevel=info       # Windows: add --pool=solo
```

**Without PostgreSQL and Redis:** change two lines in `.env`. Jobs then run inside the web
request, so a page takes as long as its training job, and no worker is needed.

```ini
DATABASE_URL=sqlite:///db.sqlite3
CELERY_TASK_ALWAYS_EAGER=True
```

## Configuration

Settings come from environment variables or `.env`. See [.env.example](.env.example).

| Variable | Purpose | Default |
| --- | --- | --- |
| `DJANGO_SETTINGS_MODULE` | `config.settings.dev` or `config.settings.prod` | `config.settings.dev` |
| `SECRET_KEY` | Django secret key, required in production | none |
| `ALLOWED_HOSTS` | Comma-separated host names, required in production | none |
| `CSRF_TRUSTED_ORIGINS` | Comma-separated origins, such as `https://example.com` | none |
| `USE_HTTPS` | Redirect to HTTPS and use secure cookies in production | `True` |
| `DATABASE_URL` | Database connection | local PostgreSQL |
| `REDIS_URL` | Celery broker | local Redis |
| `CELERY_TASK_ALWAYS_EAGER` | Run jobs inside the web request | `False` |
| `ML_RANDOM_SEED` | Default seed for splits, models and simulations | `42` |
| `ML_N_JOBS` | Threads per model | `2` |
| `ML_MAX_TRAINING_ROWS` | Larger datasets are sampled down to this size | `50000` |
| `DEMO_PASSWORD` | Password of the demo user | `demo-predictlab` |

The default Compose setup uses the development settings and listens on `127.0.0.1` only. For a
deployment, set `DJANGO_SETTINGS_MODULE=config.settings.prod` and the required variables, and
put a reverse proxy with HTTPS in front that sets `X-Forwarded-Proto`.

## How the machine learning works

### Pipeline

1. Uploads are cleaned once: every column becomes a number, a date or text. The cleaned copy
   is stored as Parquet.
2. Rows are split into training and test rows. For classification the split keeps the share of
   each class.
3. Everything that learns from data is a step of one scikit-learn `Pipeline`:
   - numbers: fill gaps with the median, then standardise
   - dates: extract year, month and day, fill gaps, then standardise
   - categories: mark gaps as "missing", then one-hot encode; rare and unseen values share a column
4. Because the steps are fitted on training rows only, also inside each cross-validation fold,
   no information leaks from the test rows.

### Models

| Problem | Algorithms |
| --- | --- |
| Regression | Linear Regression, Ridge, Random Forest, Gradient Boosting, XGBoost |
| Classification | Logistic Regression, Random Forest, Gradient Boosting, XGBoost, KNN |

Gradient Boosting uses scikit-learn's histogram version, which stays fast on large tables.
XGBoost is optional: if the package is missing, the other models are trained without it.
With "Tune hyperparameters", `RandomizedSearchCV` tries ten settings per algorithm.

A numeric target with more than 20 different values (or mostly different values in a small
table) is treated as regression, anything else as classification. You can override this.

### Choosing the best model

Models are ranked by five-fold cross-validation on the training rows: the lowest RMSE for
regression, the highest weighted F1 for classification. The test rows are not used for the
choice, so the metrics in the leaderboard are a fair estimate for new data.

| Metric | Meaning |
| --- | --- |
| MAE | Average size of the error, in the unit of the target |
| RMSE | Like MAE, but large errors count more |
| R² | Share of the variation that the model explains; 1 is perfect, 0 is no better than the average |
| Accuracy | Share of correct predictions |
| Precision, recall, F1 | Correctness and completeness per class, weighted by class size |
| ROC-AUC | How well the model ranks the classes; 0.5 is guessing, 1 is perfect |

Feature importance is permutation importance: how much worse the model gets on test rows when
one column is shuffled. This works the same way for every algorithm.

### Forecasting

The date column is turned into an evenly spaced series, and its rhythm (daily, weekly,
monthly, ...) sets the season length. Each method predicts the latest part of the history
without seeing it. The method with the lowest MAE is fitted again on the whole history and
makes the forecast. MAPE is shown as well.

### Limits

- Uploads: 50 MB and 500 columns. Excel files: first sheet only.
- At least 30 rows to train, and at least 10 rows per class. Smaller classes are left out and
  the results page says so.
- At least 12 periods to forecast.
- A `.joblib` file needs the same package versions and the PredictLab code to load. Load only
  files you trust, because joblib files can run code.

## Sample data

The files in `sample_data/` are synthetic.

| File | Use |
| --- | --- |
| `house_prices.csv` | Regression: predict `price` (800 rows) |
| `customer_churn.csv` | Classification: predict `churned` (1,200 rows) |
| `monthly_sales.csv` | Forecasting: 48 months with trend and seasonality |

## Tests

```bash
pytest
ruff check .
```

Tests use in-memory SQLite and run Celery tasks directly, so no services are needed. To run
them against PostgreSQL, set `TEST_DATABASE_URL`. GitHub Actions does this on every push, and
also starts the Docker Compose stack and loads the demo data.

## Project structure

```text
config/            settings (base, dev, prod, test), URLs, Celery
apps/
  core/            job handling, charts, permissions, seed_demo
  accounts/        registration and login
  datasets/        upload, cleaning, column profiles
  ml/              pipeline, algorithms, metrics, training wizard, model pages
  predictions/     single and batch predictions
  forecasting/     time-series methods and evaluation
templates/         Django templates
sample_data/       example CSV files
tests/             pytest suite
```
