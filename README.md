
# Volatility Forecasting Research Platform (VFRP)

A Python-based research and data engineering platform for forecasting short-term financial market volatility using statistical and machine learning models.

VFRP combines historical data ingestion, PostgreSQL storage, feature engineering, volatility forecasting, walk-forward evaluation, AWS cloud integration, and automated testing.

**Status:** Core pipeline, AWS integration, and CI implemented.

**Started:** October 2026

## Project Overview

Financial market volatility tends to cluster, meaning periods of large price movements often occur near other turbulent periods.

VFRP investigates whether more complex machine learning models improve short-term volatility forecasts compared with simpler statistical approaches.

The platform forecasts realized volatility over the next five trading days and evaluates models using chronological, out-of-sample predictions.

The project emphasizes:

- Reproducible data processing
- Reliable statistical baselines
- Data leakage prevention
- Honest model evaluation
- Cloud storage and experiment tracking
- Automated software testing

This is a research and software engineering project, not a live trading system.

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python, SQL |
| Data Processing | pandas, NumPy, yfinance |
| Machine Learning | PyTorch, scikit-learn |
| Statistical Modeling | arch |
| Database | PostgreSQL |
| Infrastructure | Docker |
| Cloud | AWS S3, DynamoDB, boto3 |
| Data Storage Format | Apache Parquet |
| Testing | pytest |
| Continuous Integration | GitHub Actions |
| Visualization | Matplotlib |
| Version Control | Git, GitHub |

## Implemented Features

- [x] Ingest 15+ years of historical financial data across 10 instruments.
- [x] Store historical prices in Dockerized PostgreSQL.
- [x] Validate financial data and calculate volatility features.
- [x] Implement Naive, HAR, and GARCH(1,1) forecasting models.
- [x] Implement a PyTorch multilayer perceptron (MLP).
- [x] Evaluate forecasts using expanding-window walk-forward validation.
- [x] Implement data leakage precautions and automated unit tests.
- [x] Export predictions and evaluation results to CSV.
- [x] Visualize historical SPY realized volatility.
- [x] Upload raw and processed datasets to AWS S3 as Parquet files.
- [x] Store forecasting experiment summaries in Amazon DynamoDB.
- [x] Configure GitHub Actions to automatically run Python unit tests.

LSTM modeling and volatility-targeting backtesting were considered in the original roadmap but deferred in favor of cloud integration, testing, and backend engineering.

## System Architecture

The platform consists of several components.

### Data Pipeline

1. Retrieve historical financial data using yfinance.
2. Validate incoming records.
3. Store prices in PostgreSQL.
4. Calculate volatility features using pandas and NumPy.
5. Generate forecasts using statistical and neural network models.
6. Evaluate predictions using expanding-window walk-forward testing.
7. Export predictions, metrics, and visualizations.

### Cloud Integration

AWS services extend the existing local pipeline:

**Amazon S3**

Historical datasets are exported as Parquet files and uploaded to a private S3 bucket using boto3.

Objects are organized into:

- `raw/historical_prices.parquet`
- `processed/historical_features.parquet`

PostgreSQL remains the local source of historical price records. S3 provides additional cloud-based object storage for dataset exports.

**Amazon DynamoDB**

Forecasting evaluation summaries are stored in a DynamoDB table named `experiments`.

Each uploaded record includes:

- Unique experiment ID
- Shared upload run ID
- Financial asset ticker
- Forecasting model
- Number of observations
- MAE and RMSE
- Upload timestamp

DynamoDB provides managed NoSQL storage for experiment metadata. It does not replace PostgreSQL.

**GitHub Actions**

A CI workflow runs automatically on pushes and pull requests targeting the `main` branch.

The workflow:

1. Checks out the repository.
2. Configures Python.
3. Installs project dependencies.
4. Runs the pytest suite.

The workflow currently runs nine automated unit tests successfully.

Cloud integration and database services are not exercised by the existing GitHub Actions unit-test workflow.

## Data Ingestion

The pipeline retrieves daily market information using yfinance.

Nine assets are evaluated:

- SPY
- QQQ
- AAPL
- MSFT
- NVDA
- TSLA
- JPM
- TLT
- GLD

The VIX index is also collected and used as a market feature.

Historical data is stored in the PostgreSQL `prices` table.

The table contains:

- Ticker
- Date
- Open
- High
- Low
- Close
- Adjusted close
- Volume

A composite primary key on `(ticker, date)` prevents duplicate records for the same asset and trading day.

Ingestion uses PostgreSQL's `ON CONFLICT` functionality to update existing records when necessary.

## Feature Engineering

The feature engineering pipeline calculates volatility-related indicators.

| Feature | Description |
|---|---|
| `vol_1d` | Absolute daily logarithmic return |
| `vol_5d` | Five-day realized volatility |
| `vol_22d` | Twenty-two-day realized volatility |
| `vix_level` | VIX volatility index level |
| `volume_change` | Daily percentage change in volume |

The prediction target is realized volatility over the next five trading days.

The features are calculated using historical information available at the prediction date, while the future target is used for training and evaluation.

## Forecasting Models

Four models are compared.

### Naive Baseline

Uses the most recent five-day realized volatility as the forecast for the next five trading days.

This establishes a simple benchmark.

### HAR

The Heterogeneous Autoregressive model uses historical volatility across 1-day, 5-day, and 22-day horizons.

It is implemented with scikit-learn's linear regression.

### GARCH(1,1)

Models changing conditional volatility using past shocks and variance information.

Implemented using the Python `arch` library.

### PyTorch MLP

A multilayer perceptron using five input features.

Architecture:

- 5 input features
- 32-neuron hidden layer with ReLU
- 16-neuron hidden layer with ReLU
- 1 output neuron

The MLP is trained using:

- Mean Squared Error loss
- Adam optimization
- Backpropagation
- Training-only feature standardization
- Chronological validation and early stopping

Negative volatility predictions are clamped to zero during forecasting.

## Evaluation Methodology

VFRP uses expanding-window walk-forward evaluation.

Models train on historical observations and generate predictions for subsequent periods.

The initial training period begins in 2010, with yearly out-of-sample evaluation beginning in 2015.

For each subsequent year, the training window expands to incorporate additional historical data.

| Test Year | Training Period |
|---|---|
| 2015 | 2010–2014 |
| 2016 | 2010–2015 |
| 2017 | 2010–2016 |
| ... | ... |
| 2026 | 2010–2025 |

The 2026 evaluation covers a partial year.

### Data Leakage Prevention

The pipeline includes several precautions:

- Chronological separation of training and testing data.
- Exclusion of the final five eligible training observations to prevent future-target overlap with the test period.
- Training-only fitting of the MLP feature scaler.
- Chronological validation for neural network early stopping.

### Evaluation Metrics

**Mean Absolute Error (MAE)** measures the average absolute difference between forecasts and observed volatility.

**Root Mean Squared Error (RMSE)** penalizes larger forecasting errors more heavily.

Results are reported in percentage points of daily-scale volatility.

## Results

### SPY Walk-Forward Results (2015–2026)

| Model | Observations | MAE (pp) | RMSE (pp) |
|---|---:|---:|---:|
| HAR | 2,965 | **0.3142** | 0.5057 |
| GARCH(1,1) | 2,965 | 0.3361 | **0.5049** |
| Naive | 2,965 | 0.3590 | 0.5526 |
| PyTorch MLP | 2,965 | 0.3942 | 0.6025 |

### Key Findings

- HAR achieved the lowest SPY MAE.
- GARCH achieved the lowest SPY RMSE.
- HAR reduced SPY MAE by approximately 12.5% relative to the Naive baseline.
- The MLP underperformed the simpler statistical models.

The evaluation covers nine assets and four forecasting models.

Complete evaluation summaries are generated locally when the pipeline runs.

### Historical Volatility Visualization

The chart below visualizes SPY's 22-day annualized realized volatility and illustrates volatility clustering during different market conditions.

![SPY Realized Volatility](charts/spy_volatility.png)

### MLP Training and Validation

The following chart displays the training and validation loss from an initial SPY-only MLP training experiment.

![MLP Training Loss](charts/mlp_training_loss.png)

## What Didn't Work

### MLP Underperformance

The PyTorch MLP did not outperform HAR or GARCH in the SPY walk-forward evaluation.

The added model complexity did not translate into better out-of-sample forecasting accuracy.

Potential explanations include the noisy nature of financial data, changing market conditions, neural network training choices, and limited generalization.

These explanations remain hypotheses rather than conclusively established causes.

### Zero-Valued MLP Predictions

The MLP uses an unrestricted output layer, which can produce negative volatility predictions.

Because volatility cannot be negative, those predictions are clamped to zero.

Diagnostic analysis of SPY predictions found:

| Metric | Result |
|---|---:|
| Total MLP predictions | 2,965 |
| Zero-valued predictions | 41 |
| Percentage of zero predictions | 1.38% |
| Share of total squared error from zero predictions | 3.63% |

This suggests zero-valued predictions contributed to forecasting error but were not the main reason for the MLP's underperformance.

### Potential Future Improvements

- Standardize the volatility target during training.
- Experiment with nonnegative output transformations.
- Evaluate alternative neural network architectures.
- Improve hyperparameter selection using chronological validation.

These improvements have not yet been implemented.

### Research Takeaway

More complex machine learning models do not necessarily improve predictive accuracy.

Reliable baselines, leakage prevention, chronological validation, and transparent reporting are essential when evaluating forecasting models.

## Project Structure

```text
.github/
  workflows/
    tests.yml

charts/
  mlp_training_loss.png
  spy_volatility.png

data/
  by_ticker/
  historical_features.csv
  walk_forward_predictions.csv
  walk_forward_summary.csv
  walk_forward_yearly_summary.csv

sql/
  schema.sql

src/
  baselines.py
  calculations.py
  cloud.py
  database.py
  evaluate.py
  experiments.py
  features.py
  forecast_models.py
  ingest.py
  mlp_forecast.py
  neural_models.py
  neural_training.py
  validation.py
  visualization.py

tests/
  test_evaluate.py
  test_features.py

.gitignore
README.md
requirements.txt
```

The `data/` directory contains locally generated files that are excluded from Git version control.

## Local Setup

The following instructions describe the intended local development workflow. A complete installation from a fresh clone has not yet been independently verified.

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_REPOSITORY_DIRECTORY>
```

Replace the placeholders with the repository URL and directory name.

### 2. Create a Python Virtual Environment

Python 3.13 is used for development and GitHub Actions.

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Start PostgreSQL

The project uses PostgreSQL running in Docker.

For an existing local container named `vfrp-postgres`:

```powershell
docker start vfrp-postgres
```

For a new installation, create a PostgreSQL container with port 5432 exposed and a persistent data volume.

The database connection used by `src/database.py` expects:

- Host: `127.0.0.1`
- Port: `5432`
- Database: `postgres`
- User: `postgres`
- Password: Supplied through `PGPASSWORD`

### 5. Configure the Local Database Password

Set the environment variable in the same terminal used to run Python:

```powershell
$env:PGPASSWORD = "<YOUR_POSTGRES_PASSWORD>"
```

Do not commit database passwords or AWS credentials to Git.

### 6. Initialize the Database Schema

For the existing Docker container, execute:

```powershell
Get-Content sql/schema.sql | docker exec -i vfrp-postgres psql -U postgres -d postgres
```

The schema creates the `prices` table if it does not already exist.

### 7. Ingest Historical Data

```powershell
python -m src.ingest
```

The script retrieves financial data and inserts or updates historical records in PostgreSQL.

### 8. Generate Features

```powershell
python -m src.features
```

This script loads historical prices, validates the dataset, calculates volatility features, exports processed data, and creates the SPY visualization.

### 9. Run the Evaluation

```powershell
python -m src.evaluate
```

The evaluation generates walk-forward predictions and exports results including:

- `data/walk_forward_predictions.csv`
- `data/walk_forward_summary.csv`
- `data/walk_forward_yearly_summary.csv`

Training and evaluating all models may require substantial computation time.

### 10. Run Tests

```powershell
python -m pytest tests/ -v
```

The current test suite contains nine tests.

## AWS Setup

AWS integration is optional for running the local forecasting pipeline.

The cloud functionality requires an AWS account, appropriate IAM permissions, and authenticated AWS SDK credentials.

### Amazon S3

Create a private S3 bucket in `us-east-2` and configure its name in the terminal:

```powershell
$env:VFRP_S3_BUCKET = "<YOUR_BUCKET_NAME>"
```

Ensure `PGPASSWORD` is also configured and PostgreSQL is running.

To export the historical prices to S3:

```powershell
python -m src.cloud
```

The current script's main entry point uploads raw historical price records.

The module also provides a function for uploading processed feature data.

### Amazon DynamoDB

Create a DynamoDB table with the following configuration:

- Table name: `experiments`
- Partition key: `experiment_id`
- Key type: String
- Region: `us-east-2`

To upload existing evaluation summaries:

```powershell
python -m src.experiments
```

This reads `data/walk_forward_summary.csv` and writes individual model/asset evaluation records to DynamoDB.

Each execution creates a new batch of records. Running the command repeatedly with unchanged results will create additional experiment records.

The script stores metrics from the saved CSV; it does not automatically rerun the forecasting models.

## Continuous Integration

GitHub Actions is configured in:

`.github/workflows/tests.yml`

The workflow runs on pushes and pull requests targeting `main`.

It installs the project's dependencies and executes:

```bash
python -m pytest tests/ -v
```

All nine automated tests have passed in the GitHub Actions environment.

The workflow provides Continuous Integration, not automatic application deployment.

## Limitations

- Historical market data is retrieved through the unofficial yfinance interface and may contain errors or revisions.
- The evaluated asset universe is relatively small.
- Forecasting relationships may change across market regimes.
- Overlapping five-day forecast horizons mean prediction errors are not independent observations.
- Neural network hyperparameters have not been exhaustively optimized.
- Forecast accuracy does not imply trading profitability.
- No live trading functionality is implemented.
- Cloud functionality requires AWS credentials, appropriate access permissions, and potentially billable AWS resources.
- End-to-end reproducibility from a completely fresh installation still requires final verification.

## Disclaimer

This project is intended for research, education, and software engineering practice.

It is not a live trading platform, and its forecasts are not investment recommendations.
