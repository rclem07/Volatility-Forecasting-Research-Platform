
# Volatility Forecasting Research Platform (VFRP)

A Python research pipeline for forecasting **the next five trading days of realized market volatility** and comparing statistical and machine learning models using chronological, out-of-sample evaluation.

**Status:** Core forecasting and evaluation pipeline implemented. AWS integration and documentation improvements in progress.

**Started:** October 2026

## Project Overview

Financial market volatility tends to cluster, meaning periods of large price movements often occur near other turbulent periods. VFRP explores whether more complex machine learning models can improve short-term volatility forecasts compared with simpler, established statistical methods.

The platform downloads historical financial data, validates and stores it in PostgreSQL, engineers volatility-related features, trains forecasting models, and evaluates predictions across different assets and market conditions.

**This is a research and software engineering project, not a live trading system or investment recommendation.**

## Technology Stack

- **Languages:** Python, SQL
- **Data Processing:** pandas, NumPy, yfinance
- **Machine Learning:** PyTorch, scikit-learn
- **Statistical Modeling:** arch
- **Database:** PostgreSQL
- **Infrastructure:** Docker
- **Visualization:** Matplotlib
- **Testing:** pytest
- **Cloud Integration (In Progress):** AWS S3, DynamoDB, boto3
- **Planned Automation:** GitHub Actions (CI)

## Features and Implementation Status

- [x] Ingest 15+ years of historical daily market data across 10 tracked instruments.
- [x] Store historical prices in Dockerized PostgreSQL.
- [x] Implement data validation and feature engineering.
- [x] Calculate historical realized volatility, VIX levels, and trading volume changes.
- [x] Implement Naive, HAR, and GARCH(1,1) forecasting models.
- [x] Build and train a PyTorch MLP neural network.
- [x] Implement expanding-window walk-forward evaluation across nine assets.
- [x] Add data-leakage precautions and automated unit tests.
- [x] Export model predictions and evaluation metrics to CSV.
- [ ] Upload historical datasets to Amazon S3 as Parquet files.
- [ ] Log forecasting experiments and metrics to DynamoDB.
- [ ] Configure GitHub Actions for automated testing.
- [ ] Finalize reproducible setup instructions and documentation.

**Scope decision:** LSTM modeling and volatility-targeting backtesting were considered in the original roadmap but are currently deferred to prioritize cloud integration, testing, and backend engineering.

## How the Pipeline Works

### 1. Data Ingestion

Historical market data is retrieved using the `yfinance` Python library.

The dataset includes nine financial assets:

- SPY
- QQQ
- AAPL
- MSFT
- NVDA
- TSLA
- JPM
- TLT
- GLD

The VIX volatility index is also collected and used as an input feature.

Historical price records are stored in PostgreSQL running inside a Docker container.

A composite primary key consisting of `(ticker, date)` prevents duplicate records for the same ticker and trading day.

### 2. Feature Engineering

Using pandas and NumPy, the pipeline transforms historical financial data into features suitable for volatility forecasting.

The features include:

| Feature | Description |
|---|---|
| vol_1d | Absolute daily logarithmic return |
| vol_5d | Realized volatility over the previous 5 trading days |
| vol_22d | Realized volatility over the previous 22 trading days |
| vix_level | VIX market volatility index level |
| volume_change | Daily percentage change in trading volume |

The prediction target is realized volatility over the **next five trading days**.

### 3. Forecasting Models

Four forecasting approaches were implemented.

**Naive Baseline**

Predicts future five-day volatility using the most recent five-day realized volatility.

This provides a simple benchmark for evaluating more advanced models.

**HAR (Heterogeneous Autoregressive Model)**

Uses scikit-learn's LinearRegression to forecast future volatility based on 1-day, 5-day, and 22-day historical volatility.

HAR captures volatility patterns across multiple time horizons while remaining relatively simple and interpretable.

**GARCH(1,1)**

Uses the Python `arch` library to model time-varying volatility based on past market shocks and conditional variance.

GARCH is useful for capturing volatility clustering.

**PyTorch MLP**

A multilayer perceptron neural network using five financial input features.

Architecture:

- Input layer: 5 features
- Hidden layer 1: 32 neurons with ReLU activation
- Hidden layer 2: 16 neurons with ReLU activation
- Output layer: 1 volatility forecast

The network is trained using MSE loss, backpropagation, and the Adam optimizer.

Training includes feature standardization and early stopping using chronological validation data.

## Evaluation Methodology

The project uses **expanding-window walk-forward evaluation** to measure out-of-sample forecasting performance.

Instead of randomly splitting financial observations, the models are trained on historical data and evaluated on subsequent periods.

The initial evaluation uses approximately five years of historical data (2010–2014) to generate predictions for 2015.

The training window then expands each year.

| Test Period | Training History |
|---|---|
| 2015 | 2010–2014 |
| 2016 | 2010–2015 |
| 2017 | 2010–2016 |
| ... | ... |
| 2026 | 2010–2025 |

The final evaluation year, 2026, contains a partial year of observations.

### Data Leakage Prevention

Several precautions were implemented to reduce data leakage:

- Training and testing periods are separated chronologically.
- The final five eligible training observations are excluded before each test period to avoid overlapping future-volatility targets.
- The MLP's StandardScaler is fitted using training data only.
- Chronological validation data is used for neural network early stopping.

### Evaluation Metrics

Models are compared using:

- **MAE (Mean Absolute Error):** Average absolute difference between predictions and actual values.
- **RMSE (Root Mean Squared Error):** Measures prediction error while penalizing larger errors more heavily.

Metrics are reported in percentage points of daily-scale volatility.

## Results

### SPY Walk-Forward Evaluation (2015–2026)

Each model generated 2,965 out-of-sample predictions for SPY.

| Model | Observations | MAE (pp) | RMSE (pp) |
|---|---:|---:|---:|
| HAR | 2,965 | **0.3142** | 0.5057 |
| GARCH(1,1) | 2,965 | 0.3361 | **0.5049** |
| Naive | 2,965 | 0.3590 | 0.5526 |
| PyTorch MLP | 2,965 | 0.3942 | 0.6025 |

**Key findings:**

- HAR achieved the lowest MAE for SPY.
- GARCH achieved the lowest RMSE for SPY, narrowly outperforming HAR.
- HAR reduced SPY forecasting MAE by approximately **12.5% compared with the Naive baseline**.
- The PyTorch MLP underperformed the simpler statistical models.

Across nine assets and four forecasting models, the evaluation generated approximately **100,000+ out-of-sample forecasts**.

These predictions include overlapping five-day forecasting horizons and should not be interpreted as 100,000+ independent market events.

### SPY Realized Volatility Visualization

The following chart displays SPY's 22-day annualized realized volatility from 2010 onward.

It illustrates volatility clustering and major periods of market stress, including the COVID-19 market crash in March 2020.

![SPY 22-Day Annualized Realized Volatility](charts/spy_volatility.png)

### MLP Training and Validation Loss

The following chart shows training and validation loss during the initial SPY-only MLP training experiment.

This experiment used a separate chronological holdout and should not be confused with the annual walk-forward evaluation.

![MLP Training and Validation Loss](charts/mlp_training_loss.png)

## What Didn't Work and What I Learned

### MLP Underperformance

Despite having a more complex architecture, the PyTorch MLP performed worse than HAR and GARCH in the SPY walk-forward evaluation.

One possible explanation is that the neural network's flexibility made it more difficult to generalize to unseen financial data.

Financial market data contains substantial noise, and relationships learned during one market regime may not remain predictive during another.

However, overfitting has not been conclusively established as the cause.

### Negative Volatility Predictions

The MLP's output layer can produce negative predictions, even though realized volatility cannot be negative.

To address this, negative outputs were clamped to zero during forecasting.

Further diagnostic analysis found:

- Total SPY MLP predictions: 2,965
- Predictions equal to zero: 41
- Percentage of predictions equal to zero: 1.38%
- Contribution of zero predictions to total squared error: 3.63%

These findings suggest that zero-valued predictions contributed to the MLP's forecasting error but were not the primary reason for its underperformance.

### Potential Improvements

Future experiments could include:

- Standardizing the target variable using training-only statistics.
- Using an output activation function that enforces nonnegative forecasts.
- Experimenting with neural network hyperparameters.
- Comparing alternative architectures using chronological validation data.

These improvements have not yet been implemented.

### Main Takeaway

**More complex machine learning models do not necessarily produce more accurate forecasts.**

This project demonstrated the importance of establishing reliable baselines, preventing data leakage, and evaluating models on genuinely unseen historical periods.

## Limitations

- Historical market data is collected through `yfinance`, an unofficial data interface that may contain missing values, corrections, or errors.
- The evaluation covers nine assets and a limited historical period.
- Results may not generalize to other assets, market conditions, or future periods.
- Five-day forecasting targets overlap, meaning individual prediction errors are not statistically independent.
- The MLP is an initial implementation rather than a fully optimized neural network.
- Forecasting accuracy does not establish the profitability of a trading strategy.
- The project does not currently implement live trading or a trading-cost-aware backtest.
- AWS storage and experiment logging are still being integrated.

## Running the Project

### Prerequisites

- Python
- PostgreSQL
- Docker
- Project Python dependencies
- Historical market data retrieved using yfinance

AWS access is not required to run the existing local evaluation.

### Setup

Clone the repository and open the project directory.

Create and activate a Python virtual environment.

Install the project's Python dependencies.

Configure and start PostgreSQL using Docker.

Initialize the database and run the ingestion and feature engineering scripts to generate the historical feature dataset.

Detailed dependency installation and database initialization instructions are still being finalized.

### Run the Walk-Forward Evaluation

From the project root:

```powershell
python -m src.evaluate
```

This generates predictions from all four forecasting models and exports the results to CSV.

Generated files include:

- `data/walk_forward_predictions.csv`
- `data/walk_forward_summary.csv`
- `data/walk_forward_yearly_summary.csv`

### Run Unit Tests

```powershell
python -m pytest tests/ -v
```

The tests help validate feature calculations and evaluation logic.

## Cloud Integration (In Progress)

The next development phase focuses on adding AWS infrastructure and automated testing.

### Amazon S3

Historical financial datasets will be exported as Parquet files and uploaded to a private S3 bucket using `boto3`.

This will demonstrate cloud-based object storage and programmatic AWS integration.

### Amazon DynamoDB

A DynamoDB table named `experiments` will store experiment metadata, including:

- Experiment ID
- Model name
- Parameters
- Evaluation metrics
- Timestamp

This will provide a record of forecasting experiments that can be retrieved and compared.

### GitHub Actions

Continuous Integration will be configured to automatically run Python unit tests when code is pushed to the repository or a pull request is opened.

This will help detect errors and regressions during development.

## Future Development

Once AWS integration and documentation are complete, development will focus on a separate backend API project.

Planned improvements include:

- Building REST endpoints using FastAPI.
- Connecting the API to PostgreSQL.
- Exposing forecasting results programmatically.
- Adding automated API tests.
- Containerizing and deploying the backend application.

The longer-term roadmap also includes exploring C++ optimization for computationally intensive operations.
