# Toronto Neighbourhood Crime Forecasting

## Live Demo

- **Interactive dashboard:** https://toronto-crime-forecasting-1.onrender.com

The dashboard is hosted on Render's free tier, so the first visit after a quiet period can take about a minute to load.

## Project Overview

This project uses historical Toronto police-reported crime data to analyse crime patterns and forecast monthly recorded crime counts across Toronto's 158 neighbourhoods.

The objective is to explore how machine learning can identify historical patterns and generate neighbourhood-level forecasts using time-based features.

The project covers data preparation, exploratory data analysis, feature engineering, model development, chronological evaluation, recursive forecasting, an automated monthly data refresh, a forecast API, and an interactive dashboard.

## Objectives

- Analyse historical crime patterns across Toronto.
- Identify long-term trends and seasonal variations.
- Develop monthly neighbourhood-level forecasting models.
- Compare baseline forecasting methods with machine learning algorithms.
- Evaluate model performance using chronological data splits.
- Analyse prediction errors and neighbourhood-level model limitations.
- Keep the data and forecasts current through an automated pipeline.
- Explore responsible applications of public safety data.

## Data Source

**Toronto Open Data – Major Crime Indicators / Community Safety Indicators**

Official dataset: https://open.toronto.ca/dataset/major-crime-indicators/

The dataset contains police-reported crime information, including occurrence dates, crime categories, offence types, and neighbourhood information.

The five crime categories include:

1. Assault
2. Auto Theft
3. Break and Enter
4. Robbery
5. Theft Over

### Data Preparation

- Initial exploration used a download of 486,204 records.
- Filtered records from January 2014 onward.
- Excluded records with an unspecified neighbourhood (`NSA`).
- Aggregated distinct crime event IDs by neighbourhood and month.
- Created a complete monthly dataset covering 158 neighbourhoods.
- The current processed dataset has 24,174 neighbourhood-month records from January 2014 to September 2026.

The forecasting target is the monthly count of distinct recorded crime events per neighbourhood.

Raw datasets are not included in this repository. The refresh script downloads the data directly from the official Toronto Police open data service.

## Technologies

- Python
- NumPy and Pandas
- Matplotlib and Plotly
- Scikit-learn, SciPy and Statsmodels
- Streamlit (dashboard)
- FastAPI and Uvicorn (API)
- GitHub Actions (automated refresh)
- Render (hosting)
- Jupyter Notebook
- Git and GitHub

## Methodology

The project follows these stages:

1. Data acquisition and exploration.
2. Data cleaning and preparation.
3. Monthly neighbourhood-level crime aggregation.
4. Exploratory data analysis.
5. Trend and seasonality analysis.
6. Feature engineering using historical crime counts.
7. Chronological training, validation, and test splits.
8. Baseline forecasting.
9. Machine learning model development.
10. Model evaluation and error analysis.
11. Recursive six-month neighbourhood forecasting.
12. Automation, API and dashboard.

## Forecasting Approaches

### Baseline and Statistical Methods

- Naive forecasting.
- Seasonal naive forecasting.
- Moving averages.
- Holt-Winters exponential smoothing.
- SARIMA.

### Machine Learning

- Random Forest Regressor.
- Gradient Boosting Regressor.

Gradient Boosting was selected for the final neighbourhood-level forecasting model (200 trees, learning rate 0.05, maximum depth 2, Huber loss).

## Feature Engineering

The selected model uses seven features:

| Feature | Description |
|---|---|
| `lag_1` | Previous month's crime count |
| `lag_2` | Crime count from two months earlier |
| `lag_3` | Crime count from three months earlier |
| `lag_12` | Crime count from the same month in the previous year |
| `rolling_mean_3` | Average crime count over the previous three months |
| `rolling_mean_12` | Average crime count over the previous twelve months |
| `month` | Calendar month |

Rolling averages use historical values only to prevent future-data leakage.

## Model Evaluation

The selected Gradient Boosting model uses chronological data splits:

| Dataset | Period |
|---|---|
| Training | January 2015 – December 2020 |
| Validation | January 2021 – December 2023 |
| Testing | January 2024 – December 2025 |

### Final Test Results

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 4.214 |
| Root Mean Squared Error (RMSE) | 5.648 |

The model was evaluated using rolling one-step-ahead predictions: actual historical observations become available as each subsequent month is predicted, while model weights remain fixed.

These results should not be interpreted as the expected error of a six-month recursive forecast.


## Backtest of the Six-Month Forecasts

The one-step-ahead test above does not measure the six-month recursive forecast that the project actually produces, so `src/backtest.py` tests it directly. At each of 40 past forecast origins (December 2022 – March 2026) the model is retrained using only the data available at that time, forecasts the next six months for all 158 neighbourhoods, and is compared with what was later recorded (about 38,000 forecasts).

Mean absolute error (incidents per neighbourhood per month, lower is better):

| Months ahead | Gradient Boosting | 12-month average | Same month last year |
|---:|---:|---:|---:|
| 1 | 4.28 | 4.42 | 6.06 |
| 2 | 4.38 | 4.50 | 6.02 |
| 3 | 4.49 | 4.59 | 6.00 |
| 4 | 4.57 | 4.66 | 5.98 |
| 5 | 4.64 | 4.72 | 5.96 |
| 6 | 4.65 | 4.73 | 5.94 |

Key findings:

- Error grows slowly with the forecast horizon: from 4.28 at one month ahead to 4.65 at six months.
- The model beats last year's same month by 22–29% and a 3-month average by 7–8%, but beats a plain trailing 12-month average by only 2–3%. Most of the forecast signal comes from each neighbourhood's recent level.
- Error scales with neighbourhood size: at six months ahead the average error is 3.0 incidents in the smallest quarter of neighbourhoods (about 9 incidents a month) and 7.4 in the largest quarter (about 40).
- The model slightly over-predicts and drifts upward with the horizon (+0.45 incidents per neighbourhood-month at six months). City-wide monthly totals are off by about 5% at one month ahead and 8% at six months.
- Recent months are back-filled in the source data. June 2026 counts rose by 5.8% between two downloads about four weeks apart, so the latest month is likely undercounted. This lowers the forecast starting point and exaggerates apparent over-prediction in the newest months.

### Forecast Ranges

Because errors grow with the level of crime, the dashboard shows an 80% range of `forecast ± q × √forecast`, where `q` comes from the backtest for each forecast horizon (`src/make_intervals.py`). Actual values fell inside the range 75–83% of the time depending on neighbourhood size. The ranges are not refreshed by the monthly automation; re-run the backtest to update them.
## Neighbourhood-Level Forecasting

The final model is retrained on all prepared historical records every time the data is refreshed.

It generates six monthly predictions for each of the 158 neighbourhoods using recursive multi-step forecasting: each predicted month is fed back in as an input for the next.

The current forecasts cover **October 2026 – March 2027** (948 predictions), based on data through September 2026.

Outputs are saved in:

- `data/processed/neighbourhood_crime_forecasts.csv`
- `data/processed/neighbourhood_crime_forecast_summary.csv`
- `models/neighbourhood_crime_model.pkl`

The summary ranks neighbourhoods by their predicted six-month recorded crime totals.

## Automated Monthly Refresh

A GitHub Actions workflow (`.github/workflows/monthly-crime-refresh.yml`) runs on the first day of every month, and can also be started manually.

It runs `src/refresh_and_forecast.py`, which:

1. Downloads the latest records from the Toronto Police open data service (`src/update_crime_data.py`).
2. Rebuilds the monthly neighbourhood dataset.
3. Retrains the model and generates new forecasts (`src/run_forecasting.py`).
4. Commits the updated data, forecasts and model back to the repository.

The hosted dashboard redeploys automatically when the repository changes.

## Interactive Dashboard

The Streamlit dashboard (`dashboard/app.py`) lets you:

- Select any of the 158 neighbourhoods.
- Compare actual history with the six-month forecast on one chart.
- See the forecast against the same months last year.
- View the neighbourhood's rank among all 158.
- Browse the top neighbourhoods by forecast total.
- Download the forecasts as CSV.

Run it locally:

```bash
python -m streamlit run dashboard/app.py
```

When hosting on Render, use this start command:

```bash
streamlit run dashboard/app.py --server.port $PORT --server.address 0.0.0.0
```

## API

The FastAPI service (`api/main.py`) exposes the forecasts:

| Endpoint | Description |
|---|---|
| `/` | Health check |
| `/neighbourhoods` | List of all neighbourhoods |
| `/forecast-summary` | Six-month totals for every neighbourhood |
| `/forecast/{neighbourhood}` | Monthly forecast for one neighbourhood |

Run it locally:

```bash
uvicorn api.main:app --reload
```

Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

## Repository Structure

```text
toronto-crime-forecasting/
│
├── .github/workflows/
│   └── monthly-crime-refresh.yml
│
├── api/
│   └── main.py
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── monthly_neighbourhood_crime.csv
│       ├── neighbourhood_crime_forecasts.csv
│       ├── neighbourhood_crime_forecast_summary.csv
│       └── forecast_intervals.csv
│
├── models/
│   └── neighbourhood_crime_model.pkl
│
├── notebooks/
│   ├── 01_toronto_crime_data_exploration.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   └── 03_neighbourhood_crime_forecasting.ipynb
│
├── src/
│   ├── update_crime_data.py
│   ├── run_forecasting.py
│   ├── refresh_and_forecast.py
│   ├── backtest.py
│   └── make_intervals.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

## How to Run the Project

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

4. Refresh the data and regenerate the forecasts:

```bash
python src/refresh_and_forecast.py
```

5. Optionally re-run the backtest and rebuild the forecast ranges (the backtest writes `data/processed/backtest_results.csv`, which is not tracked in Git):

```bash
python src/backtest.py
python src/make_intervals.py
```

6. Start the dashboard or the API using the commands above.

The notebooks can be run in numerical order to reproduce the exploration and model development.

## Data Limitations and Ethical Considerations

This project uses police-recorded crime incidents. Recorded incidents do not represent all crime or the true underlying level of criminal activity.

Potential limitations include:

- Under-reporting of incidents.
- Changes in reporting practices.
- Missing or incomplete geographic information.
- Changes in crime patterns over time.
- Bias in recorded crime data.
- Incidents being added to the dataset after a delay, so the most recent months may be undercounted.
- Increasing uncertainty in recursive multi-step forecasts.

The forecasts represent aggregate recorded crime counts, not individual risk or neighbourhood safety scores.

Predictions should not be used to label individuals or communities, justify discriminatory policing, or make decisions about individuals.

## Future Improvements

- Treat the most recent month as provisional (or forecast from the last complete month) and test whether this improves accuracy.
- Re-run the backtest on a schedule so the forecast ranges stay current.
- Develop crime-category-specific models and add neighbourhood-level features, to try to beat the trailing 12-month average by a wider margin.
- Incorporate relevant demographic and socioeconomic indicators.
- Explore geospatial analysis.

## Author

An independent machine learning and data science project by Ankit Sharma.