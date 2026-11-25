# Toronto Neighbourhood Crime Forecasting

## Project Overview

This project uses historical Toronto police-reported crime data to analyse crime patterns and forecast monthly recorded crime counts across Toronto's 158 neighbourhoods.

The objective is to explore how machine learning can identify historical patterns and generate neighbourhood-level forecasts using time-based features.

The project covers data preparation, exploratory data analysis, feature engineering, model development, chronological evaluation, and recursive forecasting.

## Objectives

- Analyse historical crime patterns across Toronto.
- Identify long-term trends and seasonal variations.
- Develop monthly neighbourhood-level forecasting models.
- Compare baseline forecasting methods with machine learning algorithms.
- Evaluate model performance using chronological data splits.
- Analyse prediction errors and neighbourhood-level model limitations.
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

- Analysed the original dataset containing 486,204 records.
- Filtered records from January 2014 onward.
- Excluded records with an unspecified neighbourhood (`NSA`).
- Aggregated distinct crime event IDs by neighbourhood and month.
- Created a complete monthly dataset covering 158 neighbourhoods.
- Generated 23,700 neighbourhood-month records from January 2014 to June 2026.

The forecasting target is the monthly count of distinct recorded crime events per neighbourhood.

Raw datasets are not included in this repository. Refer to the official Toronto Open Data source.

## Technologies

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- SciPy
- Statsmodels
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

Gradient Boosting was selected for the final neighbourhood-level forecasting model.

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

## Neighbourhood-Level Forecasting

The final model was retrained using all prepared historical records through June 2026.

It generated six monthly predictions for each of the 158 neighbourhoods:

- Forecast period: July–December 2026.
- Total predictions: 948.
- Forecast approach: Recursive multi-step forecasting.

The forecast outputs are saved in:

- `data/processed/neighbourhood_crime_forecasts_2026.csv`
- `data/processed/neighbourhood_crime_forecast_summary_2026.csv`

The summary ranks neighbourhoods by their predicted six-month recorded crime totals.

**Important:** These projections use data only through June 2026. They are not updated forecasts based on information available after that date.

## Repository Structure

```text
toronto-crime-forecasting/
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── monthly_neighbourhood_crime.csv
│       ├── neighbourhood_crime_forecasts_2026.csv
│       └── neighbourhood_crime_forecast_summary_2026.csv
│
├── notebooks/
│   ├── 01_toronto_crime_data_exploration.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   └── 03_neighbourhood_crime_forecasting.ipynb
│
├── src/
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

4. Download the official Toronto crime dataset.
5. Place the raw dataset in the appropriate local data directory.
6. Run the notebooks in numerical order.

Raw data is excluded from Git tracking. The processed data and forecast outputs are included in the project workflow.

## Data Limitations and Ethical Considerations

This project uses police-recorded crime incidents. Recorded incidents do not represent all crime or the true underlying level of criminal activity.

Potential limitations include:

- Under-reporting of incidents.
- Changes in reporting practices.
- Missing or incomplete geographic information.
- Changes in crime patterns over time.
- Bias in recorded crime data.
- Increasing uncertainty in recursive multi-step forecasts.

The forecasts represent aggregate recorded crime counts, not individual risk or neighbourhood safety scores.

Predictions should not be used to label individuals or communities, justify discriminatory policing, or make decisions about individuals.

## Future Improvements

- Update the dataset and generate forecasts using the latest available observations.
- Develop neighbourhood and crime-category-specific forecasting models.
- Incorporate relevant demographic and socioeconomic indicators.
- Explore geospatial analysis.
- Improve forecast uncertainty estimation.
- Develop an interactive forecasting dashboard.

## Author

An independent machine learning and data science project by Ankit Sharma.