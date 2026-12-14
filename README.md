# Bike-Sharing Demand Prediction with Random Forest

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline%20%7C%20GridSearchCV-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data%20analysis-150458?logo=pandas&logoColor=white)

A regression project that predicts **how many bikes are rented each hour** from weather and calendar information. The model is a **Random Forest** inside a single scikit-learn `Pipeline` (preprocessing + model), tuned with `GridSearchCV` and time-series cross-validation, and tested on the last five months of data it has never seen.

**Key findings**

- The final Random Forest predicts hourly rentals on the test period (Aug - Dec 2012) with **R² = 0.87 and MAE = 53 rentals per hour**, against R² = 0.57 for a simple "average for this hour" baseline.
- The biggest gain came from **one feature, not from tuning**. Demand grew by about 64% from 2011 to 2012, and the first version of the model had no way to know the year. Adding `year` cut the error by about 40% (MAE 88 → 53, R² 0.68 → 0.87).
- **Hour of day drives everything**: working days have sharp peaks at 8 am and 5-6 pm (commuters), weekends have one wide afternoon peak. Temperature, humidity and rain matter much less.
- A gradient boosting model on the same features does a little better still (R² = 0.90, MAE = 47).

![Predictions on the test period](images/test_predictions_daily.png)

---

## Table of Contents

- [Dataset](#dataset)
- [Exploratory Analysis](#exploratory-analysis)
- [Methodology](#methodology)
- [Results](#results)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Limitations and Next Steps](#limitations-and-next-steps)
- [Author](#author)

---

## Dataset

`data/bike-sharing.csv` has **17,544 hourly records**, one for every hour from 1 Jan 2011 to 31 Dec 2012.

| Column | Description |
|---|---|
| `date_time` | Date and hour (day-first format, e.g. `13/1/2011 0:00`) |
| `users` | **Target** - number of bike rentals in the hour (mean 188, max 977) |
| `temp`, `atemp` | Air temperature and "feels like" temperature (°C) |
| `hum`, `windspeed` | Humidity (%) and wind speed |
| `weather` | `clear`, `mist` or `rain` (2 missing values) |
| `holiday`, `workingday` | 0/1 flags |
| `month`, `hour`, `weekday` | Calendar fields (`weekday`: 0 = Monday) |

There are no duplicates. An automated EDA report made with ydata-profiling is in [`reports/bike_sharing_eda_report.html`](reports/bike_sharing_eda_report.html) (download it and open it in a browser).

## Exploratory Analysis

Demand follows the seasons (high in summer, low in winter) and is **much higher in 2012 than in 2011** (233 vs 142 rentals per hour on average). The dashed line marks the start of the test period.

![Daily rentals](images/daily_demand.png)

The daily cycle is very different on working days and weekends:

![Rentals by hour](images/hourly_pattern.png)

Warm, dry hours bring more riders. Rain halves demand compared with clear weather.

![Weather effect](images/weather_effect.png)

## Methodology

1. **Time-ordered split.** The first 80% of the timeline (1 Jan 2011 - 7 Aug 2012, 14,035 hours) is used for training and the last 20% (7 Aug - 31 Dec 2012, 3,509 hours) for testing. Nothing is shuffled, so the model never sees the future.
2. **Features.** All weather and calendar columns, plus `year` taken from the timestamp (always known in advance).
3. **Preprocessing in a `ColumnTransformer`**, fitted on training data only:
   - `weather`: most-frequent imputation, then one-hot encoding;
   - `month`, `hour`, `weekday`: sine and cosine encoding (`feature_engine.CyclicalFeatures`), so that hour 23 is close to hour 0 and December is close to January;
   - numeric columns are passed through unchanged, because tree models do not need scaling.
4. **Model.** `RandomForestRegressor` in one `Pipeline` with the preprocessing.
5. **Tuning.** `GridSearchCV` over `max_depth`, `min_samples_leaf` and `max_features`, with 4-fold **`TimeSeriesSplit`** (each validation fold comes after its training data) and MAE as the score. Best setting: 300 trees, no depth limit, `min_samples_leaf = 1`, `max_features = 0.5`.
6. **Comparison.** Two baselines, the first version of this project (original preprocessing, no `year`), the same Random Forest without `year`, and a `HistGradientBoostingRegressor` on the same features.

Metrics: MAE, RMSE, R², and MAE as a percentage of the mean test value (245.7 rentals per hour).

## Results

### Test period (7 Aug - 31 Dec 2012, 3,509 hours)

| Model | MAE | RMSE | R² | MAE % of mean |
|---|---|---|---|---|
| **Random Forest + year (final)** | **53.4** | **79.9** | **0.868** | **21.7** |
| Gradient boosting + year (comparison) | 46.7 | 70.7 | 0.897 | 19.0 |
| Random Forest, same settings without year | 88.0 | 125.1 | 0.678 | 35.8 |
| Random Forest, first version of this project | 89.6 | 127.5 | 0.665 | 36.4 |
| Baseline: average by hour and working day | 101.9 | 145.4 | 0.565 | 41.4 |
| Baseline: training mean | 174.6 | 231.9 | -0.108 | 71.1 |

The model without `year` learns the 2011 level for most of its training data and **under-predicts the test period by 80 rentals per hour on average**. With `year` the gap shrinks to 30. The remaining gap comes from growth inside 2012 that the model still cannot see.

The two sharp drops in the chart above are **Hurricane Sandy (29-30 Oct 2012)** and **Christmas**. Neither can be predicted from hourly weather and calendar flags.

Hour by hour, the model follows the commuter peaks closely. Its largest misses are the very top of the peaks and weekend afternoons:

![One test week](images/test_week_hourly.png)

![Errors by hour](images/error_by_hour.png)

### What the model relies on

Permutation importance on the test period: how much the MAE grows when one column is shuffled. `year` is not shown because it is constant in the test period; its effect is measured by the "without year" model above.

![Feature importance](images/feature_importance.png)

## Project Structure

```
Project-bike-sharing/
├── data/
│   └── bike-sharing.csv                # 17,544 hourly records, 2011-2012
├── src/
│   └── train_model.py                  # EDA charts, baselines, tuning, evaluation, charts
├── results/
│   ├── test_metrics.csv                # table above
│   ├── cv_results.csv                  # every grid-search combination
│   ├── test_predictions.csv            # hourly predictions for the test period
│   ├── feature_importance.csv
│   └── error_by_hour.csv
├── images/                             # charts used in this README
├── reports/
│   └── bike_sharing_eda_report.html    # ydata-profiling EDA report
├── requirements.txt
└── README.md
```

## How to Run

```bash
git clone https://github.com/trieusonovich/Project-bike-sharing.git
cd Project-bike-sharing
pip install -r requirements.txt
python src/train_model.py
```

The script uses paths relative to the repository, rebuilds every chart and CSV file, and takes about 3 minutes on a 4-core laptop.

## Limitations and Next Steps

- **Trend.** `year` works inside 2011-2012, but a tree model cannot extrapolate to a new year. In production the model should be retrained regularly, or the trend handled separately (for example by predicting demand relative to a recent moving average).
- **Lag features.** Adding the number of rentals in the previous hours or the same hour last week would likely help a lot, if real-time data is available when the forecast is made.
- **Special events.** Storms, holidays between Christmas and New Year, and other events need their own flags.
- **Target transform.** Hourly counts are skewed; training on `log(1 + users)` is worth testing.
- **Model choice.** Gradient boosting already beats the Random Forest here; LightGBM or XGBoost with tuning are the natural next step.

## Tech Stack

Python, pandas, NumPy, scikit-learn, feature-engine, Matplotlib, ydata-profiling

## Author

**Nguyen Dinh Trieu** - [trieu31072004@gmail.com](mailto:trieu31072004@gmail.com)
