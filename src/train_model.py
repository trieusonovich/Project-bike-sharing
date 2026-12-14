"""Bike-sharing demand: predict hourly rentals from weather and calendar data.

Steps
1. Load the data and draw the EDA charts.
2. Split the timeline: first 80% for training, last 20% for testing (no shuffling).
3. Baselines: training mean and the average for each hour on working / non-working days.
4. First version of the project: original preprocessing, no `year` feature.
5. Improved model: simpler pipeline + `year`, tuned with TimeSeriesSplit.
6. Gradient boosting for comparison.
7. Feature importance, errors by hour, charts and CSV results.

Run from any folder:  python src/train_model.py
"""
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from feature_engine.creation import CyclicalFeatures
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (KBinsDiscretizer, MinMaxScaler, OneHotEncoder,
                                   QuantileTransformer, StandardScaler)

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bike-sharing.csv"
IMG = ROOT / "images"
RES = ROOT / "results"
IMG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

SEED = 42
N_JOBS = -1
TEST_SHARE = 0.2
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})
C_TRAIN, C_TEST, C_PRED, C_OLD = "#4C72B0", "#55A868", "#DD8452", "#8C8C8C"


# ---------------------------------------------------------------- data
def load_data(path=DATA):
    df = pd.read_csv(path)
    # dates are written day-first, e.g. "13/1/2011 0:00"
    df["date_time"] = pd.to_datetime(df["date_time"], dayfirst=True, format="mixed")
    df = df.sort_values("date_time").reset_index(drop=True)
    df["year"] = df["date_time"].dt.year
    return df


def metrics(y_true, y_pred):
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
            "R2": r2_score(y_true, y_pred)}


# ---------------------------------------------------------------- pipelines
ORIGINAL_FEATURES = ["holiday", "workingday", "weather", "temp", "atemp", "hum",
                     "windspeed", "month", "hour", "weekday"]
FEATURES = ORIGINAL_FEATURES + ["year"]


def cyclical():
    return CyclicalFeatures(variables=["month", "hour", "weekday"], drop_original=True,
                            max_values={"month": 12, "hour": 24, "weekday": 7})


def original_pipeline(**rf_params):
    """Preprocessing exactly as in the first version of the project (no `year`)."""
    pre = ColumnTransformer([
        ("atemp", Pipeline([("quantile", QuantileTransformer(n_quantiles=1700, output_distribution="normal")),
                            ("scaler", StandardScaler())]), ["atemp"]),
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", MinMaxScaler())]), ["temp", "hum"]),
        ("wind", KBinsDiscretizer(n_bins=3, encode="ordinal", strategy="quantile"), ["windspeed"]),
        ("weather", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                              ("onehot", OneHotEncoder(handle_unknown="ignore"))]), ["weather"]),
        ("time", cyclical(), ["month", "hour", "weekday"]),
    ], remainder="passthrough")
    return Pipeline([("preprocessor", pre),
                     ("regressor", RandomForestRegressor(random_state=SEED, n_jobs=N_JOBS, **rf_params))])


def preprocessor():
    """Trees do not need scaling or binning: keep raw numbers, impute + one-hot the
    weather label, and add sin/cos versions of the cyclical calendar columns."""
    return ColumnTransformer([
        ("weather", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                              ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         ["weather"]),
        ("cyc", cyclical(), ["month", "hour", "weekday"]),
        ("raw", "passthrough", ["holiday", "workingday", "temp", "atemp", "hum", "windspeed",
                                "year", "month", "hour", "weekday"]),
    ], verbose_feature_names_out=False)


def rf_pipeline():
    return Pipeline([("preprocessor", preprocessor()),
                     ("regressor", RandomForestRegressor(random_state=SEED, n_jobs=N_JOBS))])


def hgb_pipeline():
    return Pipeline([("preprocessor", preprocessor()),
                     ("regressor", HistGradientBoostingRegressor(random_state=SEED))])


# ---------------------------------------------------------------- charts
def eda_charts(df, split_time):
    daily = df.set_index("date_time")["users"].resample("D").sum()
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(daily.index, daily, color=C_TRAIN, lw=0.6, alpha=0.5, label="Daily rentals")
    ax.plot(daily.index, daily.rolling(30, center=True).mean(), color=C_TRAIN, lw=2,
            label="30-day moving average")
    ax.axvline(split_time, color="black", ls="--", lw=1)
    ax.text(split_time, ax.get_ylim()[1] * 0.95, "  test period", va="top")
    ax.set(title="Daily bike rentals, 2011-2012", ylabel="Rentals per day")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(IMG / "daily_demand.png")
    plt.close(fig)

    prof = df.groupby(["workingday", "hour"])["users"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(prof.index, prof[1], marker="o", ms=3, color=C_TRAIN, label="Working day")
    ax.plot(prof.index, prof[0], marker="o", ms=3, color=C_PRED, label="Weekend / holiday")
    ax.set(title="Average rentals by hour of day", xlabel="Hour", ylabel="Rentals per hour",
           xticks=range(0, 24, 2))
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMG / "hourly_pattern.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    order = ["clear", "mist", "rain"]
    w = df.groupby("weather")["users"].mean().reindex(order)
    axes[0].bar(w.index, w.values, color=[C_TRAIN, C_OLD, C_PRED])
    axes[0].set(title="Average rentals by weather", ylabel="Rentals per hour")
    bins = (df["temp"] // 2) * 2 + 1  # 2 °C bins, plotted at their centre
    t = df.groupby(bins)["users"].agg(["mean", "size"])
    t = t.loc[t["size"] >= 50, "mean"]  # skip bins with too few hours
    axes[1].plot(t.index, t.values, color=C_TRAIN)
    axes[1].set(title="Average rentals by temperature", xlabel="Temperature (°C)",
                ylabel="Rentals per hour")
    fig.tight_layout()
    fig.savefig(IMG / "weather_effect.png")
    plt.close(fig)


def prediction_charts(test, pred_old, pred_new):
    d = pd.DataFrame({"actual": test["users"].values, "old": pred_old, "new": pred_new},
                     index=test["date_time"])
    d = d[d.index >= d.index[0].normalize() + pd.Timedelta(days=1)].resample("D").sum()  # full days only
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(d.index, d["actual"], color="black", lw=1.4, label="Actual")
    ax.plot(d.index, d["new"], color=C_PRED, lw=1.4, label="Random Forest + year (final)")
    ax.plot(d.index, d["old"], color=C_OLD, lw=1.2, ls="--", label="First version (no year)")
    ax.set(title="Test period: daily totals of hourly predictions", ylabel="Rentals per day")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(IMG / "test_predictions_daily.png")
    plt.close(fig)

    h = pd.DataFrame({"actual": test["users"].values, "new": pred_new}, index=test["date_time"])
    week = h.loc["2012-09-10":"2012-09-16 23:00"]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(week.index, week["actual"], color="black", lw=1.4, label="Actual")
    ax.plot(week.index, week["new"], color=C_PRED, lw=1.4, label="Predicted")
    ax.set(title="One test week, hour by hour (10-16 Sep 2012)", ylabel="Rentals per hour")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(IMG / "test_week_hourly.png")
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    df = load_data()
    n_train = int(len(df) * (1 - TEST_SHARE))
    train, test = df.iloc[:n_train], df.iloc[n_train:]
    y_train, y_test = train["users"], test["users"]
    split_time = test["date_time"].iloc[0]
    print(f"Rows: {len(df)} | train {train['date_time'].min():%Y-%m-%d} - {train['date_time'].max():%Y-%m-%d %H:%M}"
          f" ({len(train)}) | test {split_time:%Y-%m-%d %H:%M} - {test['date_time'].max():%Y-%m-%d} ({len(test)})")
    print(f"Mean rentals/hour: train {y_train.mean():.1f}, test {y_test.mean():.1f}; "
          f"by year {df.groupby('year')['users'].mean().round(1).to_dict()}")
    eda_charts(df, split_time)

    rows = []

    def add(name, pred):
        rows.append({"model": name, **metrics(y_test, pred)})
        print(f"{name:55s} MAE {rows[-1]['MAE']:7.1f}  RMSE {rows[-1]['RMSE']:7.1f}  R2 {rows[-1]['R2']:.3f}")

    # baselines
    add("Baseline: training mean", np.full(len(test), y_train.mean()))
    prof = train.groupby(["workingday", "hour"])["users"].mean()
    add("Baseline: mean by hour x working day",
        prof.reindex(pd.MultiIndex.from_frame(test[["workingday", "hour"]])).values)

    cv = TimeSeriesSplit(n_splits=4)

    # first version: same preprocessing and features as the original script,
    # tuned on a reduced version of its grid (the original 288-combination grid with
    # criterion="absolute_error" takes many hours and never beat squared_error here)
    old_grid = {"regressor__n_estimators": [300],
                "regressor__max_depth": [None, 30],
                "regressor__min_samples_split": [10, 30],
                "regressor__min_samples_leaf": [20, 40],
                "regressor__max_features": ["sqrt", None]}
    gs_old = GridSearchCV(original_pipeline(), old_grid, scoring="neg_mean_absolute_error", cv=cv, n_jobs=1)
    gs_old.fit(train[ORIGINAL_FEATURES], y_train)
    pred_old = gs_old.predict(test[ORIGINAL_FEATURES])
    print("First version best params:", gs_old.best_params_)
    add("Random Forest, first version (no year)", pred_old)

    # improved Random Forest
    rf_grid = {"regressor__n_estimators": [300],
               "regressor__max_depth": [None, 20],
               "regressor__min_samples_leaf": [1, 5, 20],
               "regressor__max_features": [0.5, 1.0]}
    gs_rf = GridSearchCV(rf_pipeline(), rf_grid, scoring="neg_mean_absolute_error", cv=cv, n_jobs=1)
    gs_rf.fit(train[FEATURES], y_train)
    pred_rf = gs_rf.predict(test[FEATURES])
    print("Random Forest best params:", gs_rf.best_params_)
    add("Random Forest + year (tuned, TimeSeriesSplit)", pred_rf)

    # same model without year, to isolate the effect of the feature
    rf_noyear = rf_pipeline().set_params(**gs_rf.best_params_)
    rf_noyear.named_steps["preprocessor"].transformers[2] = (
        "raw", "passthrough", ["holiday", "workingday", "temp", "atemp", "hum", "windspeed",
                               "month", "hour", "weekday"])
    rf_noyear.fit(train[ORIGINAL_FEATURES], y_train)
    add("Random Forest, same settings without year", rf_noyear.predict(test[ORIGINAL_FEATURES]))

    # gradient boosting for comparison
    hgb_grid = {"regressor__learning_rate": [0.05, 0.1],
                "regressor__max_iter": [300, 600],
                "regressor__max_leaf_nodes": [31, 63],
                "regressor__min_samples_leaf": [20]}
    gs_hgb = GridSearchCV(hgb_pipeline(), hgb_grid, scoring="neg_mean_absolute_error", cv=cv, n_jobs=1)
    gs_hgb.fit(train[FEATURES], y_train)
    pred_hgb = gs_hgb.predict(test[FEATURES])
    print("Gradient boosting best params:", gs_hgb.best_params_)
    add("Gradient boosting + year (HistGradientBoosting)", pred_hgb)

    res = pd.DataFrame(rows)
    res["MAE_pct_of_mean"] = 100 * res["MAE"] / y_test.mean()
    res.round(3).to_csv(RES / "test_metrics.csv", index=False)

    cv_tab = pd.concat([
        pd.DataFrame(g.cv_results_).assign(model=name)
        for name, g in [("rf_first_version", gs_old), ("rf_year", gs_rf), ("hgb_year", gs_hgb)]])
    keep = ["model", "params", "mean_test_score", "std_test_score", "rank_test_score"]
    cv_tab = cv_tab[keep].rename(columns={"mean_test_score": "mean_cv_neg_MAE"})
    cv_tab.sort_values(["model", "rank_test_score"]).to_csv(RES / "cv_results.csv", index=False)

    # feature importance on the test period (permutation, raw input columns).
    # `year` is constant in the test period, so shuffling it changes nothing; its effect
    # is measured above by refitting without it.
    cols = ORIGINAL_FEATURES
    pi = permutation_importance(gs_rf.best_estimator_, test[FEATURES], y_test, n_repeats=5,
                                random_state=SEED, scoring="neg_mean_absolute_error", n_jobs=1)
    imp = pd.Series(pi.importances_mean, index=FEATURES)[cols].sort_values()
    imp.rename("MAE_increase").to_csv(RES / "feature_importance.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(imp.index, imp.values, color=C_TRAIN)
    ax.set(title="Permutation importance (test period)",
           xlabel="Increase in MAE when the column is shuffled (rentals/hour)")
    fig.tight_layout()
    fig.savefig(IMG / "feature_importance.png")
    plt.close(fig)

    # errors by hour
    err = pd.DataFrame({"hour": test["hour"], "workingday": test["workingday"],
                        "abs_err": np.abs(y_test - pred_rf), "users": y_test})
    by_hour = err.groupby("hour")[["abs_err", "users"]].mean()
    by_hour.round(2).to_csv(RES / "error_by_hour.csv")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(by_hour.index, by_hour["abs_err"], color=C_PRED, label="Mean absolute error")
    ax.plot(by_hour.index, by_hour["users"], color="black", marker="o", ms=3, label="Mean actual rentals")
    ax.set(title="Test errors by hour of day (Random Forest + year)", xlabel="Hour",
           ylabel="Rentals per hour", xticks=range(0, 24, 2))
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMG / "error_by_hour.png")
    plt.close(fig)

    pd.DataFrame({"date_time": test["date_time"], "actual": y_test.values,
                  "pred_first_version": pred_old.round(1), "pred_rf_year": pred_rf.round(1),
                  "pred_hgb_year": pred_hgb.round(1)}).to_csv(RES / "test_predictions.csv", index=False)
    prediction_charts(test, pred_old, pred_rf)
    bias = (pred_rf - y_test.values).mean()
    print(f"Mean error on test (pred - actual), RF + year: {bias:.1f}; first version: {(pred_old - y_test.values).mean():.1f}")
    print(f"Done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
