"""Forecast the rooms two hotels will have in use on each of the next 30 nights."""

import itertools
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from joblib import Parallel, delayed
from prophet import Prophet
from statsmodels.stats.outliers_influence import variance_inflation_factor

from make_data import DAYS, START, make_data

HERE = Path(__file__).parent
HORIZON = 30
NIGHTS = pd.date_range(START, periods=DAYS, name="ds")
TUNE = pd.date_range(START + pd.Timedelta(days=365), periods=4, freq="90D")  # settings are chosen on year two
TEST = pd.date_range(START + pd.Timedelta(days=730), periods=12, freq="30D")  # and tested on year three
DETAILS = ["lead_time", "nights", "adults", "children", "babies", "price", "changes", "requests", "parking", "returning"]
GRID = [
    dict(zip(("changepoint_prior_scale", "seasonality_prior_scale", "seasonality_mode"), values))
    for values in itertools.product([0.05, 0.1, 0.5, 1, 5, 10], [0.05, 0.1, 1, 10], ["additive", "multiplicative"])
]


# ---------- from bookings to nights ----------


def clean(bookings: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that cannot be real: no guests, nine babies, or more cars than adults."""
    guests = (bookings["adults"] > 0) | (bookings["children"] > 0)
    parking = bookings["parking"] <= bookings["adults"].clip(lower=1)
    return bookings[guests & parking & (bookings["babies"] < 8)]


def one_row_per_night(bookings: pd.DataFrame) -> pd.DataFrame:
    """A three-night booking uses a room on all three nights, not only on the day of arrival."""
    stays = bookings.loc[bookings.index.repeat(bookings["nights"])]
    night = stays["arrival"] + pd.to_timedelta(stays.groupby(level=0).cumcount(), unit="D")
    lead_time = (stays["arrival"] - stays["booked"]).dt.days
    return stays.assign(ds=night, lead_time=lead_time, returning=stays["returning"].astype(int)).reset_index(drop=True)


def daily_table(bookings: pd.DataFrame) -> pd.DataFrame:
    """Rooms used each night, and what was already known about that night 30 days before."""
    stays = one_row_per_night(bookings)
    known_on = stays["ds"] - pd.Timedelta(days=HORIZON)
    early = stays[(stays["booked"] <= known_on) & ~(stays["cancelled_on"] <= known_on)]
    table = pd.DataFrame(
        {
            "y": stays[stays["status"] == "Checked out"].groupby("ds").size(),
            "all_bookings": stays.groupby("ds").size(),
            "already_booked": early.groupby("ds").size(),
        }
    ).join(early.groupby("ds")[DETAILS].mean())
    table["cancelled_share"] = 1 - table["y"] / table["all_bookings"]
    return table.reindex(NIGHTS).reset_index()


def drop_overlapping(table: pd.DataFrame, columns: list[str], limit: float = 10) -> list[str]:
    """Remove inputs that the others already explain, one at a time (variance inflation factor)."""
    columns = list(columns)
    while len(columns) > 1:
        x = table[columns].assign(constant=1.0).to_numpy()
        factors = [variance_inflation_factor(x, i) for i in range(len(columns))]
        if max(factors) <= limit:
            break
        columns.pop(int(np.argmax(factors)))
    return columns


# ---------- models ----------


def prophet_forecast(table: pd.DataFrame, origin: pd.Timestamp, settings: dict, target: str = "y", extra: tuple = ()) -> np.ndarray:
    logging.getLogger("cmdstanpy").disabled = True
    model = Prophet(**settings, daily_seasonality=False, uncertainty_samples=0)
    for column in extra:
        model.add_regressor(column)
    data = table[["ds", target, *extra]].rename(columns={target: "y"})
    model.fit(data[data["ds"] < origin])
    return model.predict(next_nights(data, origin).drop(columns="y"))["yhat"].to_numpy()


def catboost_forecast(table: pd.DataFrame, origin: pd.Timestamp, extra: tuple) -> np.ndarray:
    """Past values are taken at least 30 nights back, so nothing from the forecast period leaks in."""
    x = table[list(extra)].assign(weekday=table["ds"].dt.day_of_week, month=table["ds"].dt.month, week=table["ds"].dt.day_of_year // 7)
    for lag in (35, 91, 364):
        x[f"lag_{lag}"] = table["y"].shift(lag)
    for window in (7, 30, 90):
        x[f"mean_{window}"] = table["y"].shift(HORIZON).rolling(window).mean()
    train = (table["ds"] < origin) & x["mean_90"].notna()
    model = CatBoostRegressor(depth=3, iterations=200, learning_rate=0.1, verbose=0, thread_count=1, random_seed=0, allow_writing_files=False)
    model.fit(x[train], table.loc[train, "y"])
    return model.predict(next_nights(x.assign(ds=table["ds"]), origin).drop(columns="ds"))


def next_nights(table: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    return table[(table["ds"] >= origin) & (table["ds"] < origin + pd.Timedelta(days=HORIZON))]


def average_miss(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Mean absolute percentage error (MAPE)."""
    return float(np.mean(np.abs(forecast - actual) / actual))


def tune(table: pd.DataFrame, target: str = "y", extra: tuple = ()) -> dict:
    def trial(settings: dict, origin: pd.Timestamp) -> float:
        return average_miss(next_nights(table, origin)[target].to_numpy(), prophet_forecast(table, origin, settings, target, extra))

    jobs = [(settings, origin) for settings in GRID for origin in TUNE]
    misses = Parallel(n_jobs=-1)(delayed(trial)(*job) for job in jobs)
    return GRID[int(np.reshape(misses, (len(GRID), len(TUNE))).mean(axis=1).argmin())]


# ---------- the comparison ----------


def backtest(hotel: str, table: pd.DataFrame) -> pd.DataFrame:
    known = tuple(drop_overlapping(table[table["ds"] < TEST[0]].dropna(), ["already_booked", *DETAILS]))
    table[list(known)] = table[list(known)].ffill().bfill()
    best = {"stays": tune(table), "all": tune(table, "all_bookings"), "cancelled": tune(table, "cancelled_share"), "known": tune(table, extra=known)}
    print(f"{hotel}: extra inputs {known}\n  settings {best}")

    def one_origin(origin: pd.Timestamp) -> pd.DataFrame:
        test = next_nights(table, origin)
        rooms = prophet_forecast(table, origin, best["all"], "all_bookings")
        cancelled = prophet_forecast(table, origin, best["cancelled"], "cancelled_share")
        forecasts = {
            "Same weekday five weeks ago": table["y"].shift(35)[test.index].to_numpy(),
            "Prophet on completed stays": prophet_forecast(table, origin, best["stays"]),
            "Prophet on all bookings, less cancellations": rooms * (1 - cancelled),
            "CatBoost with early bookings": catboost_forecast(table, origin, known),
            "Prophet with early bookings": prophet_forecast(table, origin, best["known"], extra=known),
        }
        return pd.DataFrame({"hotel": hotel, "origin": origin, "ds": test["ds"], "actual": test["y"], **forecasts})

    return pd.concat(Parallel(n_jobs=-1)(delayed(one_origin)(origin) for origin in TEST))


def chart(results: pd.DataFrame) -> None:
    lines = {"actual": ("#191919", 1.3, "Actual"), "Prophet on completed stays": ("#9a9a9a", 1.8, "Prophet"), "Prophet with early bookings": ("#257de0", 2, "Prophet with early bookings")}
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True)
    for ax, (hotel, data) in zip(axes, results.groupby("hotel", sort=False)):
        for column, (colour, width, label) in lines.items():
            ax.plot(data["ds"], data[column], color=colour, lw=width, label=label, zorder=3 if column == "actual" else 2)
        ax.set_title(f"{hotel}: rooms in use", loc="left", fontsize=11, color="#191919")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors="#666666")
        ax.set_ylim(0)
    axes[1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
    fig.tight_layout()
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(0.03, 1.0), labelcolor="#191919")
    fig.savefig(HERE / "forecasts.png", dpi=160, bbox_inches="tight")


def main() -> None:
    bookings = clean(make_data())
    results = pd.concat(backtest(hotel, daily_table(data)) for hotel, data in bookings.groupby("hotel", sort=False))
    models = results.columns.drop(["hotel", "origin", "ds", "actual"])
    table = pd.DataFrame({hotel: {m: average_miss(d["actual"], d[m]) for m in models} for hotel, d in results.groupby("hotel", sort=False)})
    print(table.round(3).to_string())
    table.rename_axis("model").to_csv(HERE / "results.csv", float_format="%.4f")
    chart(results)


if __name__ == "__main__":
    main()
