"""Forecast how many rooms each hotel will have occupied, up to four weeks ahead."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = Path(__file__).parent
HORIZON = 28
BLUE, GRAY = "#257de0", "#666666"


def load() -> pd.DataFrame:
    """One row per booking, with its dates and the day it was cancelled, if it was."""
    data = pd.read_csv(HERE.parent / "data/hotels.csv", parse_dates=["reservation_status_date"])
    arrival = pd.to_datetime(
        data["arrival_date_year"].astype(str) + "-" + data["arrival_date_month"] + "-" + data["arrival_date_day_of_month"].astype(str),
        format="%Y-%B-%d",
    )
    nights = data["stays_in_weekend_nights"] + data["stays_in_week_nights"]
    bookings = pd.DataFrame(
        {
            "hotel": data["hotel"],
            "arrival": arrival,
            "departure": arrival + pd.to_timedelta(nights, unit="D"),
            "booked": arrival - pd.to_timedelta(data["lead_time"], unit="D"),
            "cancelled": data["reservation_status_date"].where(data["is_canceled"] == 1),
        }
    )
    return bookings[nights > 0]


def rooms_occupied(bookings: pd.DataFrame, days: pd.DatetimeIndex) -> pd.Series:
    """Rooms in use each night: everyone who has arrived minus everyone who has left."""
    arrived = np.searchsorted(np.sort(bookings["arrival"]), days, side="right")
    left = np.searchsorted(np.sort(bookings["departure"]), days, side="right")
    return pd.Series(arrived - left, index=days, dtype=float)


def features(origin: pd.Timestamp, bookings: pd.DataFrame, actual: pd.Series, on_books: bool) -> pd.DataFrame:
    """What is known on the morning of `origin` about each of the next 28 nights."""
    days = pd.date_range(origin, periods=HORIZON)
    history = actual[: origin - pd.Timedelta(days=1)]
    ahead = np.arange(HORIZON)
    week_ago = days - pd.to_timedelta(7 * (ahead // 7 + 1), unit="D")
    table = pd.DataFrame(
        {
            "days_ahead": ahead,
            "weekday": days.dayofweek,
            "season_sin": np.sin(2 * np.pi * days.dayofyear / 365.25),
            "season_cos": np.cos(2 * np.pi * days.dayofyear / 365.25),
            "same_weekday": history.reindex(week_ago).to_numpy(),
            "last_7_days": history.iloc[-7:].mean(),
            "last_28_days": history.iloc[-28:].mean(),
        },
        index=days,
    )
    if on_books:
        # Bookings that will be cancelled later are still on the books today.
        known = bookings[(bookings["booked"] < origin) & ~(bookings["cancelled"] < origin)]
        table["already_booked"] = rooms_occupied(known, days)
    return table


def backtest(bookings: pd.DataFrame, origins: pd.DatetimeIndex, first_test: pd.Timestamp) -> pd.DataFrame:
    """At each origin, train only on nights that had already happened, then forecast 28 more."""
    days = pd.date_range(bookings["arrival"].min(), bookings["arrival"].max())
    actual = rooms_occupied(bookings[bookings["cancelled"].isna()], days)
    rows = []
    for on_books in (False, True):
        tables = {o: features(o, bookings, actual, on_books) for o in origins}
        for origin in origins[origins >= first_test]:
            train = pd.concat([t[t.index < origin] for o, t in tables.items() if o < origin])
            model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=120, learning_rate=0.08, min_samples_leaf=30, random_state=0)
            model.fit(train, actual[train.index])
            test = tables[origin]
            name = "Boosted trees + bookings so far" if on_books else "Boosted trees"
            forecasts = {name: model.predict(test)}
            if not on_books:
                forecasts["Same weekday last week"] = test["same_weekday"].to_numpy()
            for label, values in forecasts.items():
                rows.append(pd.DataFrame({"model": label, "origin": origin, "day": test.index, "days_ahead": test["days_ahead"].to_numpy(), "actual": actual[test.index].to_numpy(), "forecast": values}))
    return pd.concat(rows, ignore_index=True)


def weighted_error(group: pd.DataFrame) -> float:
    """Total miss as a share of total rooms (WAPE)."""
    return (group["forecast"] - group["actual"]).abs().sum() / group["actual"].sum()


def chart(results: pd.DataFrame) -> None:
    order = ["Same weekday last week", "Boosted trees", "Boosted trees + bookings so far"]
    styles = {order[0]: ("#c4c4c4", 2), order[1]: ("#84b9f3", 2), order[2]: (BLUE, 2.5)}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (hotel, data) in zip(axes, results.groupby("hotel")):
        week = data["days_ahead"] // 7 + 1
        error = data.groupby(["model", week]).apply(weighted_error, include_groups=False).unstack("model")[order]
        for name in order:
            colour, width = styles[name]
            ax.plot(error.index, error[name] * 100, color=colour, lw=width, marker="o", ms=6, label=name)
        ax.set_title(hotel, loc="left", fontsize=11, color="#191919")
        ax.set_xticks(range(1, 5), [f"Week {w}" for w in range(1, 5)])
        ax.yaxis.set_major_formatter("{x:.0f}%")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=GRAY)
        ax.set_ylim(0)
    axes[0].set_ylabel("Average miss", color=GRAY)
    fig.tight_layout(w_pad=2)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9.5, ncols=3, loc="lower left", bbox_to_anchor=(0.03, 1.0), labelcolor="#191919")
    fig.savefig(HERE / "forecast_error.png", dpi=160, bbox_inches="tight")


def main() -> None:
    bookings = load()
    results = []
    for hotel, data in bookings.groupby("hotel"):
        start = data["arrival"].min() + pd.Timedelta(days=35)
        last = data["arrival"].max() - pd.Timedelta(days=HORIZON)
        # The first month is dropped: guests who arrived before the data starts are missing.
        origins = pd.date_range(start, last, freq="7D")
        results.append(backtest(data, origins, pd.Timestamp("2016-09-01")).assign(hotel=hotel))
    results = pd.concat(results, ignore_index=True)
    results.to_csv(HERE / "forecasts.csv", index=False, float_format="%.1f")
    print("forecast dates per hotel:", results.groupby("hotel")["origin"].nunique().to_dict())
    table = results.groupby(["hotel", "model"]).apply(weighted_error, include_groups=False).unstack("hotel")
    print(table.round(3).to_string())
    table.to_csv(HERE / "results.csv", float_format="%.4f")
    chart(results)


if __name__ == "__main__":
    main()
