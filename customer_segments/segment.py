"""Grade the readers of a story app by what they read and what they pay."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from make_data import make_data

HERE = Path(__file__).parent
CUTOFF = pd.Timestamp("2024-10-07")  # grade on nine months, check on the last three
GRADES = ["Loyal", "Nearly loyal", "At risk", "Gone"]


def points(values: pd.Series, reverse: bool = False) -> pd.Series:
    """1 to 4 points by quartile. Ties are split by order, so each score has a quarter of readers."""
    return pd.qcut(values.rank(method="first", ascending=not reverse), 4, labels=[1, 2, 3, 4]).astype(int)


def score(rows: pd.DataFrame, frequency: tuple, amount: tuple) -> pd.DataFrame:
    """Recency, frequency and amount, each worth 1 to 4 points, added up."""
    table = rows.groupby("reader").agg(last=("week", "max"), frequency=frequency, amount=amount)
    table["days_since"] = (CUTOFF - table.pop("last")).dt.days
    table["score"] = points(table["days_since"], reverse=True) + points(table["frequency"]) + points(table["amount"])
    return table


def grade(reading: pd.DataFrame, payments: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Grade = engagement x payment. Only paying readers are clustered."""
    # A day spent on both comics and novels appears under each, so take the
    # largest number of days in the week and add up the episodes.
    weekly = reading.groupby(["reader", "week"], as_index=False).agg(episodes=("episodes", "sum"), days=("days", "max"))
    weekly = weekly[weekly["reader"].isin(payments["reader"])]
    engagement = score(weekly, ("days", "sum"), ("episodes", "sum"))
    payment = score(payments, ("week", "nunique"), ("paid", "sum"))
    readers = engagement.add_suffix("_reading").join(payment.add_suffix("_paying"))

    pair = readers[["score_reading", "score_paying"]]
    elbow = pd.Series({k: KMeans(k, n_init=10, random_state=0).fit(pair).inertia_ for k in range(1, 11)})
    clusters = pd.Series(KMeans(4, n_init=10, random_state=0).fit_predict(pair), index=pair.index)
    order = pair.sum(axis=1).groupby(clusters).mean().sort_values(ascending=False).index
    readers["grade"] = clusters.map(dict(zip(order, GRADES)))
    return readers, elbow


def what_happened_next(readers: pd.DataFrame, reading: pd.DataFrame, payments: pd.DataFrame) -> pd.DataFrame:
    """The last three months, which the grades have not seen."""
    later = payments.groupby("reader")["paid"].sum().reindex(readers.index).fillna(0)
    readers = readers.assign(read_again=readers.index.isin(reading["reader"]), paid_again=later > 0, later_paid=later)
    result = readers.groupby("grade").agg(
        readers=("grade", "size"),
        reading_score=("score_reading", "mean"),
        paying_score=("score_paying", "mean"),
        read_again=("read_again", "mean"),
        paid_again=("paid_again", "mean"),
        later_paid=("later_paid", "sum"),
    )
    result["share_of_later_payments"] = result.pop("later_paid") / payments["paid"].sum()
    return result.loc[GRADES]


def chart(readers: pd.DataFrame, result: pd.DataFrame) -> None:
    colours = dict(zip(GRADES, ["#0f4f9e", "#257de0", "#84b9f3", "#c4c4c4"]))
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), width_ratios=(1.1, 1))
    counts = readers.groupby(["score_paying", "score_reading", "grade"]).size().rename("n").reset_index()
    for name, group in counts.groupby("grade"):
        left.scatter(group["score_paying"], group["score_reading"], s=group["n"] * 1.6, color=colours[name], edgecolor="white", lw=0.8)
    for name, spot in zip(GRADES, ((12, 8.2), (10.6, 6.2), (8.5, 4.2), (6.4, 3))):
        left.text(*spot, name, ha="center" if name == "Loyal" else "left", va="center", fontsize=9.5, color="#191919")
    left.set_xlabel("Paying score", color="#666666")
    left.set_ylabel("Reading score", color="#666666")
    left.set_title("Four grades from two scores", loc="left", fontsize=11, color="#191919")
    left.grid(color="#eeeeee", lw=0.8)
    left.set_axisbelow(True)
    bars = right.barh(GRADES, result["share_of_later_payments"] * 100, color=[colours[g] for g in GRADES], height=0.55)
    right.bar_label(bars, fmt="%.0f%%", padding=4, color="#191919", fontsize=10)
    right.set_title("Share of the next three months' payments", loc="left", fontsize=11, color="#191919")
    right.invert_yaxis()
    right.set_xticks([])
    right.set_xlim(0, 100)
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors="#666666")
    fig.tight_layout(w_pad=2.5)
    fig.savefig(HERE / "segments.png", dpi=160, bbox_inches="tight")


def main() -> None:
    reading, payments = make_data()
    past_reading, later_reading = (reading[mask] for mask in (reading["week"] < CUTOFF, reading["week"] >= CUTOFF))
    past_payments, later_payments = (payments[mask] for mask in (payments["week"] < CUTOFF, payments["week"] >= CUTOFF))
    readers, elbow = grade(past_reading, past_payments)
    result = what_happened_next(readers, later_reading, later_payments)
    free = reading["reader"].nunique() - payments["reader"].nunique()
    print(f"{len(readers)} paying readers graded, {free} never paid")
    print("error left by number of clusters:", (elbow / elbow[1]).round(2).to_dict())
    print(result.round(2).to_string())
    result.to_csv(HERE / "results.csv", float_format="%.3f")
    chart(readers, result)


if __name__ == "__main__":
    main()
