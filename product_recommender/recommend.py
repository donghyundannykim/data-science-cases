"""Recommend products to new users when all we know is their age range and gender."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import coo_array, csr_array
from scipy.sparse.linalg import svds

from make_data import DAYS, START, make_data

HERE = Path(__file__).parent
CUTOFF = START + pd.Timedelta(days=DAYS - 7)  # learn on four weeks, test on the last one
PURCHASE_WEIGHT = 5  # one purchase says as much as five clicks
TOP = 5


# ---------- 1. what clicks and purchases look like ----------


def click_table(log: pd.DataFrame) -> pd.DataFrame:
    """One row per user and product: clicks before and after the first purchase, and days until it."""
    keys = ["user", "product"]
    bought = log[log["event"] == "purchase"].groupby(keys)["time"].min().rename("bought")
    clicks = log[log["event"] == "click"].join(bought, on=keys)
    clicks["before"] = ~(clicks["time"] > clicks["bought"])  # everything counts as before when nothing was bought
    table = clicks.groupby(keys).agg(first_click=("time", "min"), clicks_before=("before", "sum"), clicks=("before", "size"))
    table = table.join(bought)
    table["clicks_after"] = table["clicks"] - table["clicks_before"]
    table["days_to_buy"] = (table["bought"] - table["first_click"]).dt.total_seconds() / 86_400
    return table.reset_index()


def describe(table: pd.DataFrame, people: pd.DataFrame, items: pd.DataFrame) -> None:
    sales = table[table["bought"].notna()]
    print(f"{len(table):,} user and product pairs, {len(sales) / len(table):.1%} ended in a purchase")
    print(f"clicks before buying {sales['clicks_before'].mean():.1f}, after {sales['clicks_after'].mean():.1f}, half buy within {sales['days_to_buy'].median():.1f} days")
    full = table.merge(items, on="product").merge(people, on="user")
    full["spent"] = full["price"].where(full["bought"].notna(), 0)
    for column in ("category", "gender"):
        by = full.groupby(column).agg(clicks=("clicks", "sum"), purchases=("bought", "count"), spent=("spent", "sum"), users=("user", "nunique"))
        by["purchases_per_100_clicks"] = 100 * by["purchases"] / by["clicks"]
        by["spent_per_user"] = by["spent"] / by["users"]
        print(by[["purchases_per_100_clicks", "spent_per_user"]].round(2).to_string())


# ---------- 2. recommend ----------


def scores(log: pd.DataFrame, users: int, products: int) -> csr_array:
    """Interest = clicks + 5 x purchases."""
    weight = np.where(log["event"] == "purchase", PURCHASE_WEIGHT, 1.0)
    return coo_array((weight, (log["user"], log["product"])), shape=(users, products)).tocsr()


def group_of(people: pd.DataFrame) -> pd.Series:
    return people["age"] + " " + people["gender"]


def by_group(values: np.ndarray, groups: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(values).groupby(groups.to_numpy()).mean()


def predicted_interest(interest: csr_array, factors: int) -> np.ndarray:
    """Fill in the products each user never saw, from a few hidden tastes (SVD)."""
    left, strength, right = svds(interest, k=factors, random_state=0)
    return (left * strength) @ right


def top_products(ratings: np.ndarray) -> np.ndarray:
    return np.argsort(-ratings, axis=-1)[..., :TOP]


def hit_rates(picks: dict[str, np.ndarray], actual: csr_array) -> dict[str, float]:
    """Share of new users who clicked at least one of the five products picked for them."""
    seen = actual.toarray() > 0
    rows = np.arange(len(seen))[:, None]
    return {name: float(seen[rows, pick].any(axis=1).mean()) for name, pick in picks.items()}


def new_user_test(people: pd.DataFrame, items: pd.DataFrame, log: pd.DataFrame, cutoff: pd.Timestamp, factors: int) -> tuple[dict[str, float], int]:
    """Learn from everything before the cutoff, then recommend to users first seen in the week after it."""
    first_seen = log.groupby("user")["time"].min().reindex(people["user"])
    log = log[log["time"] < cutoff + pd.Timedelta(days=7)]
    old = (first_seen < cutoff).to_numpy()
    new = first_seen.between(cutoff, cutoff + pd.Timedelta(days=7), inclusive="left").to_numpy()
    shape = len(people), len(items)
    past, future = scores(log[log["time"] < cutoff], *shape)[old], scores(log[log["time"] >= cutoff], *shape)[new]
    groups, n = group_of(people), int(new.sum())
    group_clicks = by_group(past.toarray(), groups[old]).loc[groups[new]].to_numpy()
    group_ratings = by_group(predicted_interest(past, factors), groups[old]).loc[groups[new]].to_numpy()
    picks = {
        "Random products": np.random.default_rng(0).integers(0, shape[1], (n, TOP)),
        "Bestsellers for everyone": np.tile(top_products(past.sum(axis=0)), (n, 1)),
        "Average interest of the group": top_products(group_clicks),
        "SVD ratings averaged by group": top_products(group_ratings),
    }
    return hit_rates(picks, future), n


def chart(rates: dict[str, float]) -> None:
    fig, ax = plt.subplots(figsize=(8, 2.8))
    colours = ["#c4c4c4", "#c4c4c4", "#84b9f3", "#257de0"]
    ax.barh(list(rates), list(rates.values()), color=colours, height=0.6)
    for i, rate in enumerate(rates.values()):
        ax.text(rate + 0.005, i, f"{rate:.0%}", va="center", color="#191919")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelbottom=False, labelcolor="#191919")
    ax.set_title("New users who clicked at least one of their five recommendations", loc="left", fontsize=11, color="#191919")
    fig.tight_layout()
    fig.savefig(HERE / "hit_rate.png", dpi=160)


def main() -> None:
    people, items, log = make_data()
    describe(click_table(log), people, items)
    # The number of hidden tastes is chosen on the fourth week, so the fifth stays unseen.
    trial = {k: new_user_test(people, items, log, CUTOFF - pd.Timedelta(days=7), k)[0]["SVD ratings averaged by group"] for k in (5, 10, 20, 40, 80)}
    factors = max(trial, key=trial.get)
    rates, n = new_user_test(people, items, log, CUTOFF, factors)
    print(f"tastes tried {({k: round(v, 3) for k, v in trial.items()})}, chose {factors}; {n:,} new users in the last week")
    print(pd.Series(rates).round(3).to_string())
    pd.Series(rates, name="clicked_one_of_five").rename_axis("model").to_csv(HERE / "results.csv", float_format="%.4f")
    chart(rates)


if __name__ == "__main__":
    main()
