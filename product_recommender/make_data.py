"""Make up a month of clicks and purchases in a small shop."""

import numpy as np
import pandas as pd

START, DAYS = pd.Timestamp("2025-03-01"), 35
AGES = ["15-19", "20-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50+"]
CATEGORIES = ["Beauty", "Fashion", "Food", "Home", "Kids", "Sports", "Tech", "Toys"]


def make_data(users: int = 12_000, products: int = 900, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Users, products, and a log with one row per click or purchase."""
    rng = np.random.default_rng(seed)
    age = rng.choice(len(AGES), users, p=[0.09, 0.15, 0.17, 0.16, 0.15, 0.12, 0.09, 0.07])
    gender = rng.integers(0, 2, users)
    category = rng.integers(0, len(CATEGORIES), products)
    price = np.exp(rng.normal(np.array([2.9, 3.4, 2.5, 3.6, 3.0, 3.7, 4.8, 3.1])[category], 0.5)).round(2)
    fame = rng.normal(0, 0.9, products)

    # Taste changes smoothly with age and differs by gender, for categories and for single products.
    curve = np.stack([np.ones(len(AGES)), np.linspace(-1, 1, len(AGES)), np.cos(np.linspace(0, np.pi * 1.5, len(AGES)))], axis=1)
    by_category = rng.normal(0, 0.7, (2, 3, len(CATEGORIES)))[:, :, category]
    by_product = rng.normal(0, 0.5, (2, 3, products))
    group_taste = np.einsum("ak,gkp->gap", curve, by_category + by_product)
    own_taste = rng.normal(0, 0.8, (users, len(CATEGORIES)))

    rows = []
    joined = rng.integers(0, DAYS, users) * (rng.random(users) < 0.35)  # a third arrive during the month
    for user in range(users):
        pull = np.exp(fame + group_taste[gender[user], age[user]] + own_taste[user, category])
        seen = rng.choice(products, 1 + rng.poisson(5), p=pull / pull.sum())
        for product in np.unique(seen):
            first = joined[user] + rng.random() * (DAYS - joined[user])
            clicks = np.sort(first + np.append(0, rng.exponential(1.5, rng.poisson(0.8))))
            rows += [(user, product, day, "click") for day in clicks]
            if rng.random() < 0.035 * (price[product] / 25) ** -0.35 * (1 + 0.5 * (len(clicks) > 2)):
                bought = clicks[-1] + rng.exponential(0.6)
                rows.append((user, product, bought, "purchase"))
                rows += [(user, product, bought + wait, "click") for wait in rng.exponential(2, rng.poisson(0.5))]
    log = pd.DataFrame(rows, columns=["user", "product", "day", "event"])
    log = log[log["day"] < DAYS].sort_values("day", ignore_index=True)
    log["time"] = (START + pd.to_timedelta(log.pop("day"), unit="D")).dt.floor("s")

    people = pd.DataFrame({"user": np.arange(users), "age": np.array(AGES, dtype=object)[age], "gender": np.where(gender == 1, "F", "M")})
    people.loc[rng.random(users) < 0.12, ["age", "gender"]] = "unknown"
    items = pd.DataFrame({"product": np.arange(products), "category": np.array(CATEGORIES)[category], "price": price})
    return people, items, log
