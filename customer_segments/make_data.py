"""Make up a year of weekly reading and payments on a story app."""

import numpy as np
import pandas as pd

WEEKS = pd.date_range("2024-01-07", periods=52, freq="7D")
CATEGORIES = ["comics", "novels", "books"]


def make_data(readers: int = 20_000, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return weekly reading (one row per reader, week and category) and weekly payments."""
    rng = np.random.default_rng(seed)
    first = np.where(rng.random(readers) < 0.6, 0, rng.integers(0, 45, readers))
    last = np.minimum(first + rng.geometric(1 / 45, readers), len(WEEKS))  # some stop, some stay
    habit = rng.beta(1.2, 1.6, readers)  # chance of opening the app in a given week
    pays = rng.random(readers) < 0.05 + 0.35 * habit
    budget = rng.lognormal(1.2, 0.7, readers)

    week = np.arange(len(WEEKS))
    active = (week >= first[:, None]) & (week < last[:, None]) & (rng.random((readers, len(WEEKS))) < habit[:, None])
    reader, week = np.nonzero(active)
    strength = habit[reader]
    days = 1 + rng.binomial(6, strength * 0.8)

    reading = []
    for category, share in zip(CATEGORIES, (0.75, 0.45, 0.1)):
        opened = rng.random(len(reader)) < share
        reading.append(
            pd.DataFrame(
                {
                    "reader": reader[opened],
                    "week": WEEKS[week[opened]],
                    "category": category,
                    "episodes": 1 + rng.poisson(8 * strength[opened]),
                    "days": np.minimum(days[opened], 1 + rng.binomial(6, strength[opened])),
                }
            )
        )
    paid = pays[reader] & (rng.random(len(reader)) < 0.15 + 0.6 * strength)
    payments = pd.DataFrame(
        {"reader": reader[paid], "week": WEEKS[week[paid]], "paid": (budget[reader[paid]] * rng.lognormal(0, 0.5, paid.sum())).round(2)}
    )
    return pd.concat(reading, ignore_index=True), payments
