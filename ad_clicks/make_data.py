"""Make up two weeks of ads shown in a phone app, few of which are clicked."""

import numpy as np
import pandas as pd

START, DAYS = pd.Timestamp("2025-09-01"), 14


def make_data(rows: int = 300_000, seed: int = 0) -> pd.DataFrame:
    """One row per ad shown, in order of time."""
    rng = np.random.default_rng(seed)
    hours = np.arange(DAYS * 24)
    busy = np.array([2, 1, 1, 1, 1, 2, 4, 6, 6, 5, 5, 6, 7, 6, 5, 5, 6, 7, 8, 9, 10, 10, 8, 4], dtype=float)[hours % 24]
    hour = np.sort(rng.choice(hours, rows, p=busy / busy.sum()))
    time = START + pd.to_timedelta(hour * 3600 + rng.integers(0, 3600, rows), unit="s")
    of_day, weekend = hour % 24, np.isin((START.day_of_week + hour // 24) % 7, [5, 6])

    users, ads = 20_000, 120
    user, ad = rng.integers(0, users, rows), rng.integers(0, ads, rows)
    curious, appeal = rng.normal(0, 0.7, users), rng.normal(0, 0.5, ads)
    table = pd.DataFrame(
        {
            "time": time,
            "slot": rng.choice([1, 2, 3, 4], rows, p=[0.4, 0.3, 0.2, 0.1]),
            "ad_type": rng.integers(0, 6, ads)[ad],
            "reward": np.exp(rng.normal(3, 1, ads))[ad].round(1),
            "times_seen": rng.geometric(0.35, rows) - 1,
            "days_since_install": np.exp(rng.normal(4, 1.2, users))[user].round(),
            "sessions_last_week": rng.poisson(np.exp(1.5 + 0.5 * rng.normal(size=users)))[user],
            "user_click_rate": np.clip(0.015 * np.exp(curious + rng.normal(0, 0.4, users)), 0, 1)[user].round(4),
            "ad_click_rate": np.clip(0.015 * np.exp(appeal + rng.normal(0, 0.2, ads)), 0, 1)[ad].round(4),
            "battery": rng.integers(5, 101, rows),
        }
    )
    z = (
        -4.75
        + curious[user]
        + appeal[ad]
        - 0.30 * (table["slot"] - 1)
        + 0.22 * np.log(table["reward"] / 20)
        - 0.25 * np.minimum(table["times_seen"], 6)
        + 0.35 * np.exp(-(((of_day - 21) / 3) ** 2))  # a late-evening bump that a straight line cannot follow
        + 0.15 * weekend
        + 0.4 * ((table["ad_type"] == 2) & (table["sessions_last_week"] > 6))
    )
    new_user = table["days_since_install"] < 14
    z += 0.5 * new_user
    table["clicked"] = (rng.random(rows) < 1 / (1 + np.exp(-z))).astype(int)

    # New users have no history yet, and some phones do not report their battery.
    table.loc[new_user & (rng.random(rows) < 0.8), ["user_click_rate", "sessions_last_week"]] = np.nan
    table.loc[rng.random(rows) < 0.15, "battery"] = np.nan
    table.loc[rng.random(rows) < 0.03, "reward"] = np.nan
    return table
