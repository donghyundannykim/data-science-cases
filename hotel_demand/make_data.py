"""Make up three years of bookings for two hotels."""

import numpy as np
import pandas as pd

START, DAYS = pd.Timestamp("2022-07-01"), 3 * 365
HOTELS = {
    # rooms wanted per day, summer swing, weekend lift, yearly growth, share cancelled
    "City hotel": {"level": 38, "summer": 0.22, "weekend": 0.25, "growth": 0.10, "cancelled": 0.30},
    "Beach hotel": {"level": 22, "summer": 0.60, "weekend": 0.12, "growth": 0.04, "cancelled": 0.22},
}


def arrivals_per_day(hotel: dict, rng: np.random.Generator) -> np.ndarray:
    day = np.arange(DAYS)
    dates = START + pd.to_timedelta(day, unit="D")
    season = 1 + hotel["summer"] * np.cos(2 * np.pi * (dates.day_of_year - 205) / 365.25)
    weekend = 1 + hotel["weekend"] * dates.day_of_week.isin([4, 5])
    drift = np.zeros(DAYS)  # demand wanders for weeks at a time, as real demand does
    for t in range(1, DAYS):
        drift[t] = 0.97 * drift[t - 1] + rng.normal(0, 0.035)
    return rng.poisson(hotel["level"] * season * weekend * (1 + hotel["growth"] * day / 365) * np.exp(drift))


def make_data(seed: int = 0) -> pd.DataFrame:
    """One row per booking, including the ones that were cancelled or never showed up."""
    rng = np.random.default_rng(seed)
    tables = []
    for name, hotel in HOTELS.items():
        arrivals = np.repeat(np.arange(DAYS), arrivals_per_day(hotel, rng))
        n = len(arrivals)
        arrival = START + pd.to_timedelta(arrivals, unit="D")
        summer = np.cos(2 * np.pi * (arrival.day_of_year.to_numpy() - 205) / 365.25)
        lead = np.minimum(rng.gamma(1.1, 45 + 15 * summer).astype(int), 400)
        nights = 1 + rng.poisson(1.6 if name == "City hotel" else 2.8, n)
        # Early bookings are cancelled more often.
        chance = hotel["cancelled"] * (0.6 + 0.8 * np.minimum(lead, 120) / 120)
        status = np.where(rng.random(n) < chance, "Cancelled", "Checked out")
        status[(status == "Checked out") & (rng.random(n) < 0.01)] = "No-show"
        gone = np.where(status == "Cancelled", (lead * rng.random(n)).astype(int), 0)  # days before arrival
        table = pd.DataFrame(
            {
                "hotel": name,
                "booked": arrival - pd.to_timedelta(lead, unit="D"),
                "arrival": arrival,
                "nights": nights,
                "status": status,
                "cancelled_on": (arrival - pd.to_timedelta(gone, unit="D")).where(status != "Checked out"),
                "adults": rng.choice([0, 1, 2, 3], n, p=[0.004, 0.226, 0.70, 0.07]),
                "children": rng.choice([0, 1, 2], n, p=[0.9, 0.06, 0.04]),
                "babies": rng.choice([0, 1, 9], n, p=[0.988, 0.0118, 0.0002]),
                "price": (rng.normal(95, 18, n) * (1 + 0.25 * summer)).round(2),
                "changes": rng.poisson(0.2, n),
                "requests": rng.poisson(0.6, n),
                "parking": rng.choice([0, 1, 6], n, p=[0.92, 0.0795, 0.0005]),
                "returning": rng.random(n) < 0.04,
            }
        )
        tables.append(table)
    return pd.concat(tables, ignore_index=True)
