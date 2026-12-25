"""Make up two years of monthly prices and sales for 80 products in a small online shop."""

import numpy as np
import pandas as pd

CATEGORIES = {  # typical price, how much a price rise hurts sales, how far this shop sits above or below the market
    "Bedding": (75, 1.4, -0.05),
    "Computers": (120, 1.9, -0.10),
    "Garden": (60, 1.2, 0.05),
    "Health": (45, 1.1, 0.10),
    "Kitchen": (38, 1.6, -0.05),
    "Perfume": (85, 0.9, 0.15),
    "Watches": (140, 1.0, 0.10),
}


def make_data(products: int = 80, seed: int = 0) -> pd.DataFrame:
    """One row per product and month, from the month the product was first sold."""
    rng = np.random.default_rng(seed)
    months = pd.date_range("2023-01-01", periods=24, freq="MS")
    season = 1 + 0.12 * np.sin(2 * np.pi * np.arange(24) / 12) + 0.25 * (months.month == 11)
    tables = []
    for product in range(products):
        category = str(rng.choice(list(CATEGORIES)))
        typical, elasticity, position = CATEGORIES[category]
        quality = rng.normal(0, 0.35)
        weight = np.exp(rng.normal(6.8, 0.8))  # grams
        fair = typical * np.exp(0.8 * quality) * (weight / 900) ** 0.12
        first = rng.integers(0, 14)
        n = 24 - first

        # Three rivals follow the same product, each a bit above or below its fair price.
        market = np.cumsum(rng.normal(0, 0.012, n))
        rivals = fair * np.exp(rng.normal(0, 0.10, 3)[:, None] + market + np.cumsum(rng.normal(0, 0.012, (3, n)), axis=1))
        price = fair * np.exp(position + 0.15 * quality + rng.normal(0, 0.06) + 0.5 * market + np.cumsum(rng.normal(0, 0.02, n) * (rng.random(n) < 0.4)))
        demand = 14 * np.exp(0.9 * quality) * season[first:] * (price / rivals.mean(axis=0)) ** -elasticity
        rating = np.clip(4 + 0.5 * quality + rng.normal(0, 0.15), 1, 5)
        table = pd.DataFrame(
            {
                "product": f"{category.lower()}_{product}",
                "category": category,
                "month": months[first:],
                "price": price,
                "units": rng.poisson(demand),
                "customers": rng.poisson(demand * 4),
                "freight": 6 + 0.006 * weight + rng.normal(0, 1, n),
                "rating": np.clip(rating + rng.normal(0, 0.05, n), 1, 5),
                "weight_g": weight.round(),
                "photos": rng.integers(1, 9),
                "name_length": rng.integers(20, 61),
                "description_length": rng.integers(100, 3000),
                "volume_cm3": (weight * 4 * np.exp(rng.normal(0, 0.3))).round(),
            }
        )
        for i, rival in enumerate(rivals, start=1):
            table[f"rival_{i}_price"] = rival
            table[f"rival_{i}_rating"] = np.clip(4 + rng.normal(0, 0.3) + rng.normal(0, 0.05, n), 1, 5)
            table[f"rival_{i}_freight"] = 6 + 0.006 * weight + rng.normal(0, 1.5, n)
        tables.append(table.round({column: 2 for column in table.select_dtypes("number")}))
    return pd.concat(tables, ignore_index=True)
