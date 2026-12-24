"""Predict product prices, and show how the way you split the data changes the answer."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).parent
# Left out: total_price and lag_price, which give the answer away, and the
# competitor columns, tested separately below.
NUMBERS = [
    "freight_price", "product_name_lenght", "product_description_lenght", "product_photos_qty",
    "product_weight_g", "product_score", "customers", "volume", "weekday", "weekend", "holiday", "month", "year",
]
COMPETITORS = ["comp_1", "comp_2", "comp_3", "ps1", "ps2", "ps3", "fp1", "fp2", "fp3"]


class CategoryMean:
    """Baseline: the average price of the product's category."""

    def fit(self, x, y):
        self.overall = y.mean()
        self.means = y.groupby(x["product_category_name"]).mean()
        return self

    def predict(self, x):
        return x["product_category_name"].map(self.means).fillna(self.overall).to_numpy()


def models(columns: list[str]) -> dict:
    def prepare():
        return make_column_transformer(
            (StandardScaler(), columns),
            (OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["product_category_name"]),
        )

    return {
        "Category average": CategoryMean(),
        "Ridge regression": make_pipeline(prepare(), Ridge()),
        "Random forest": make_pipeline(prepare(), RandomForestRegressor(300, random_state=0, n_jobs=-1)),
        "Gradient boosting": make_pipeline(prepare(), GradientBoostingRegressor(random_state=0)),
    }


def cross_validate(data: pd.DataFrame, model, splitter) -> dict:
    y = data["unit_price"]
    predicted = np.zeros(len(data))
    groups = data["product_id"] if isinstance(splitter, GroupKFold) else None
    for train, test in splitter.split(data, y, groups=groups):
        predicted[test] = model.fit(data.iloc[train], y.iloc[train]).predict(data.iloc[test])
    return {"R2": r2_score(y, predicted), "average_error": mean_absolute_error(y, predicted)}


def main() -> None:
    data = pd.read_csv(HERE.parent / "data/retail_price.csv")
    print(f"{len(data)} monthly rows, {data['product_id'].nunique()} products, average price {data['unit_price'].mean():.0f}")
    splits = {
        "random rows": KFold(5, shuffle=True, random_state=0),
        "new products": GroupKFold(5, shuffle=True, random_state=0),
    }
    rows = []
    for features, columns in (("product details", NUMBERS), ("with competitor prices", NUMBERS + COMPETITORS)):
        for name, model in models(columns).items():
            for split, splitter in splits.items():
                rows.append({"features": features, "model": name, "split": split, **cross_validate(data, model, splitter)})
    table = pd.DataFrame(rows).pivot(index=["features", "model"], columns="split", values=["R2", "average_error"])
    print(table.round(2).to_string())
    table.columns = [f"{metric}_{split.replace(' ', '_')}" for metric, split in table.columns]
    table.to_csv(HERE / "results.csv", float_format="%.3f")


if __name__ == "__main__":
    main()
