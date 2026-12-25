"""Suggest a price for a product from its details and what competitors charge."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from statsmodels.stats.outliers_influence import variance_inflation_factor
from xgboost import XGBRegressor

from make_data import make_data

HERE = Path(__file__).parent
RIVALS = (1, 2, 3)
MODELS = {
    "Linear regression": LinearRegression(),
    "Ridge": make_pipeline(StandardScaler(), Ridge()),
    "Lasso": make_pipeline(StandardScaler(), Lasso(alpha=0.1)),
    "Decision tree": DecisionTreeRegressor(random_state=0),
    "Random forest": RandomForestRegressor(random_state=0),
    "Gradient boosting": GradientBoostingRegressor(random_state=0),
    "XGBoost": XGBRegressor(random_state=0, n_jobs=1),
    "CatBoost": CatBoostRegressor(random_seed=0, verbose=0, thread_count=1, iterations=400, allow_writing_files=False),
    "Neural network": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(50, 50), max_iter=1500, random_state=0)),
    "Nearest neighbours": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5)),
    "LightGBM": LGBMRegressor(random_state=0, verbose=-1, n_jobs=1),
}


def add_features(table: pd.DataFrame) -> pd.DataFrame:
    """Calendar counts, and how the product compares with its three rivals."""
    first_day, next_month = (month.to_numpy().astype("datetime64[D]") for month in (table["month"], table["month"] + pd.offsets.MonthBegin()))
    weekdays = np.busday_count(first_day, next_month)
    table = table.assign(weekdays=weekdays, weekend_days=table["month"].dt.days_in_month - weekdays, month_number=table["month"].dt.month)
    for i in RIVALS:
        table[f"rating_gap_{i}"] = table["rating"] - table[f"rival_{i}_rating"]
        table[f"freight_gap_{i}"] = table["freight"] - table[f"rival_{i}_freight"]
    return table.drop(columns=[f"rival_{i}_{what}" for i in RIVALS for what in ("rating", "freight")])


def drop_overlapping(x: pd.DataFrame, limit: float = 10) -> pd.DataFrame:
    """Remove inputs that the others already explain, one at a time (variance inflation factor)."""
    x = x.copy()
    while True:
        values = x.assign(constant=1.0).to_numpy(float)
        factors = [variance_inflation_factor(values, i) for i in range(x.shape[1])]
        worst = int(np.argmax(factors))
        if factors[worst] <= limit:
            return x
        print(f"  dropped {x.columns[worst]} ({factors[worst]:.0f})")
        x = x.drop(columns=x.columns[worst])


def rivals_price(table: pd.DataFrame) -> pd.Series:
    return table[[f"rival_{i}_price" for i in RIVALS]].mean(axis=1)


def average_miss(price: pd.Series, suggested: np.ndarray) -> float:
    """Mean absolute percentage error (MAPE)."""
    return float(np.mean(np.abs(suggested - price) / price))


def score(name: str, x: pd.DataFrame, with_gap: pd.DataFrame, table: pd.DataFrame) -> dict:
    """The same model under three tests, from the easiest to the fairest, and then with a better question."""
    price, rivals = table["price"], rivals_price(table)
    random_months, new_products = KFold(5, shuffle=True, random_state=0), GroupKFold(5)

    def predict(x: pd.DataFrame, target: pd.Series, folds: KFold | GroupKFold) -> np.ndarray:
        return cross_val_predict(MODELS[name], x, target, cv=list(folds.split(x, groups=table["product"] if folds is new_products else None)))

    return {
        "model": name,
        "answer in the inputs": average_miss(price, predict(with_gap, price, random_months)),
        "random months": average_miss(price, predict(x, price, random_months)),
        "new products": average_miss(price, predict(x, price, new_products)),
        "new products, relative to rivals": average_miss(price, rivals * predict(x, price / rivals, new_products)),
    }


def chart(results: pd.DataFrame, rivals: float) -> None:
    results = results.sort_values("new products, relative to rivals", ascending=False)
    tests = {
        "random months": ("#c4c4c4", "Months it had not seen"),
        "new products": ("#84b9f3", "Products it had not seen"),
        "new products, relative to rivals": ("#0f4f9e", "Products it had not seen, priced relative to rivals"),
    }
    y = np.arange(len(results))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hlines(y, results[list(tests)].min(axis=1), results[list(tests)].max(axis=1), color="#e6e6e6", lw=3, zorder=1)
    for column, (colour, label) in tests.items():
        ax.scatter(results[column], y, s=60, color=colour, label=label, zorder=3)
    ax.axvline(rivals, color="#666666", ls="--", lw=1.2, zorder=0)
    ax.text(rivals, len(results) - 0.35, f"Copying the rivals' average price: {rivals:.1%}", ha="center", fontsize=9, color="#191919")
    ax.set_yticks(y, results["model"])
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlabel("Average miss", color="#666666")
    ax.set_xlim(0)
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors="#191919")
    fig.tight_layout()
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(0.02, 1.0), labelcolor="#191919", fontsize=9.5)
    fig.savefig(HERE / "models.png", dpi=160, bbox_inches="tight")


def main() -> None:
    table = add_features(make_data())
    x = drop_overlapping(table.drop(columns=["price", "product", "category", "month"]))
    x = x.join(pd.get_dummies(table["category"], dtype=float))
    with_gap = x.assign(price_gap=table["price"] - table["rival_1_price"], rival_1_price=table["rival_1_price"])
    results = pd.DataFrame(Parallel(n_jobs=-1)(delayed(score)(name, x, with_gap, table) for name in MODELS)).sort_values("new products, relative to rivals")
    rivals = average_miss(table["price"], rivals_price(table))
    print(f"{len(table):,} rows, {table['product'].nunique()} products, {x.shape[1]} inputs. Copying the rivals' average misses by {rivals:.1%}")
    print(results.round(3).to_string(index=False))
    results.to_csv(HERE / "results.csv", index=False, float_format="%.4f")
    chart(results, rivals)


if __name__ == "__main__":
    main()
