"""Group customers by past behaviour, then check the groups against what they did next."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import retail  # noqa: E402

CUTOFF = pd.Timestamp("2011-09-09")  # leaves three months to check the groups on
NAMES = ["Best", "Loyal", "Occasional", "Lapsing"]


def recency_frequency_money(data: pd.DataFrame) -> pd.DataFrame:
    customers = data.groupby("CustomerID")
    return pd.DataFrame(
        {
            "days_since_last_order": (CUTOFF - customers["InvoiceDate"].max()).dt.days,
            "orders": customers["InvoiceNo"].nunique(),
            "spend": customers["Revenue"].sum(),
        }
    )


def rule_segments(table: pd.DataFrame) -> pd.Series:
    """Score each measure from 1 to 4 by quartile, then cut the total into four groups."""
    score = pd.DataFrame(
        {
            "recency": pd.qcut(-table["days_since_last_order"].rank(method="first"), 4, labels=False) + 1,
            "orders": pd.qcut(table["orders"].rank(method="first"), 4, labels=False) + 1,
            "spend": pd.qcut(table["spend"].rank(method="first"), 4, labels=False) + 1,
        }
    ).sum(axis=1)
    return pd.cut(score, [2, 5, 7, 10, 12], labels=NAMES[::-1]).astype(str)


def cluster_segments(table: pd.DataFrame, k: int = 4) -> tuple[pd.Series, dict]:
    """The same idea with k-means on logged, scaled values."""
    scaled = StandardScaler().fit_transform(np.log1p(table))
    quality = {
        n: silhouette_score(scaled, KMeans(n, n_init=10, random_state=0).fit_predict(scaled))
        for n in range(2, 8)
    }
    labels = pd.Series(KMeans(k, n_init=10, random_state=0).fit_predict(scaled), index=table.index)
    order = table["spend"].groupby(labels).mean().sort_values(ascending=False).index
    return labels.map(dict(zip(order, NAMES))), quality


def what_happened_next(table: pd.DataFrame, segment: pd.Series, future: pd.DataFrame) -> pd.DataFrame:
    later = future.groupby("CustomerID")["Revenue"].sum().reindex(table.index)
    result = table.assign(came_back=later.notna(), later_spend=later.fillna(0)).groupby(segment).agg(
        customers=("orders", "size"),
        median_days_since_order=("days_since_last_order", "median"),
        median_orders=("orders", "median"),
        median_spend=("spend", "median"),
        came_back=("came_back", "mean"),
        later_spend=("later_spend", "mean"),
        later_total=("later_spend", "sum"),
    )
    result["share_of_later_spend"] = result.pop("later_total") / later.sum()
    return result.loc[NAMES]


def chart(result: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    panels = (("came_back", "Bought again within three months"), ("share_of_later_spend", "Share of the next three months' revenue"))
    for ax, (column, title) in zip(axes, panels):
        bars = ax.barh(result.index, result[column] * 100, color="#257de0", height=0.5)
        ax.bar_label(bars, fmt="%.0f%%", padding=4, color="#191919", fontsize=10)
        ax.set_title(title, loc="left", fontsize=11, color="#191919")
        ax.set_xlim(0, 100)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors="#666666", labelsize=10)
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=3)
    fig.savefig(HERE / "segments.png", dpi=160, bbox_inches="tight")


def main() -> None:
    data = retail.load()
    past, future = data[data["InvoiceDate"] < CUTOFF], data[data["InvoiceDate"] >= CUTOFF]
    table = recency_frequency_money(past)
    rules = rule_segments(table)
    clusters, quality = cluster_segments(table)
    print(f"{len(table)} customers, {(future.CustomerID.isin(table.index)).sum()} later purchase lines")
    print("silhouette by number of clusters:", {k: round(v, 2) for k, v in quality.items()})
    for name, segment in (("rules", rules), ("k-means", clusters)):
        result = what_happened_next(table, segment, future)
        print(f"\n{name}\n{result.round(2).to_string()}")
        result.to_csv(HERE / f"results_{name.replace('-', '')}.csv", float_format="%.3f")
        if name == "rules":
            chart(result)


if __name__ == "__main__":
    main()
