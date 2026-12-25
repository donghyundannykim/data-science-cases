"""Is the new marketing channel worth its higher price?"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from make_data import make_data

HERE = Path(__file__).parent
COST = {"A": 12.00, "B": 21.00}  # price of one new member
BLUE = "#257de0"


def clean(users: pd.DataFrame, activity: pd.DataFrame, share: float = 0.005) -> pd.DataFrame:
    """Join the tables, count missing activity as zero and drop the oddest 0.5% of members.

    An isolation forest suits visits and revenue better than a z-score, because both
    are heavily skewed. Its automatic setting would remove far too many real members.
    """
    data = users.merge(activity, on="user_id", how="left").fillna({"visits": 0, "revenue": 0})
    normal = IsolationForest(contamination=share, random_state=0).fit_predict(data[["visits", "revenue"]]) == 1
    return data[normal].assign(profit=lambda d: d["revenue"] - d["channel"].map(COST))


def compare(data: pd.DataFrame) -> pd.DataFrame:
    """Test whether B is higher than A on each metric, without assuming equal spread."""
    a, b = data[data["channel"] == "A"], data[data["channel"] == "B"]
    rows = []
    for role, metric in (("primary", "profit"), ("secondary", "revenue"), ("guardrail", "visits")):
        test = stats.ttest_ind(b[metric], a[metric], equal_var=False, alternative="greater")
        interval = stats.ttest_ind(b[metric], a[metric], equal_var=False).confidence_interval()
        rows.append(
            {"role": role, "metric": metric, "A": a[metric].mean(), "B": b[metric].mean(),
             "difference": b[metric].mean() - a[metric].mean(), "low": interval.low, "high": interval.high, "p": test.pvalue}
        )
    return pd.DataFrame(rows).set_index("metric")


def what_drives_revenue(members: pd.DataFrame) -> pd.DataFrame:
    """Random forest importance two ways: from training, and by shuffling on held-out members."""
    x = pd.DataFrame(
        {
            "visits": members["visits"],
            "join month": members["joined"].dt.month,
            "age group": members["age_group"].astype("category").cat.codes,
            "sex": members["sex"].astype("category").cat.codes,
            "phone": members["os"].astype("category").cat.codes,
        }
    )
    train_x, test_x, train_y, test_y = train_test_split(x, members["revenue"], random_state=0)
    forest = RandomForestRegressor(200, min_samples_leaf=20, random_state=0, n_jobs=-1).fit(train_x, train_y)
    shuffled = permutation_importance(forest, test_x, test_y, n_repeats=10, random_state=0)
    table = pd.DataFrame({"built_in": forest.feature_importances_, "shuffled": shuffled.importances_mean}, index=x.columns)
    return table.sort_values("built_in", ascending=False)


def next_ideas(members: pd.DataFrame) -> pd.DataFrame:
    """Three ideas for getting more from channel B, checked on the data we already have."""
    early = members["joined"].dt.month <= 3
    oldest = members["age_group"] == "55+"
    visits = stats.spearmanr(members["visits"], members["revenue"])
    rows = [
        ("Early members spend more", members.loc[early, "revenue"].mean() - members.loc[~early, "revenue"].mean(),
         stats.ttest_ind(members.loc[early, "revenue"], members.loc[~early, "revenue"], equal_var=False).pvalue),
        ("Members aged 55+ spend more", members.loc[oldest, "revenue"].mean() - members.loc[~oldest, "revenue"].mean(),
         stats.ttest_ind(members.loc[oldest, "revenue"], members.loc[~oldest, "revenue"], equal_var=False).pvalue),
        ("More visits go with more revenue (rank correlation)", visits.statistic, visits.pvalue),
    ]
    return pd.DataFrame(rows, columns=["idea", "effect", "p"]).set_index("idea")


def chart(data: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    bins = np.arange(0, 81, 2)
    for channel, colour, side in (("A", "#8a8a8a", "right"), ("B", BLUE, "left")):
        revenue = data.loc[data["channel"] == channel, "revenue"]
        share, _ = np.histogram(revenue, bins=bins)
        ax.stairs(share / len(revenue) * 100, bins, color=colour, lw=2, label=f"Channel {channel}")
        ax.axvline(revenue.mean(), color=colour, lw=1.2, ls=(0, (4, 3)))
        ax.text(revenue.mean(), 1.03, f"{channel} averages ${revenue.mean():.2f}", ha=side, transform=ax.get_xaxis_transform(), color="#191919", fontsize=9.5)
    ax.set_xlabel("Revenue per member", color="#666666")
    ax.set_ylabel("Share of members", color="#666666")
    ax.xaxis.set_major_formatter("${x:.0f}")
    ax.yaxis.set_major_formatter("{x:.0f}%")
    ax.set_xlim(0, 80)
    ax.set_ylim(0)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors="#666666")
    ax.legend(frameon=False, loc="center right", labelcolor="#191919")
    fig.savefig(HERE / "revenue.png", dpi=160, bbox_inches="tight")


def main() -> None:
    data = clean(*make_data())
    table = compare(data)
    print(data["channel"].value_counts().to_string())
    print(table.round(3).to_string())
    print(f"B still beats A until a new member costs ${COST['B'] + table.loc['profit', 'difference']:.2f}")
    b = data[data["channel"] == "B"]
    # Members who never came back have zero visits and zero revenue. Left in, they
    # make visits look like the main driver of revenue.
    for name, members in (("all of B", b), ("B members who came back", b[b["visits"] > 0])):
        print(f"\n{name}\n{what_drives_revenue(members).round(3).to_string()}\n{next_ideas(members).round(4).to_string()}")
    table.to_csv(HERE / "results.csv", float_format="%.4f")
    chart(data)


if __name__ == "__main__":
    main()
