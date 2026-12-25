"""Which students will drop out of an online course, judging by their first week?"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from make_data import PLATFORM, TEACHING, make_data

HERE = Path(__file__).parent
KEYS = ["student", "course"]
GROUPS = ["paid_by", "device", "age_group", "length"]
INPUTS = ["teaching", "platform", "not_started", "days_to_first_lesson", *GROUPS]


# ---------- 1. from two tables to a few clear inputs ----------


def build(signups: pd.DataFrame, survey: pd.DataFrame) -> pd.DataFrame:
    """Join on student and course, because one student can take several courses."""
    table = signups.merge(survey, on=KEYS, validate="one_to_one")
    # Ratings of the same theme move together, so each theme becomes one score.
    table["teaching"] = table[TEACHING].mean(axis=1)
    table["platform"] = table[PLATFORM].mean(axis=1)
    return add_groups(table)


def add_groups(table: pd.DataFrame) -> pd.DataFrame:
    table["age_group"] = pd.cut(table["age"], [0, 25, 35, 45, 55, 100], labels=["under 25", "25-34", "35-44", "45-54", "55+"], right=False).astype(str)
    table["length"] = pd.qcut(table["hours"], 3, labels=["short", "medium", "long"]).astype(str)
    # An empty wait is not a gap in the data. It means the student has not started.
    table["not_started"] = table["days_to_first_lesson"].isna().astype(int)
    table["days_to_first_lesson"] = table["days_to_first_lesson"].fillna(0)
    return table


def rating_links(table: pd.DataFrame) -> dict[str, float]:
    """Average correlation between two ratings of the same theme, and of different themes."""
    link = table[TEACHING + PLATFORM].corr().to_numpy()
    theme = np.array([0] * len(TEACHING) + [1] * len(PLATFORM))
    same, other = theme[:, None] == theme, ~np.eye(len(theme), dtype=bool)
    return {"same theme": link[same & other].mean(), "different themes": link[~same].mean()}


# ---------- 2. models ----------


def with_groups(model) -> Pipeline:
    """Give every group its own yes-or-no column. Numbering them would invent an order."""
    return make_pipeline(make_column_transformer((OneHotEncoder(), GROUPS), remainder="passthrough"), model)


def logistic() -> Pipeline:
    return with_groups(make_pipeline(StandardScaler(), LogisticRegression()))


def forest() -> Pipeline:
    return with_groups(RandomForestClassifier(200, min_samples_leaf=10, random_state=0, n_jobs=-1))


def split_by_student(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep all courses of one student on the same side."""
    train, test = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(table, groups=table["student"]))
    return table.iloc[train], table.iloc[test]


def evaluate(model, train: pd.DataFrame, test: pd.DataFrame, columns: list[str]) -> dict[str, float]:
    model.fit(train[columns], train["dropped_out"])
    guess, chance, real = model.predict(test[columns]), model.predict_proba(test[columns])[:, 1], test["dropped_out"]
    riskiest = np.argsort(-chance)[: len(test) // 5]
    return {
        "accuracy": accuracy_score(real, guess),
        "precision": precision_score(real, guess, average="macro", zero_division=0),
        "recall": recall_score(real, guess, average="macro"),
        "f1": f1_score(real, guess, average="macro"),
        "auc": roc_auc_score(real, chance),
        "dropouts_in_riskiest_fifth": real.iloc[riskiest].mean(),
    }


def importance(model, test: pd.DataFrame) -> pd.Series:
    """How much AUC is lost when one input is shuffled."""
    shuffled = permutation_importance(model, test[INPUTS], test["dropped_out"], scoring="roc_auc", n_repeats=5, random_state=0)
    return pd.Series(shuffled.importances_mean, INPUTS).sort_values(ascending=False)


def careless(signups: pd.DataFrame, survey: pd.DataFrame) -> tuple[dict[str, float], pd.Series]:
    """Two easy mistakes: join on the student alone, and leave the student number among the inputs."""
    table = signups.merge(survey.drop(columns="course"), on="student")
    table = add_groups(table.assign(teaching=table[TEACHING].mean(axis=1), platform=table[PLATFORM].mean(axis=1)))
    print(f"\nCareless join: {len(signups):,} sign-ups became {len(table):,} rows")
    model, columns = forest(), ["student", *INPUTS]
    result = evaluate(model, *train_test_split(table, test_size=0.2, random_state=0), columns)
    names = pd.Index(model[0].get_feature_names_out()).str.replace(r"^.*__", "", regex=True)
    return result, pd.Series(model[1].feature_importances_, names).sort_values(ascending=False)


# ---------- 3. results ----------


def chart(table: pd.DataFrame) -> None:
    """Dropout by teaching score, for the two kinds of payer."""
    bins = np.arange(1, 5.01, 0.5)
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for payer, label, colour in (("self", "Pay for themselves", "#257de0"), ("employer", "Employer pays", "#8a8a8a")):
        part = table[table["paid_by"] == payer]
        rate = part.groupby(pd.cut(part["teaching"], bins, include_lowest=True), observed=True)["dropped_out"].mean()
        middle = [interval.mid for interval in rate.index]
        ax.plot(middle, rate, color=colour, lw=2, marker="o", ms=6)
        ax.text(middle[-1] + 0.08, rate.iloc[-1], label, color="#191919", va="center", fontsize=9.5)
    ax.set_xlabel("Teaching score after the first week (1 to 5)", color="#666666")
    ax.set_ylabel("Dropped out", color="#666666")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlim(1, 5.6)
    ax.set_xticks(range(1, 6))
    ax.set_ylim(0)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors="#666666")
    fig.tight_layout()
    fig.savefig(HERE / "dropout.png", dpi=160)


def main() -> None:
    signups, survey = make_data()
    table = build(signups, survey)
    print(f"{len(table):,} sign-ups by {table['student'].nunique():,} students, {table['dropped_out'].mean():.0%} dropped out")
    print("average correlation of two ratings:", {k: round(float(v), 2) for k, v in rating_links(table).items()})
    print(table.groupby(["paid_by", "length"])["dropped_out"].mean().unstack()[["short", "medium", "long"]].round(2).to_string())

    train, test = split_by_student(table)
    separate = [c for c in INPUTS if c not in ("teaching", "platform")] + TEACHING + PLATFORM
    best = forest()
    rows = {
        "Say everyone finishes": evaluate(DummyClassifier(strategy="most_frequent"), train, test, INPUTS),
        "Logistic regression": evaluate(logistic(), train, test, INPUTS),
        "Random forest": evaluate(best, train, test, INPUTS),
        "Random forest, seven separate ratings": evaluate(forest(), train, test, separate),
    }
    print("\nAUC lost when an input is shuffled\n" + importance(best, test).round(3).to_string())
    rows["Random forest, careless version"], built_in = careless(signups, survey)
    print("What the careless forest leans on\n" + built_in.head(5).round(3).to_string())

    results = pd.DataFrame(rows).T
    print("\n" + results.round(3).to_string())
    results.rename_axis("model").to_csv(HERE / "results.csv", float_format="%.4f")
    chart(table)


if __name__ == "__main__":
    main()
