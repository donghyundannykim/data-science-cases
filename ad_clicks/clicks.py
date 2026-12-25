"""Predict which ads get clicked when only about one in a hundred does."""

import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, QuantileTransformer
from xgboost import XGBClassifier

from make_data import DAYS, START, make_data

HERE = Path(__file__).parent
VALIDATE, TEST = START + pd.Timedelta(days=DAYS - 6), START + pd.Timedelta(days=DAYS - 3)
CLICK_SHARES = (0.45, 0.50)  # share of clicks in the training rows after dropping most of the non-clicks
VERSIONS = {  # four ways to prepare the same inputs
    "as is": lambda: FunctionTransformer(),
    "missing as 0": lambda: SimpleImputer(strategy="constant", fill_value=0),
    "scaled 0 to 1": lambda: make_pipeline(SimpleImputer(strategy="constant", fill_value=0), MinMaxScaler()),
    "Gaussian rank": lambda: make_pipeline(SimpleImputer(strategy="constant", fill_value=0), QuantileTransformer(output_distribution="normal", random_state=0)),
}
MODELS = {  # model and the settings to try
    "XGBoost": (XGBClassifier, {"max_depth": [3, 5], "learning_rate": [0.03, 0.1]}, {"n_estimators": 150, "n_jobs": 1, "random_state": 0}),
    "LightGBM": (LGBMClassifier, {"num_leaves": [7, 31], "learning_rate": [0.03, 0.1]}, {"n_estimators": 150, "n_jobs": 1, "random_state": 0, "verbose": -1}),
    "Random forest": (RandomForestClassifier, {"max_depth": [6, 12]}, {"n_estimators": 200, "random_state": 0}),
    "Logistic regression": (LogisticRegression, {"alpha": [1, 10]}, {"solver": "newton-cholesky"}),
}
READS_MISSING = {"XGBoost", "LightGBM"}  # the other two need every value filled in


def features(table: pd.DataFrame) -> pd.DataFrame:
    time = table["time"].dt
    return table.drop(columns=["time", "clicked"]).assign(hour=time.hour, weekday=time.day_of_week)


def sample_non_clicks(table: pd.DataFrame, click_share: float) -> tuple[pd.DataFrame, float]:
    """Keep every click and a random part of the rest. Also return the part that was kept."""
    clicks, rest = table[table["clicked"] == 1], table[table["clicked"] == 0]
    kept = len(clicks) * (1 - click_share) / click_share / len(rest)
    return pd.concat([clicks, rest.sample(frac=kept, random_state=0)]), kept


def undo_sampling(chance: np.ndarray, kept: float) -> np.ndarray:
    """Turn the chances learned on sampled rows back into real-world chances."""
    return chance / (chance + (1 - chance) / kept)


def fit_and_predict(model: str, settings: dict, version: str, train: pd.DataFrame, new: pd.DataFrame) -> np.ndarray:
    kind, _, fixed = MODELS[model]
    pipeline = make_pipeline(VERSIONS[version](), kind(**settings, **fixed))
    return pipeline.fit(features(train), train["clicked"]).predict_proba(features(new))[:, 1]


def trials() -> list[tuple]:
    out = []
    for name, (_, grid, _) in MODELS.items():
        for version, share in itertools.product(VERSIONS, CLICK_SHARES):
            if version != "as is" or name in READS_MISSING:
                out += [(name, dict(zip(grid, values)), version, share) for values in itertools.product(*grid.values())]
    return out


def search(train: pd.DataFrame, later: pd.DataFrame) -> pd.DataFrame:
    """Try every model, setting, version and sampling rate, and score each on later days."""
    samples = {share: sample_non_clicks(train, share)[0] for share in CLICK_SHARES}

    def trial(model: str, settings: dict, version: str, share: float) -> dict:
        chance = fit_and_predict(model, settings, version, samples[share], later)
        return {"model": model, "settings": settings, "version": version, "click_share": share, "auc": roc_auc_score(later["clicked"], chance)}

    return pd.DataFrame(Parallel(n_jobs=-1)(delayed(trial)(*args) for args in trials())).sort_values("auc", ascending=False)


def test(best: pd.DataFrame, past: pd.DataFrame, future: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Refit the best version of each model, then score it on the last three days, with every row kept."""
    clicked, chances, rows = future["clicked"], {}, []
    usual = np.full(len(future), past["clicked"].mean())
    rows.append({"model": "Say no to everyone", "version": "", "accuracy": 1 - clicked.mean(), "auc": 0.5, "log_loss": log_loss(clicked, usual), "log_loss_uncorrected": np.nan})
    for row in best.itertuples():
        sample, kept = sample_non_clicks(past, row.click_share)
        raw = fit_and_predict(row.model, row.settings, row.version, sample, future)
        chances[row.model] = raw, undo_sampling(raw, kept)
        rows.append(
            {
                "model": row.model,
                "version": row.version,
                "accuracy": ((chances[row.model][1] > 0.5) == clicked).mean(),
                "auc": roc_auc_score(clicked, raw),
                "log_loss": log_loss(clicked, chances[row.model][1]),
                "log_loss_uncorrected": log_loss(clicked, raw),
            }
        )
    return pd.DataFrame(rows), chances


def chart(chance: np.ndarray, clicked: pd.Series, name: str) -> None:
    tenth = pd.qcut(pd.Series(chance).rank(method="first"), 10, labels=range(1, 11))
    table = pd.DataFrame({"tenth": tenth, "predicted": chance, "clicked": clicked.to_numpy()}).groupby("tenth", observed=True).mean()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.bar(table.index, table["clicked"], color="#84b9f3", width=0.7, label="Really clicked")
    ax.plot(table.index.astype(int), table["predicted"], color="#191919", marker="o", ms=6, lw=0, label=f"Predicted by {name}")
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Ads shown in the last three days, from the tenth least likely to be clicked to the tenth most likely", color="#666666")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=1))
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors="#666666")
    ax.legend(frameon=False, loc="upper left", labelcolor="#191919")
    fig.tight_layout()
    fig.savefig(HERE / "click_rate.png", dpi=160)


def main() -> None:
    table = make_data()
    past, future = table[table["time"] < TEST], table[table["time"] >= TEST]
    print(f"{len(table):,} ads shown, {table['clicked'].mean():.2%} clicked")
    tried = search(past[past["time"] < VALIDATE], past[past["time"] >= VALIDATE])
    print(tried.groupby(["model", "version"])["auc"].max().unstack().round(3).to_string())
    print(tried.groupby("click_share")["auc"].mean().round(4).to_string())
    best = tried.drop_duplicates("model")
    results, chances = test(best, past, future)
    print(results.round(4).to_string(index=False))
    results.to_csv(HERE / "results.csv", index=False, float_format="%.4f")
    winner = best["model"].iloc[0]
    chart(chances[winner][1], future["clicked"], winner)


if __name__ == "__main__":
    main()
