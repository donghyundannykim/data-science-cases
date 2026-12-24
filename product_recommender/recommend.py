"""Recommend products from purchase history, tested on what people bought next."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import retail  # noqa: E402

CUTOFF = pd.Timestamp("2011-09-09")
TOP = 10


def popularity(history: csr_matrix) -> np.ndarray:
    counts = np.asarray(history.sum(axis=0)).ravel()
    return np.tile(counts, (history.shape[0], 1)).astype(float)


def random_scores(history: csr_matrix) -> np.ndarray:
    return np.random.default_rng(0).random(history.shape)


def similar_products(history: csr_matrix) -> np.ndarray:
    """Score a product by how often its buyers also bought what this customer has."""
    columns = normalize(history.T.tocsr())
    similarity = (columns @ columns.T).toarray()
    np.fill_diagonal(similarity, 0)
    return history @ similarity


def matrix_factors(history: csr_matrix, factors: int = 30) -> np.ndarray:
    """Truncated SVD on row-normalised history."""
    svd = TruncatedSVD(factors, random_state=0)
    return svd.inverse_transform(svd.fit_transform(normalize(history)))


def evaluate(scores: np.ndarray, history: csr_matrix, future: csr_matrix) -> dict:
    """Rank only products the customer has never bought, and look for the ones they buy next."""
    scores = np.where(history.toarray() > 0, -np.inf, scores)
    top = np.argpartition(-scores, TOP, axis=1)[:, :TOP]
    new = (future.toarray() > 0) & (history.toarray() == 0)
    buyers = new.any(axis=1)
    hits = np.take_along_axis(new, top, axis=1)[buyers]
    return {
        "hit_rate": hits.any(axis=1).mean(),
        "precision": hits.mean(),
        "products_shown": len(np.unique(top[buyers])),
        "customers": int(buyers.sum()),
    }


def main() -> None:
    data = retail.load()
    past, later = data[data["InvoiceDate"] < CUTOFF], data[data["InvoiceDate"] >= CUTOFF]
    customers = np.intersect1d(past["CustomerID"], later["CustomerID"])
    counts = past.groupby("StockCode")["CustomerID"].nunique()
    products = counts.index[counts >= 5]

    def matrix(purchases: pd.DataFrame, rows) -> csr_matrix:
        kept = purchases[purchases["CustomerID"].isin(rows) & purchases["StockCode"].isin(products)]
        pairs = kept[["CustomerID", "StockCode"]].drop_duplicates()
        index = (pd.Index(rows).get_indexer(pairs["CustomerID"]), products.get_indexer(pairs["StockCode"]))
        return csr_matrix((np.ones(len(pairs)), index), shape=(len(rows), len(products)))

    everyone = np.unique(past["CustomerID"])
    history = matrix(past, everyone)
    test_rows = np.isin(everyone, customers)
    future = matrix(later, everyone)[test_rows]
    results = {
        name: evaluate(model(history)[test_rows], history[test_rows], future)
        for name, model in {
            "Random": random_scores,
            "Most popular": popularity,
            "Matrix factors (SVD)": matrix_factors,
            "Similar products": similar_products,
        }.items()
    }
    table = pd.DataFrame(results).T
    print(f"{len(everyone)} customers and {len(products)} products in the history")
    print(table.round(3).to_string())
    table.to_csv(HERE / "results.csv", float_format="%.4f", index_label="model")


if __name__ == "__main__":
    main()
