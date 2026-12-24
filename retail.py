"""Load the UCI Online Retail dataset. Shared by two of the cases."""

from pathlib import Path

import pandas as pd

PATH = Path(__file__).parent / "data/online_retail.csv"
NOT_PRODUCTS = {"POST", "DOT", "M", "D", "C2", "S", "PADS", "CRUK", "B", "AMAZONFEE", "BANK CHARGES"}


def load() -> pd.DataFrame:
    """Purchases by known customers, without returns, postage and manual entries."""
    data = pd.read_csv(PATH, encoding="latin1", dtype={"InvoiceNo": str, "StockCode": str})
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], format="mixed")
    data = data.dropna(subset=["CustomerID"]).drop_duplicates()
    data = data[(data["Quantity"] > 0) & (data["UnitPrice"] > 0) & ~data["StockCode"].isin(NOT_PRODUCTS)]
    data["CustomerID"] = data["CustomerID"].astype(int)
    data["Revenue"] = data["Quantity"] * data["UnitPrice"]
    return data
