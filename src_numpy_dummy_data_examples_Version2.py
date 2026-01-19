import numpy as np
import pandas as pd
from typing import Any

def generate_numpy_data(n: int = 5, seed: int | None = None) -> np.ndarray:
    """
    Generate a structured NumPy array with fields:
      - id: int32
      - value: float64
      - category: fixed-length unicode string
      - date: datetime64[D]

    The values are pseudo-random but deterministic if `seed` is provided.
    """
    rng = np.random.default_rng(seed)
    ids = np.arange(1, n + 1, dtype=np.int32)
    values = rng.normal(loc=10.0, scale=2.0, size=n)
    categories = rng.choice(["A", "B", "C"], size=n)
    dates = (np.datetime64("2026-01-01") + np.arange(n)).astype("datetime64[D]")

    dtype = [
        ("id", "i4"),
        ("value", "f8"),
        ("category", "U1"),
        ("date", "datetime64[D]"),
    ]

    arr = np.empty(n, dtype=dtype)
    arr["id"] = ids
    arr["value"] = values
    arr["category"] = categories
    arr["date"] = dates
    return arr

def generate_pandas_data(n: int = 5, seed: int | None = None) -> pd.DataFrame:
    """
    Generate an equivalent Pandas DataFrame with the same columns and values
    as generate_numpy_data for the same `n` and `seed`.
    """
    arr = generate_numpy_data(n=n, seed=seed)
    df = pd.DataFrame(
        {
            "id": arr["id"].astype("int32"),
            "value": arr["value"].astype("float64"),
            "category": arr["category"].astype("string"),
            "date": pd.to_datetime(arr["date"].astype("datetime64[ns]")),
        }
    )
    return df

def numpy_to_pandas(arr: np.ndarray) -> pd.DataFrame:
    """
    Convert a structured NumPy array (matching the dtype used above) to a DataFrame.
    """
    return pd.DataFrame(
        {
            "id": arr["id"].astype("int32"),
            "value": arr["value"].astype("float64"),
            "category": arr["category"].astype("string"),
            "date": pd.to_datetime(arr["date"].astype("datetime64[ns]")),
        }
    )

def pandas_to_numpy(df: pd.DataFrame) -> np.ndarray:
    """
    Convert a DataFrame (with columns id, value, category, date) to a structured array
    with the same dtype used in generate_numpy_data.
    """
    n = len(df)
    dtype = [
        ("id", "i4"),
        ("value", "f8"),
        ("category", "U{}".format(max(1, df["category"].astype(str).str.len().max()))),
        ("date", "datetime64[D]"),
    ]
    arr = np.empty(n, dtype=dtype)
    arr["id"] = df["id"].to_numpy().astype("int32")
    arr["value"] = df["value"].to_numpy().astype("float64")
    # Ensure categories are plain numpy (unicode) strings of appropriate length
    arr["category"] = df["category"].astype(str).to_numpy()
    # Convert pandas datetime64[ns] to datetime64[D]
    arr["date"] = df["date"].to_numpy().astype("datetime64[D]")
    return arr