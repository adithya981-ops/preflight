"""Row hashing, shared by the checks that compare whole rows."""

from __future__ import annotations

import numpy as np
import pandas as pd


def row_hashes(df: pd.DataFrame) -> np.ndarray:
    """A stable 64-bit hash per row, in column order. Nulls compare equal."""
    return pd.util.hash_pandas_object(df, index=False).to_numpy()
