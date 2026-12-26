"""Rebuild demo.csv: python datasets/make_demo.py

A synthetic dataset. `y` depends on v0 to v4 plus noise; v5 to v11 are
unrelated to it, and source holds one constant value, which costs nothing.
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(5)
n = 6000
df = pd.DataFrame(rng.normal(size=(n, 12)).round(4)).add_prefix("v")
df["y"] = (df[["v0", "v1", "v2", "v3", "v4"]].sum(axis=1) + rng.normal(size=n) > 0).astype(int)
df.insert(0, "source", "web")
df.to_csv(Path(__file__).with_name("demo.csv"), index=False, lineterminator="\n")
