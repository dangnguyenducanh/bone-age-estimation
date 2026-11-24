"""Baselines: predict the training mean bone age, and the training mean per sex. MAE in months."""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data import load_labels

RUNS = Path(__file__).resolve().parent.parent / "runs"


def mae_rows(model, df, pred):
    err = np.abs(pred - df.boneage.values)
    return [dict(model=model, split=s, group=g, n=int(m.sum()), mae_months=float(err[m].mean()))
            for s in ("val", "test")
            for g, m in (("all", df.split.values == s),
                         ("boys", (df.split.values == s) & (df.male.values == 1)),
                         ("girls", (df.split.values == s) & (df.male.values == 0)))]


if __name__ == "__main__":
    df = load_labels()
    train = df[df.split == "train"]
    rows = mae_rows("mean", df, np.full(len(df), train.boneage.mean()))
    rows += mae_rows("mean_per_sex", df, df.male.map(train.groupby("male").boneage.mean()).values)
    res = pd.DataFrame(rows).assign(run=time.strftime("%Y%m%d-%H%M%S"))
    RUNS.mkdir(exist_ok=True)
    out = RUNS / "results.csv"
    (pd.concat([pd.read_csv(out), res]) if out.exists() else res).to_csv(out, index=False)
    print(res.round(2).to_string(index=False))
