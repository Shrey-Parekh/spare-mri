"""Give every usable patient one cross-validation fold."""

import numpy as np
import pandas as pd

from spare_mri.config import load_config


def assign_folds(cohort, folds, seed):
    """Balance pCR and subtype by dealing shuffled patients out in turn, one group after another."""
    order = cohort.sort_index().sample(frac=1, random_state=seed).sort_values(["pcr", "subtype"], kind="stable")
    return pd.Series(np.arange(len(order)) % folds, order.index, name="fold").sort_index()


def main():
    cfg = load_config()
    processed = cfg["paths"]["processed"]
    cohort = pd.read_csv(processed / "cohort.csv", index_col="patient")
    if not cohort.index.is_unique or cohort[["pcr", "subtype"]].isna().any(axis=None):
        raise ValueError("cohort.csv has repeated patients or missing pCR or subtype values")

    fold = assign_folds(cohort, cfg["folds"], cfg["seed"])
    fold.to_csv(processed / "splits.csv")
    for column in ("pcr", "subtype", "site"):
        print("\n" + pd.crosstab(cohort[column], fold, margins=True).to_string())


if __name__ == "__main__":
    main()
