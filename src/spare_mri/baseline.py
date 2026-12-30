"""Logistic regression on tumour ADC change and subtype, predicting non-pCR."""

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from spare_mri.config import load_config
from spare_mri.evaluate import score_models

MODELS = {
    "subtype": ["subtype"],
    "adc_change": ["adc_change"],
    "adc_change_subtype": ["adc_change", "subtype"],
}


def load_features(processed):
    cohort = pd.read_csv(processed / "cohort.csv", index_col="patient")
    fold = pd.read_csv(processed / "splits.csv", index_col="patient")["fold"]
    adc = pd.read_csv(processed / "tumours.csv").pivot(index="patient", columns="visit", values="adc")
    df = cohort[["pcr", "subtype", "site"]].join(fold).join(100 * (adc["V1"] / adc["V0"] - 1).rename("adc_change"))
    if df.isna().any(axis=None) or not set(df["pcr"]) <= {"pCR", "Non-pCR"}:
        raise ValueError("Missing or unexpected values in the baseline inputs")
    df["non_pcr"] = df["pcr"].eq("Non-pCR").astype(int)
    return df


def make_model(columns):
    steps = []
    if "adc_change" in columns:
        steps.append((StandardScaler(), ["adc_change"]))
    if "subtype" in columns:
        steps.append((OneHotEncoder(drop="first"), ["subtype"]))
    return make_pipeline(make_column_transformer(*steps), LogisticRegression(alpha=0))


def predict_out_of_fold(df, columns):
    """Predict each patient with a model fitted on the other folds only."""
    out = pd.Series(np.nan, df.index)
    for f in df["fold"].unique():
        test = df["fold"].eq(f)
        model = make_model(columns).fit(df.loc[~test, columns], df.loc[~test, "non_pcr"])
        out[test] = model.predict_proba(df.loc[test, columns])[:, 1]
    return out


def main():
    cfg = load_config()
    df = load_features(cfg["paths"]["processed"])
    predictions = pd.DataFrame({name: predict_out_of_fold(df, columns) for name, columns in MODELS.items()})
    y = df["non_pcr"].to_numpy()
    scores = score_models(y, df["fold"].to_numpy(), predictions, "subtype", cfg["bootstrap_samples"], cfg["seed"])

    outputs = cfg["paths"]["outputs"]
    df[["fold", "non_pcr"]].join(predictions).to_csv(outputs / "baseline_predictions.csv")
    scores.to_csv(outputs / "baseline_scores.csv", index_label="model")
    print(scores.round(3).to_string())
    print(f"\nBrier score when every patient gets the average risk: {y.mean() * (1 - y.mean()):.3f}")


if __name__ == "__main__":
    main()
