import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from spare_mri.baseline import predict_out_of_fold
from spare_mri.evaluate import fold_auc, score_models
from spare_mri.splits import assign_folds


@pytest.fixture
def patients():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {"pcr": rng.choice(["pCR", "Non-pCR"], 203), "subtype": rng.choice(list("ABCD"), 203), "adc_change": rng.normal(15, 20, 203)},
        index=[f"p{i:03}" for i in range(203)],
    )
    df["non_pcr"] = df["pcr"].eq("Non-pCR").astype(int)
    return df.join(assign_folds(df, 5, 42))


def test_folds_are_balanced_and_do_not_depend_on_row_order(patients):
    for groups in (["pcr"], ["pcr", "subtype"]):
        counts = patients.groupby(groups + ["fold"]).size().unstack(fill_value=0)
        assert (counts.max(axis=1) - counts.min(axis=1)).max() <= 1
    pd.testing.assert_series_equal(assign_folds(patients[::-1], 5, 42), patients["fold"])


def test_a_patients_own_fold_never_affects_their_prediction(patients):
    before = predict_out_of_fold(patients, ["adc_change", "subtype"])
    test = patients["fold"].eq(0)
    changed = patients.copy()
    changed.loc[test, "non_pcr"] = 1 - changed.loc[test, "non_pcr"]
    after = predict_out_of_fold(changed, ["adc_change", "subtype"])
    pd.testing.assert_series_equal(before[test], after[test])
    assert not np.allclose(before[~test], after[~test])


def test_auc_matches_scikit_learn_with_ties(patients):
    y, fold = patients["non_pcr"].to_numpy(), patients["fold"].to_numpy()
    scores = patients["adc_change"].round(-1).to_numpy()
    expected = np.mean([roc_auc_score(y[fold == f], scores[fold == f]) for f in range(5)])
    auc, boot = fold_auc(y, fold, np.c_[scores, y], 500, 0)
    assert auc == pytest.approx([expected, 1])
    assert boot[:, 0].mean() == pytest.approx(expected, abs=0.01)
    assert (boot[:, 1] == pytest.approx(1))


def test_reference_model_has_no_gain_over_itself(patients):
    y = patients["non_pcr"].to_numpy()
    predictions = pd.DataFrame({"a": patients["adc_change"], "b": y.astype(float)})
    scores = score_models(y, patients["fold"].to_numpy(), predictions, "a", 200, 0)
    assert (scores.loc["a", ["gain", "gain_low", "gain_high"]] == 0).all()
    assert scores.loc["b", "gain_low"] > 0
    assert scores.loc["b", "brier"] == 0
