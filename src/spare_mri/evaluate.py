"""Score out-of-fold predictions. Every model is scored on the same resampled patients."""

import numpy as np
import pandas as pd


def pair_wins(y, scores):
    """For each model, 1 where a non-pCR patient scores above a pCR patient, and 0.5 for a tie."""
    diff = scores[y == 1][:, None] - scores[y == 0][None]
    return (np.sign(diff) + 1).transpose(2, 0, 1) / 2


def fold_auc(y, fold, scores, samples, seed):
    """Mean AUC over folds, and bootstrap values resampled within fold and outcome.

    Patients are compared only within a fold, because each fold has its own fitted model.
    """
    rng = np.random.default_rng(seed)
    auc, boot = [], []
    for f in np.unique(fold):
        wins = pair_wins(y[fold == f], scores[fold == f])
        _, pos, neg = wins.shape
        auc.append(wins.mean(axis=(1, 2)))
        p = rng.multinomial(pos, np.full(pos, 1 / pos), samples) / pos
        n = rng.multinomial(neg, np.full(neg, 1 / neg), samples) / neg
        boot.append(np.einsum("bp,mpn,bn->bm", p, wins, n, optimize=True))
    return np.mean(auc, axis=0), np.mean(boot, axis=0)


def score_models(y, fold, predictions, reference, samples, seed):
    """AUC, its difference from the reference model (95% intervals) and Brier score for each column."""
    p = predictions.to_numpy()
    auc, boot = fold_auc(y, fold, p, samples, seed)
    ref = predictions.columns.get_loc(reference)
    gain = boot - boot[:, [ref]]
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    gain_low, gain_high = np.percentile(gain, [2.5, 97.5], axis=0)
    return pd.DataFrame(
        {
            "auc": auc, "auc_low": low, "auc_high": high,
            "gain": auc - auc[ref], "gain_low": gain_low, "gain_high": gain_high,
            "brier": ((p - y[:, None]) ** 2).mean(axis=0),
        },
        index=predictions.columns,
    )
