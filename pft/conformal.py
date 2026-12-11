"""Split conformal prediction for classification (paper Section 5, Appendix B.4).

Split conformal prediction (Vovk et al., 2005; Angelopoulos & Bates, 2021) turns
any trained classifier into one that outputs a *prediction set* C(x) with the
distribution-free guarantee

    P(y in C(x)) >= 1 - alpha,

provided calibration and test cases are exchangeable. It needs only the
model's softmax probabilities on a held-out calibration set:

1. Nonconformity score of a calibration case:  s_i = 1 - p(y_i | x_i).
2. Threshold q_hat: the ceil((n+1)(1-alpha))/n empirical quantile of {s_i}.
3. Prediction set of a test case: C(x) = {c : 1 - p(c | x) <= q_hat}.

Everything here works on probability arrays, so it is independent of the
model architecture.
"""
from __future__ import annotations

import numpy as np


def nonconformity_scores(probs, labels) -> np.ndarray:
    """s_i = 1 - softmax probability of the true class."""
    probs, labels = np.asarray(probs, float), np.asarray(labels, int)
    return 1.0 - probs[np.arange(len(labels)), labels]


def calibrate(cal_scores, alpha: float) -> float:
    """Finite-sample corrected quantile q_hat of the calibration scores."""
    scores = np.asarray(cal_scores, float)
    n = len(scores)
    if n == 0:
        raise ValueError("empty calibration set")
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def prediction_sets(probs, q_hat: float) -> np.ndarray:
    """Boolean mask [n, n_classes]: class c is in C(x) iff 1 - p(c|x) <= q_hat."""
    return (1.0 - np.asarray(probs, float)) <= q_hat


def exact_coverage_level(alpha: float, n_cal: int) -> float:
    """Achievable coverage ceil((n+1)(1-alpha))/(n+1); its gap to 1-alpha is
    the unavoidable over-coverage from a finite calibration set."""
    return float(np.ceil((n_cal + 1) * (1 - alpha)) / (n_cal + 1))


def expected_calibration_error(probs, labels, n_bins: int = 15) -> float:
    """ECE of the top-1 confidence over equal-width bins (Guo et al., 2017)."""
    probs, labels = np.asarray(probs, float), np.asarray(labels, int)
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    correct = (pred == labels).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def brier_score(probs, labels) -> float:
    """Multi-class Brier score: mean over cases of ||p - onehot(y)||^2."""
    probs, labels = np.asarray(probs, float), np.asarray(labels, int)
    onehot = np.eye(probs.shape[1])[labels]
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def evaluate(cal_probs, cal_labels, test_probs, test_labels, alpha: float) -> dict:
    """Calibrate on (cal_probs, cal_labels) and score the sets on the test cases."""
    test_probs, test_labels = np.asarray(test_probs, float), np.asarray(test_labels, int)
    q_hat = calibrate(nonconformity_scores(cal_probs, cal_labels), alpha)
    sets = prediction_sets(test_probs, q_hat)
    sizes = sets.sum(axis=1)
    covered = sets[np.arange(len(test_labels)), test_labels]
    wrong = test_probs.argmax(axis=1) != test_labels
    coverage = float(covered.mean())
    return {
        "alpha": alpha,
        "target_coverage": 1 - alpha,
        "coverage": coverage,
        "coverage_gap": coverage - (1 - alpha),
        "exact_coverage_level": exact_coverage_level(alpha, len(cal_labels)),
        "avg_set_size": float(sizes.mean()),
        "singleton_rate": float((sizes == 1).mean()),
        "empty_rate": float((sizes == 0).mean()),
        # among cases whose top-1 prediction is wrong, share whose set still holds the truth
        "rescue_rate": float(covered[wrong].mean()) if wrong.any() else float("nan"),
        "q_hat": q_hat,
        "n_cal": int(len(cal_labels)),
        "n_test": int(len(test_labels)),
    }
