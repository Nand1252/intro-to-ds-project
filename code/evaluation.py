"""Metrics and conditional grouped bootstrap uncertainty."""
import numpy as np
from sklearn.metrics import (average_precision_score, precision_score, recall_score, f1_score,
                             accuracy_score, confusion_matrix, brier_score_loss)
from data_utils import SEED

def metrics(y, probability, threshold):
    y = np.asarray(y, dtype=int)
    probability = np.asarray(probability, dtype=float)
    pred = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {'ap': float(average_precision_score(y, probability)),
            'precision': float(precision_score(y, pred, zero_division=0)),
            'recall': float(recall_score(y, pred, zero_division=0)),
            'f1': float(f1_score(y, pred, zero_division=0)),
            'accuracy': float(accuracy_score(y, pred)),
            'brier': float(brier_score_loss(y, probability)),
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
            'n': len(y), 'purchases': int(y.sum()), 'prevalence': float(y.mean())}

def bootstrap(y, probabilities, thresholds, groups, primary, paired, repetitions=1000):
    """Resample entire identical-feature groups; hold fitted models/thresholds fixed.

    Intervals describe sampling uncertainty within this month, not future-month drift.
    The paired AP difference uses the same row draw for both models.
    """
    y = np.asarray(y, dtype=int)
    unique, inverse = np.unique(np.asarray(groups), return_inverse=True)
    members = [np.flatnonzero(inverse == i) for i in range(len(unique))]
    rng = np.random.default_rng(SEED)
    out = {key: {m: [] for m in ['ap', 'precision', 'recall', 'f1']} for key in probabilities}
    deltas = []
    for _ in range(repetitions):
        idx = np.concatenate([members[j] for j in rng.integers(0, len(members), size=len(members))])
        if np.unique(y[idx]).size < 2:
            continue
        for key, prob in probabilities.items():
            values = metrics(y[idx], prob[idx], thresholds[key])
            for metric in out[key]:
                out[key][metric].append(values[metric])
        deltas.append(out[paired]['ap'][-1] - out[primary]['ap'][-1])
    intervals = {key: {metric: np.quantile(vals, [.025, .975]).tolist()
                       for metric, vals in data.items()} for key, data in out.items()}
    return {'repetitions_requested': repetitions, 'valid_repetitions': len(deltas),
            'method': 'percentile bootstrap of identical-feature groups, fitted models fixed',
            'intervals': intervals, 'paired_ap_difference': {'higher_feature_model': paired,
            'primary_model': primary, 'ci95': np.quantile(deltas, [.025, .975]).tolist()}}
