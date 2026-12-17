import numpy as np
from sklearn.metrics import f1_score


def compute_blurb_prf1(preds: np.ndarray, labels: np.ndarray, num_labels: int) -> dict[str, float]:
    tp = int(np.count_nonzero((preds == labels) & (preds != 0)))
    pred_pos = int(np.count_nonzero(preds != 0))
    act_pos = int(np.count_nonzero(labels != 0))

    precision = tp / pred_pos if pred_pos else 0.0
    recall = tp / act_pos if act_pos else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    per_class = f1_score(
        labels, preds, labels=list(range(num_labels)), average=None, zero_division=0)
    macro_f1 = float(per_class.mean()) if num_labels else 0.0
    macro_pos_f1 = float(per_class[1:].mean()) if num_labels > 1 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "macro_f1": macro_f1,
        "macro_pos_f1": macro_pos_f1}
