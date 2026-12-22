import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


def scores(y_true, prob, threshold=0.5):
    pred = (np.asarray(prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"f1": f1_score(y_true, pred), "false_positive_rate": fp / (fp + tn),
            "false_negative_rate": fn / (fn + tp)}


def pick_threshold(y_true, prob, max_fpr=0.03):
    """Highest-F1 threshold on the validation set with FPR no greater than max_fpr."""
    best = (0.5, -1.0)
    for t in np.linspace(0.05, 0.95, 91):
        s = scores(y_true, prob, t)
        if s["false_positive_rate"] <= max_fpr and s["f1"] > best[1]:
            best = (float(t), s["f1"])
    return best[0]
