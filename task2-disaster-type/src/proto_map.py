"""Cluster -> class mapping from synthetic effect prototypes (replaces the hand-written rules).

score(cluster, class) = cosine(mean feature shift of the cluster, class prototype),
standardised per class across clusters.
"""
import numpy as np
import pandas as pd

from common import CLASSES


def l2(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)


def deltas(dino, synth):
    """Per-pair feature shift in the same space as the prototypes."""
    scale = (np.linalg.norm(dino["cls_pre"], axis=1).mean(), np.linalg.norm(dino["mean_pre"], axis=1).mean())
    joint = lambda a, b: np.concatenate([a / scale[0], b / scale[1]], 1)
    d = joint(dino["cls_post"], dino["mean_post"]) - joint(dino["cls_pre"], dino["mean_pre"])
    return d - synth["base"]


def cluster_scores(delta, lab, protos, weight=None, top=None):
    """weight: per-pair informativeness (e.g. change extent). top: keep only the most changed share."""
    rows = []
    for c in range(lab.max() + 1):
        idx = np.flatnonzero(lab == c)
        if weight is not None and top is not None and len(idx) > 4:
            order = idx[np.argsort(-weight[idx])]
            idx = order[: max(4, int(np.ceil(top * len(order))))]
        rows.append(l2(delta[idx].mean(0)) @ protos.T)
    s = pd.DataFrame(np.stack(rows), columns=CLASSES)
    return ((s - s.mean()) / s.std().replace(0, 1)).clip(-3, 3)
