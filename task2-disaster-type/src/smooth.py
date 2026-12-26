"""Location-consistency smoothing of a base prediction.

Pairs from one disaster share one site, so a noisy per-pair classifier becomes more reliable when its
votes are pooled over pairs that the (self-supervised, held-out-verified) location embedding places together.
Usage: python smooth.py BASE.csv OUT_NAME [--self-weight 0.3] [--balance 0.25]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from common import ART, CLASSES, SUBS, sample_ids
from grouping import l2

KS = (40, 60, 80, 120)
SEEDS = range(5)


def location_runs():
    emb = np.load(ART / "sub_v2_probs.npz")["embedding"].astype(np.float32)   # contrastive location embedding
    x = l2(PCA(64, random_state=42).fit_transform(emb))
    return [KMeans(k, n_init=4, random_state=s).fit_predict(x) for k in KS for s in SEEDS]


def smooth(base_onehot, runs, self_weight=0.3, balance=0.25):
    """Average, over many clusterings, of the label distribution of each pair's cluster (self excluded)."""
    n, c = base_onehot.shape
    acc = np.zeros((n, c))
    for lab in runs:
        k = lab.max() + 1
        tot = np.zeros((k, c))
        np.add.at(tot, lab, base_onehot)
        size = np.bincount(lab, minlength=k)
        others = tot[lab] - base_onehot
        acc += others / np.maximum(size[lab] - 1, 1)[:, None]
    neigh = acc / len(runs)
    probs = (1 - self_weight) * neigh + self_weight * base_onehot
    # mild correction so rare classes are not swallowed by the majority (the metric is macro F1)
    prior = base_onehot.mean(0)
    scores = probs / np.maximum(prior, 1e-3) ** balance
    return scores / scores.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("name")
    ap.add_argument("--self-weight", type=float, default=0.3)
    ap.add_argument("--balance", type=float, default=0.25)
    args = ap.parse_args()
    ids = sample_ids()
    base = pd.read_csv(args.base).set_index("Id").loc[ids].Phenomenon.to_numpy()
    onehot = np.eye(len(CLASSES))[[CLASSES.index(v) for v in base]]
    probs = smooth(onehot, location_runs(), args.self_weight, args.balance)
    pred = np.array(CLASSES)[probs.argmax(1)]
    SUBS.mkdir(exist_ok=True)
    pd.DataFrame({"Id": ids, "Phenomenon": pred}).to_csv(SUBS / f"{args.name}.csv", index=False)
    print(f"changed {np.mean(pred != base):.3f} of labels; before {pd.Series(base).value_counts().to_dict()}")
    print(f"after  {pd.Series(pred).value_counts().to_dict()}")


if __name__ == "__main__":
    main()
