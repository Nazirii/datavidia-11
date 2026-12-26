"""Label-free evaluation of the pipeline components on the synthetic check set (known truth).

1) Which measurements react to which effect (AUC effect-vs-none).
2) Do the pre-registered class signatures label PURE synthetic clusters correctly (best case)?
3) Registration error against the true transform.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from assign import CONTEXT, DAMAGE, assign_clusters, class_scores, cluster_signatures
from common import CLASSES, ROOT

SYN, ART = ROOT / "data" / "synthetic", ROOT / "artifacts_syn"


def main():
    truth = pd.read_csv(SYN / "truth.csv")
    df = pd.read_csv(ART / "measurements.csv")
    assert df.Id.tolist() == truth.Id.tolist()
    df["kind"] = truth["kind"]

    print("== AUC of each measurement: effect vs none (0.5 = blind, >0.7 useful, <0.3 inverted)")
    rows = {}
    none = df[df.kind == "none"]
    for c in CLASSES:
        part = df[df.kind == c]
        row = {}
        for m in DAMAGE + ["texture"]:
            v = pd.concat([none[m], part[m]])
            y = np.r_[np.zeros(len(none)), np.ones(len(part))]
            ok = np.isfinite(v.to_numpy(float))
            row[m] = roc_auc_score(y[ok], v.to_numpy(float)[ok]) if ok.sum() > 10 else np.nan
        rows[c] = row
    print(pd.DataFrame(rows).T.round(2).to_string())

    print("\n== signature mapping on pure synthetic clusters (3 clusters per effect, repeated 20x)")
    rng = np.random.default_rng(0)
    scores_all, hit = [], np.zeros((6, 6))
    for rep in range(20):
        lab = np.full(len(df), -1)
        truth_c = []
        k = 0
        for c in CLASSES:
            idx = rng.permutation(np.flatnonzero(df.kind == c))
            for chunk in np.array_split(idx, 3):
                lab[chunk] = k
                truth_c.append(c)
                k += 1
        keep = lab >= 0
        sig = cluster_signatures(df[keep].reset_index(drop=True), lab[keep])
        pred = assign_clusters(class_scores(sig))
        for t, p in zip(truth_c, pred):
            hit[CLASSES.index(t), CLASSES.index(p)] += 1
    acc = np.trace(hit) / hit.sum()
    print(f"cluster accuracy = {acc:.3f} (chance 0.167)")
    print(pd.DataFrame(hit / hit.sum(1, keepdims=True), index=CLASSES, columns=[c[:5] for c in CLASSES]).round(2).to_string())

    reg = np.load(ART / "registration.npz")
    T_true = np.load(SYN / "truth_T.npz")["T"]
    corners = np.array([[256, 256, 1], [768, 256, 1], [256, 768, 1], [768, 768, 1]], float).T
    err = []
    for i in np.flatnonzero(reg["ok"]):
        a = reg["T"][i] @ corners
        b = T_true[i] @ corners
        err.append(np.linalg.norm(a[:2] / a[2] - b[:2] / b[2], axis=0).mean())
    err = np.array(err)
    print(f"\n== registration: ok {reg['ok'].mean():.3f}; corner error px median {np.median(err):.2f}, "
          f"90th pct {np.percentile(err, 90):.2f}, share > 20px {np.mean(err > 20):.3f}")


if __name__ == "__main__":
    main()
