"""Weak supervision: pre-registered class signatures -> cluster labels -> self-training.

The signatures are those of writeup/WRITEUP.md section 6.1 and were fixed before any clustering.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from common import CLASSES

DAMAGE = ["to_water", "to_bare", "veg_loss", "bld_loss", "chg_ext", "chg_mean", "dark", "gray", "blue", "radial"]
CONTEXT = ["veg_pre", "built_pre", "water_pre"]

# class -> list of (measurement, sign)
SIGNATURES = {
    "Fire": [("veg_loss", 1), ("dark", 1), ("to_bare", 1), ("to_water", -1)],
    "Volcano": [("chg_ext", 1), ("gray", 1), ("to_bare", 1), ("veg_pre", 1)],
    "Tsunami": [("to_water", 1), ("water_pre", 1), ("bld_loss", 1), ("chg_ext", 1)],
    "Hurricane": [("to_water", 1), ("blue", 1), ("veg_pre", 1), ("chg_ext", -1)],
    "Earthquake": [("built_pre", 1), ("to_water", -1), ("veg_loss", -1), ("chg_mean", -1)],
    "Explosion": [("built_pre", 1), ("bld_loss", 1), ("radial", 1), ("veg_pre", -1)],
}


def top_mean(v, frac=0.25):
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan
    k = max(1, int(np.ceil(frac * v.size)))
    return float(np.sort(v)[-k:].mean())


def cluster_signatures(df, lab, frac=0.25):
    rows = []
    for c in range(lab.max() + 1):
        part = df[lab == c]
        row = {"cluster": c, "n": len(part)}
        for m in DAMAGE:
            row[m] = top_mean(part[m].to_numpy(float), frac)
        for m in CONTEXT:
            row[m] = float(part[m].mean())
        rows.append(row)
    return pd.DataFrame(rows).set_index("cluster")


def class_scores(sig, signatures=SIGNATURES):
    z = (sig[DAMAGE + CONTEXT] - sig[DAMAGE + CONTEXT].mean()) / sig[DAMAGE + CONTEXT].std().replace(0, 1)
    z = z.fillna(0.0).clip(-3, 3)
    return pd.DataFrame({c: sum(s * z[m] for m, s in signatures[c]) / len(signatures[c]) for c in CLASSES},
                        index=sig.index)


def assign_clusters(scores, ensure_all=True):
    """argmax per cluster; every class gets at least one cluster (macro F1 weights all classes equally)."""
    lab = scores.idxmax(axis=1)
    if ensure_all:
        for c in CLASSES:
            if (lab == c).any():
                continue
            counts = lab.value_counts()
            movable = lab.index[lab.map(counts) >= 2]
            regret = scores.loc[movable].max(axis=1) - scores.loc[movable, c]
            lab.loc[regret.idxmin()] = c
    return lab


def cluster_probs(scores, labels, temperature=0.35):
    """Soft labels per cluster: softmax of scores, with the assigned class made dominant."""
    p = np.exp(scores[CLASSES].to_numpy() / temperature)
    p /= p.sum(1, keepdims=True)
    onehot = np.eye(len(CLASSES))[[CLASSES.index(c) for c in labels]]
    return 0.5 * p + 0.5 * onehot


def design_matrix(df, spaces, seed=42):
    """Feature matrix of the final classifier: compressed DINOv3 spaces + physical measurements."""
    blocks, fitted = [], {}
    for key, dim in (("sat_content", 48), ("sat_post", 48), ("sat_delta", 48), ("sat_dmg", 48),
                     ("lvd_content", 48), ("lvd_post", 32), ("lvd_delta", 32)):
        pca = PCA(dim, random_state=seed).fit(spaces[key])
        z = pca.transform(spaces[key])
        scale = z.std()
        blocks.append(z / scale / np.sqrt(dim) * 2)
        fitted[key] = (pca, scale)
    cols = DAMAGE + CONTEXT + ["texture", "concentration", "cloud_pre", "cloud_post", "reg_ok", "inliers"]
    m = df[cols].astype(float)
    missing = m.isna().astype(float)
    sc = StandardScaler()
    zm = np.nan_to_num(sc.fit_transform(m.fillna(m.median())), nan=0.0).clip(-5, 5)
    blocks.append(zm / np.sqrt(zm.shape[1]) * 1.5)
    blocks.append(missing[["dark", "gray", "to_water"]].to_numpy() * 0.1)
    fitted["measurements"] = (cols, sc, m.median())
    return np.hstack(blocks).astype(np.float32), fitted


def self_train(X, soft, rounds=2, C=0.5, folds=5, seed=42, keep_frac=0.85):
    """Out-of-fold logistic regression on pseudo-labels; the held-out prediction refines the label.

    Because every sample is predicted by a model that never saw its own pseudo-label,
    systematic structure in the features can overrule noisy cluster labels.
    """
    probs = soft.copy()
    models = []
    for r in range(rounds):
        y = probs.argmax(1)
        conf = probs.max(1)
        keep = conf >= np.quantile(conf, 1 - keep_frac)
        oof = np.zeros_like(probs)
        models = []
        skf = StratifiedKFold(folds, shuffle=True, random_state=seed + r)
        for tr, te in skf.split(X, y):
            tr = tr[keep[tr]]
            clf = LogisticRegression(C=C, max_iter=3000)
            clf.fit(X[tr], y[tr], sample_weight=conf[tr])
            p = np.zeros((len(te), probs.shape[1]))
            p[:, clf.classes_] = clf.predict_proba(X[te])
            oof[te] = p
            models.append(clf)
        agree = (oof.argmax(1) == y).mean()
        print(f"  self-training round {r + 1}: OOF agreement with pseudo-labels = {agree:.3f}")
        probs = 0.5 * oof + 0.5 * soft
    return probs, oof, models


def describe(sig, scores, labels):
    out = sig.copy()
    out["label"] = labels
    out["margin"] = scores.max(axis=1) - scores.apply(lambda r: r.nlargest(2).iloc[-1], axis=1)
    return out
