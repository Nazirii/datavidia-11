"""Submission v2: contrastive location grouping + synthetic-prototype class mapping + self-training.

Changes from v1 are driven by label-free tests: SAT features are fragile to the perturbations
(pre->post retrieval R@1 0.13), a contrastive projection lifts retrieval to 0.68, and the hand-written
signature rules only reached 51% on synthetic pure clusters (prototype mapping: ~100% in-domain).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from assign import assign_clusters, cluster_probs, self_train
from common import ART, CLASSES, SUBS, sample_ids
from contrastive import base_features, train as train_contrastive
from grouping import coassociation, consensus, l2
from proto_map import cluster_scores, deltas

KS = (24, 32, 40, 48)


def location_embedding(lvd, sat, epochs=45, seeds=(0, 1, 2)):
    pre = np.concatenate([base_features(lvd)[0], base_features(sat)[0]], 1)
    post = np.concatenate([base_features(lvd)[1], base_features(sat)[1]], 1)
    out = []
    for seed in seeds:
        *_, (_, net, za, zb) = train_contrastive(pre, post, np.arange(len(pre)), epochs=epochs, seed=seed)
        out.append(l2((za + zb).cpu().numpy()))
    return l2(np.concatenate(out, 1))


def design(lvd, sims, seed=42):
    blocks, fitted = [], {}
    pre = l2(lvd["cls_pre"]), l2(lvd["mean_pre"])
    post = l2(lvd["cls_post"]), l2(lvd["mean_post"])
    parts = {"content": np.concatenate([pre[0] + post[0], pre[1] + post[1]], 1),
             "post": np.concatenate(post, 1),
             "delta": np.concatenate([post[0] - pre[0], post[1] - pre[1]], 1)}
    for key, dim in (("content", 64), ("post", 48), ("delta", 48)):
        pca = PCA(dim, random_state=seed).fit(parts[key])
        z = pca.transform(parts[key])
        blocks.append(z / z.std() / np.sqrt(dim) * 2)
        fitted[key] = pca
    blocks.append((sims - sims.mean(0)) / sims.std(0) / np.sqrt(sims.shape[1]))
    return np.hstack(blocks).astype(np.float32), fitted


def main(name="sub_v2"):
    ids = sample_ids()
    lvd, sat = np.load(ART / "dino_lvd.npz"), np.load(ART / "dino_sat.npz")
    syn = np.load(ART / "synth_lvd.npz")
    meas = pd.read_csv(ART / "measurements.csv")
    assert list(lvd["ids"]) == ids and meas.Id.tolist() == ids
    emb = location_embedding(lvd, sat)
    x = l2(PCA(64, random_state=42).fit_transform(emb))
    co, runs = coassociation(x, ks=KS)
    d = deltas(lvd, syn)
    sims = l2(d) @ syn["protos"].T

    softs, infos, labs = [], [], []
    for K in KS:
        lab = consensus(co, K)
        scores = cluster_scores(d, lab, syn["protos"])
        labels = assign_clusters(scores)
        margin = scores.max(axis=1) - scores.apply(lambda r: r.nlargest(2).iloc[-1], axis=1)
        info = pd.DataFrame({"n": np.bincount(lab), "label": labels, "margin": margin.round(2),
                             "chg_ext": meas.groupby(lab)["chg_ext"].mean().round(2), "K": K})
        softs.append(cluster_probs(scores, labels)[lab])
        labs.append(lab)
        infos.append(info)
        print(f"K={K}: sizes {np.bincount(lab).min()}..{np.bincount(lab).max()} | pairs per class:",
              pd.Series(np.array(CLASSES)[softs[-1].argmax(1)]).value_counts().to_dict())
    soft = np.mean(softs, axis=0)
    print("agreement of each K with the ensemble:",
          [round(float((s.argmax(1) == soft.argmax(1)).mean()), 3) for s in softs])

    X, fitted = design(lvd, sims)
    probs, oof, models = self_train(X, soft)
    pred = np.array(CLASSES)[probs.argmax(1)]
    SUBS.mkdir(exist_ok=True)
    pd.DataFrame({"Id": ids, "Phenomenon": pred}).to_csv(SUBS / f"{name}.csv", index=False)
    pd.concat(infos).to_csv(ART / f"{name}_clusters.csv")
    np.savez_compressed(ART / f"{name}_probs.npz", ids=np.array(ids), probs=probs, soft=soft,
                        cluster=labs[1], embedding=emb.astype(np.float16))
    joblib.dump({"design": fitted, "models": models, "protos": syn["protos"], "base": syn["base"]},
                ART / f"{name}.joblib")
    v1 = SUBS / "sub_v1.csv"
    if v1.exists():
        a = pd.read_csv(v1)
        print("agreement with v1:", round(float((a.Phenomenon.to_numpy() == pred).mean()), 3))
    print("predicted class counts:", pd.Series(pred).value_counts().to_dict())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sub_v2")
