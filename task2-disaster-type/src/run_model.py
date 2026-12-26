"""Build a submission: group -> weak labels -> self-training.

Usage: python run_model.py NAME [--clusters 32] [--no-selftrain] [--grouping kmeans|turtle]
Writes submissions/NAME.csv, artifacts/NAME_info.csv (cluster table) and artifacts/NAME.joblib.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import numpy as np
import pandas as pd

from assign import (assign_clusters, class_scores, cluster_probs, cluster_signatures, describe, design_matrix,
                    self_train)
from common import ART, CLASSES, SUBS, sample_ids
from grouping import group, representation
from turtle_cluster import turtle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--clusters", default="32", help="one K, or a comma list that is ensembled, e.g. 24,32,40,48")
    ap.add_argument("--grouping", default="consensus", choices=["consensus", "turtle"])
    ap.add_argument("--no-selftrain", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ids = sample_ids()
    df = pd.read_csv(ART / "measurements.csv")
    assert df["Id"].tolist() == ids
    spaces = dict(np.load(ART / "spaces.npz"))
    assert list(spaces.pop("ids")) == ids

    ks = [int(k) for k in str(args.clusters).split(",")]
    cache, softs, labs, infos = {}, [], [], []
    for K in ks:
        if args.grouping == "consensus":
            lab, _ = group(spaces, K, seed=args.seed, cache=cache)
        else:
            reps = [representation(spaces, [k], dim=64) for k in ("sat_content", "lvd_content", "sat_post", "lvd_post")]
            raw = turtle(reps, K=K, steps=3000, lr_outer=3e-3, lr_inner=3e-2, gamma=3.0, seed=args.seed)
            lab = pd.factorize(raw)[0]
            print("turtle clusters used:", lab.max() + 1, "sizes:", np.sort(np.bincount(lab))[::-1])
        sig = cluster_signatures(df, lab)
        scores = class_scores(sig)
        labels = assign_clusters(scores)
        info = describe(sig, scores, labels)
        # nuisance diagnostics: clusters should not be driven by the competition's perturbations
        g = pd.DataFrame({"cluster": lab, "nz_gray": (df["grayscale_pre"].astype(float) + df["grayscale_post"].astype(float)) / 2,
                          "nz_cloud": (df["cloud_pre"] + df["cloud_post"]) / 2, "reg_frac": df["reg_ok"].astype(float)})
        info = info.join(g.groupby("cluster").mean())
        cols = ["n", "label", "margin", "nz_gray", "nz_cloud", "reg_frac"]
        print(f"--- K={K}")
        print(info[cols].sort_values("label").round(3).to_string())
        soft_k = cluster_probs(scores, labels)[lab]
        print("pairs per class:", pd.Series(np.array(CLASSES)[soft_k.argmax(1)]).value_counts().to_dict())
        softs.append(soft_k)
        labs.append(lab)
        infos.append(info.assign(K=K))
    soft = np.mean(softs, axis=0)
    lab = labs[len(labs) // 2]
    info = pd.concat(infos)
    if len(ks) > 1:
        agree = [float((s_.argmax(1) == soft.argmax(1)).mean()) for s_ in softs]
        print("agreement of each K with the ensemble:", np.round(agree, 3).tolist())

    if args.no_selftrain:
        probs, fitted, models = soft, None, None
    else:
        X, fitted = design_matrix(df, spaces, seed=args.seed)
        probs, oof, models = self_train(X, soft)

    pred = np.array(CLASSES)[probs.argmax(1)]
    SUBS.mkdir(exist_ok=True)
    pd.DataFrame({"Id": ids, "Phenomenon": pred}).to_csv(SUBS / f"{args.name}.csv", index=False)
    info.to_csv(ART / f"{args.name}_clusters.csv")
    np.savez_compressed(ART / f"{args.name}_probs.npz", ids=np.array(ids), probs=probs, soft=soft, cluster=lab)
    joblib.dump({"args": vars(args), "cluster": lab, "labels": labels, "design": fitted, "models": models},
                ART / f"{args.name}.joblib")
    print("\npredicted class counts:", pd.Series(pred).value_counts().to_dict())
    print("saved", SUBS / f"{args.name}.csv")


if __name__ == "__main__":
    main()
