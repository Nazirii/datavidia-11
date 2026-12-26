"""Build a labelled synthetic check set (known effects, known geometry) from the competition's pre images.

Layout mirrors the competition so the unchanged pipeline can run on it:
  data/synthetic/Fenomena/<id>/{pre,post}.jpg, sample_submission.csv, truth.csv, truth_T.npz
"""
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import pandas as pd

from common import ART, CLASSES, ROOT, pair_paths, sample_ids
from synthetic import EFFECTS, nuisance

OUT = ROOT / "data" / "synthetic"
KINDS = ["none"] + CLASSES
PER_KIND = 40


def make(job):
    cv2.setNumThreads(1)
    k, src_idx, kind, sid, lc_map = job
    rng = np.random.default_rng(k + 7)
    src = cv2.imread(str(pair_paths(sid)[0]))
    img = cv2.resize(src, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32)
    m = lc_map.astype(np.float32)
    up = lambda a: cv2.resize(a, (512, 512))
    lc = {"building": np.clip(up(m[0]) * 1.5, 0, 1), "veg": np.clip(up(m[4] + m[5]), 0, 1)}
    post = img if kind == "none" else np.clip(EFFECTS[kind](img.copy(), lc, rng), 0, 255).astype(np.float32)
    a, Ma = nuisance(img, rng, return_matrix=True)
    b, Mb = nuisance(post, rng, return_matrix=True)
    name = f"syn{k:05d}"
    d = OUT / "Fenomena" / name
    d.mkdir(parents=True, exist_ok=True)
    for fname, arr in (("pre.jpg", a), ("post.jpg", b)):
        big = cv2.resize(arr.astype(np.uint8), (1024, 1024), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(d / fname), big, [cv2.IMWRITE_JPEG_QUALITY, 90])
    S = np.diag([2.0, 2.0, 1.0])
    T = S @ Ma @ np.linalg.inv(Mb) @ np.linalg.inv(S)      # post@1024 -> pre@1024
    return name, kind, src_idx, T


if __name__ == "__main__":
    ids = sample_ids()
    maps = np.load(ART / "landcover.npz")["map_pre"]
    rng = np.random.default_rng(123)
    pick = rng.choice(len(ids), PER_KIND * len(KINDS), replace=False)
    jobs = [(k, int(i), KINDS[k % len(KINDS)], ids[i], maps[i]) for k, i in enumerate(pick)]
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "Fenomena").mkdir(parents=True)
    with Pool(16) as pool:
        res = pool.map(make, jobs)
    pd.DataFrame({"Id": [r[0] for r in res], "Phenomenon": "Earthquake"}).to_csv(OUT / "sample_submission.csv", index=False)
    pd.DataFrame({"Id": [r[0] for r in res], "kind": [r[1] for r in res], "source": [r[2] for r in res]}).to_csv(OUT / "truth.csv", index=False)
    np.savez(OUT / "truth_T.npz", T=np.stack([r[3] for r in res]))
    print("synthetic pairs:", len(res), pd.Series([r[1] for r in res]).value_counts().to_dict())
