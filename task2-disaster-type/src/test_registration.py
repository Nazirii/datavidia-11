"""Quick feasibility check of SIFT registration on a random subset."""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

from common import pair_paths, sample_ids
from registration import register, warp_post


def work(sid):
    cv2.setNumThreads(1)
    pre, post = (cv2.imread(str(p)) for p in pair_paths(sid))
    t = time.time()
    r = register(pre, post)
    scale = float(np.hypot(r["M"][0, 0], r["M"][1, 0])) if r["M"] is not None else np.nan
    ang = float(np.degrees(np.arctan2(r["M"][1, 0], r["M"][0, 0]))) if r["M"] is not None else np.nan
    return sid, r["inliers"], r["matches"], r["flip"], scale, ang, time.time() - t


if __name__ == "__main__":
    ids = sample_ids()
    pick = np.random.default_rng(1).choice(len(ids), int(sys.argv[1]), replace=False)
    with Pool(24) as pool:
        res = pool.map(work, [ids[i] for i in pick])
    inl = np.array([r[1] for r in res])
    print("inliers percentiles 5/25/50/75/95:", np.percentile(inl, [5, 25, 50, 75, 95]).round(1))
    for t in (10, 15, 25, 50):
        print(f"fraction with >= {t} inliers: {(inl >= t).mean():.3f}")
    ok = [r for r in res if r[1] >= 15]
    print("flip fraction among ok:", np.mean([r[3] for r in ok]).round(3))
    sc = np.array([r[4] for r in ok]); an = np.array([r[5] for r in ok])
    print("scale percentiles:", np.percentile(sc, [1, 5, 50, 95, 99]).round(3))
    print("abs angle percentiles:", np.percentile(np.abs(an), [5, 25, 50, 75, 95]).round(1))
    print("mean seconds per pair:", np.mean([r[6] for r in res]).round(2))
