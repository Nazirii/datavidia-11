"""EDA stage 1: per-image pixel statistics (no file metadata is used)."""
import hashlib
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import pandas as pd

from common import ART, pair_paths, sample_ids


def dhash(gray, size=16):
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    return "".join("1" if b else "0" for b in (small[:, 1:] > small[:, :-1]).ravel())


def stats(path, prefix):
    bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    out = {f"{prefix}_ndim": bgr.ndim, f"{prefix}_h": bgr.shape[0], f"{prefix}_w": bgr.shape[1]}
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    rgb = bgr[..., ::-1].astype(np.float32)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    black = (bgr.max(axis=2) < 8)
    white = (bgr.min(axis=2) > 247)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    out.update({
        f"{prefix}_r": r.mean(), f"{prefix}_g": g.mean(), f"{prefix}_b": b.mean(),
        f"{prefix}_std": gray.std(),
        f"{prefix}_black_frac": black.mean(), f"{prefix}_white_frac": white.mean(),
        f"{prefix}_lap_var": cv2.Laplacian(gray, cv2.CV_64F).var(),
        f"{prefix}_md5": hashlib.md5(bgr.tobytes()).hexdigest(),
        f"{prefix}_dhash": dhash(gray),
    })
    return out


def work(sid):
    pre, post = pair_paths(sid)
    row = {"Id": sid}
    row.update(stats(pre, "pre"))
    row.update(stats(post, "post"))
    return row


if __name__ == "__main__":
    ids = sample_ids()
    with Pool(24) as pool:
        rows = pool.map(work, ids, chunksize=16)
    df = pd.DataFrame(rows)
    ART.mkdir(exist_ok=True)
    df.to_csv(ART / "eda_basic.csv", index=False)
    print("rows", len(df))
    for c in ["pre_h", "pre_w", "post_h", "post_w", "pre_ndim", "post_ndim"]:
        print(c, df[c].value_counts().head(10).to_dict())
    same = ((df.pre_h == df.post_h) & (df.pre_w == df.post_w)).mean()
    print("pre/post same size fraction:", round(same, 4))
    num = df[[c for c in df.columns if c.endswith(("_r", "_g", "_b", "_std", "_black_frac", "_white_frac", "_lap_var"))]]
    print(num.describe().T.round(3).to_string())
    print("exact duplicate pre:", int(df.pre_md5.duplicated().sum()),
          "| exact duplicate post:", int(df.post_md5.duplicated().sum()),
          "| pre==post:", int((df.pre_md5 == df.post_md5).sum()),
          "| duplicate pairs:", int(df[["pre_md5", "post_md5"]].duplicated().sum()))
    print("black_frac>0.05 pre:", int((df.pre_black_frac > 0.05).sum()), "post:", int((df.post_black_frac > 0.05).sum()))
