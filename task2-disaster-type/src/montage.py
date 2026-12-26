"""Montage of random pre|post pairs for data-quality inspection only (no labels are recorded)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

from common import FIG, pair_paths, sample_ids


def tile(sid, size=360):
    pre, post = pair_paths(sid)
    a = cv2.resize(cv2.imread(str(pre)), (size, size), interpolation=cv2.INTER_AREA)
    b = cv2.resize(cv2.imread(str(post)), (size, size), interpolation=cv2.INTER_AREA)
    sep = np.full((size, 6, 3), 255, np.uint8)
    t = np.hstack([a, sep, b])
    cv2.putText(t, sid[:8], (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return t


def montage(ids, cols=2, size=360):
    tiles = [tile(s, size) for s in ids]
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = []
    for i in range(0, len(tiles), cols):
        sep = np.full((tiles[0].shape[0], 18, 3), 0, np.uint8)
        row = []
        for j, t in enumerate(tiles[i : i + cols]):
            row += [t] + ([sep] if j < cols - 1 else [])
        rows.append(np.hstack(row))
        rows.append(np.full((10, rows[-1].shape[1], 3), 0, np.uint8))
    return np.vstack(rows[:-1])


if __name__ == "__main__":
    seed, n, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    ids = sample_ids()
    pick = np.random.default_rng(seed).choice(len(ids), n, replace=False)
    FIG.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(Path(out)), montage([ids[i] for i in pick]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("saved", out)
