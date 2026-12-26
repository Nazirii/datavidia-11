"""Compute synthetic effect prototypes and per-pair similarities. Usage: run_synthetic.py {lvd|sat}"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from common import ART, CLASSES, pair_paths, sample_ids
from extract_dino import GSIZE, Dino, resize
from landcover import clean_for_segmentation
from synthetic import EFFECTS, nuisance

SIZE = 512
N_FIT, N_CHECK = 300, 100
KEYS = ["none"] + CLASSES


class Synth(Dataset):
    def __init__(self, idx, lc_maps):
        self.idx, self.maps = idx, lc_maps
        self.ids = sample_ids()

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, j):
        cv2.setNumThreads(1)
        i = int(self.idx[j])
        rng = np.random.default_rng(1000 + i)
        bgr = clean_for_segmentation(cv2.imread(str(pair_paths(self.ids[i])[0])))
        img = cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
        m = self.maps[i].astype(np.float32)          # (7, 64, 64): building, paved, water, bare, herb, tree, other
        up = lambda a: cv2.resize(a, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
        lc = {"building": np.clip(up(m[0]) * 1.5, 0, 1), "veg": np.clip(up(m[4] + m[5]), 0, 1)}
        pairs = []
        for key in KEYS:
            post = img if key == "none" else np.clip(EFFECTS[key](img.copy(), lc, rng), 0, 255)
            a, b = nuisance(img, rng), nuisance(post.astype(np.float32), rng)
            for x in (a, b):
                x = cv2.medianBlur(x.astype(np.uint8), 3)
                pairs.append(x[..., ::-1].copy())
        return np.stack(pairs)                        # (2*7, 512, 512, 3) RGB


def embed(model, batch):
    """batch (B,H,W,3) uint8 -> (cls, mean patch) averaged over 4 rotations."""
    x = torch.as_tensor(batch).cuda().permute(0, 3, 1, 2).float() / 255
    x = resize(x, GSIZE)
    views = torch.cat([torch.rot90(x, k, (-2, -1)) for k in range(4)])
    cls, pm = [], []
    for s in range(0, len(views), 24):
        c, p = model(views[s:s + 24])
        cls.append(c)
        pm.append(p.mean((1, 2)))
    cls, pm = torch.cat(cls), torch.cat(pm)
    n = len(x)
    return cls.reshape(4, n, -1).mean(0), pm.reshape(4, n, -1).mean(0)


def joint(cls, pm, sc):
    return np.concatenate([cls / sc[0], pm / sc[1]], 1)


def l2(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)


def main(tag):
    d = np.load(ART / f"dino_{tag}.npz")
    lc = np.load(ART / "landcover.npz")["map_pre"]
    model = Dino(tag)
    scale = (np.linalg.norm(d["cls_pre"], axis=1).mean(), np.linalg.norm(d["mean_pre"], axis=1).mean())
    perm = np.random.default_rng(0).permutation(len(sample_ids()))[: N_FIT + N_CHECK]
    loader = DataLoader(Synth(perm, lc), batch_size=None, num_workers=10)
    deltas = []
    for pairs in loader:
        cls, pm = embed(model, pairs)
        f = joint(cls.cpu().numpy(), pm.cpu().numpy(), scale)
        deltas.append(f[1::2] - f[0::2])             # post - pre per effect
    deltas = np.stack(deltas)                         # (N, 7, D)
    fit, chk = deltas[:N_FIT], deltas[N_FIT:]
    base = fit[:, 0].mean(0)
    protos = l2(np.stack([fit[:, k].mean(0) - base for k in range(1, 7)]))
    pred = (l2(chk[:, 1:] - base) @ protos.T).argmax(-1)            # (N_CHECK, 6)
    acc = {c: float((pred[:, k] == k).mean()) for k, c in enumerate(CLASSES)}
    print("held-out synthetic accuracy per effect:", {k: round(v, 2) for k, v in acc.items()},
          "mean", round(float(np.mean(list(acc.values()))), 3), "(chance 0.167)")
    real = joint(d["cls_post"], d["mean_post"], scale) - joint(d["cls_pre"], d["mean_pre"], scale)
    np.savez_compressed(ART / f"synth_{tag}.npz", ids=np.array(sample_ids()), protos=protos, base=base,
                        real_delta=(real - base).astype(np.float32), sim=l2(real - base) @ protos.T,
                        check_acc=np.array(list(acc.values())))
    print("saved", ART / f"synth_{tag}.npz")


if __name__ == "__main__":
    main(sys.argv[1])
