"""Land-cover composition and transitions for every pair (FLAIR-HUB + LoveDA SegFormer).

Outputs artifacts/landcover.npz:
  comp_{pre,post}_{flair,love}  (N, 7) class-group fractions over valid, cloud-free pixels
  trans                          (N, 7, 7) joint pre->post fractions on the registered overlap
  map_pre, map_post              (N, 7, 64, 64) ensemble probability maps (post warped into pre frame)
  overlap                        (N, 64, 64) fraction of valid overlapping, cloud-free pixels
  cloud_{pre,post}, valid_{pre,post}, overlap_frac
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from common import ART, pair_paths, sample_ids
from landcover import GROUP_NAMES, LandCover, LoveDA, clean_for_segmentation
from warp import cloud_mask, validity_mask, warp_to_pre

G = len(GROUP_NAMES)
P = 256   # working resolution for composition / transitions
LOW = 64  # stored map resolution


class Pairs(Dataset):
    def __init__(self, ids):
        self.ids = ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        cv2.setNumThreads(1)
        sid = self.ids[i]
        out = {"i": i}
        for name, p in zip(("pre", "post"), pair_paths(sid)):
            bgr = cv2.imread(str(p))
            out[name] = clean_for_segmentation(bgr)[..., ::-1].copy()
            v = cv2.resize(validity_mask(bgr), (P, P), interpolation=cv2.INTER_NEAREST)
            c = cloud_mask(bgr, P)
            out[f"valid_{name}"] = v.astype(np.float32)
            out[f"cloud_{name}"] = c.astype(np.float32)
        return out


def composition(prob, weight):
    return (prob * weight).sum((1, 2)) / weight.sum().clamp_min(1.0)


def main(limit=None):
    ids = sample_ids()[:limit]
    n = len(ids)
    reg = np.load(ART / "registration.npz")
    assert list(reg["ids"][:n]) == ids
    flair = LandCover()
    love = LoveDA()
    out = {k: np.zeros((n, G), np.float32) for k in
           ["comp_pre_flair", "comp_post_flair", "comp_pre_love", "comp_post_love"]}
    out["trans"] = np.full((n, G, G), np.nan, np.float32)
    out["map_pre"] = np.zeros((n, G, LOW, LOW), np.float16)
    out["map_post"] = np.zeros((n, G, LOW, LOW), np.float16)
    out["overlap"] = np.zeros((n, LOW, LOW), np.float16)
    for k in ["cloud_pre", "cloud_post", "valid_pre", "valid_post", "overlap_frac"]:
        out[k] = np.zeros(n, np.float32)
    loader = DataLoader(Pairs(ids), batch_size=None, num_workers=12, prefetch_factor=2)
    t0 = time.time()
    for done, item in enumerate(loader):
        i = int(item["i"])
        probs = {}
        for name in ("pre", "post"):
            rgb = torch.as_tensor(item[name]).cuda()
            pf = flair.group_probs(rgb, scale=0.75, norm="match")
            pl = love.group_probs(rgb, size=1024, norm="match")
            probs[name] = {"flair": F.interpolate(pf[None], (P, P), mode="area")[0],
                           "love": F.interpolate(pl[None], (P, P), mode="area")[0]}
        valid = {k: torch.as_tensor(item[f"valid_{k}"]).cuda() for k in ("pre", "post")}
        cloud = {k: torch.as_tensor(item[f"cloud_{k}"]).cuda() for k in ("pre", "post")}
        for name in ("pre", "post"):
            w = valid[name] * (1 - cloud[name])
            for m in ("flair", "love"):
                out[f"comp_{name}_{m}"][i] = composition(probs[name][m], w).cpu().numpy()
            out[f"cloud_{name}"][i] = float((cloud[name] * valid[name]).sum() / valid[name].sum().clamp_min(1))
            out[f"valid_{name}"][i] = float(valid[name].mean())
        mean_pre = (probs["pre"]["flair"] + probs["pre"]["love"]) / 2
        mean_post = (probs["post"]["flair"] + probs["post"]["love"]) / 2
        w_pre = valid["pre"] * (1 - cloud["pre"])
        out["map_pre"][i] = F.interpolate((mean_pre * w_pre)[None], (LOW, LOW), mode="area")[0].cpu().numpy()
        if reg["ok"][i]:
            T = reg["T"][i]
            wp = warp_to_pre(mean_post, T, P)
            wv = warp_to_pre((valid["post"] * (1 - cloud["post"]))[None], T, P)[0]
            ov = w_pre * (wv > 0.99).float()
            area = ov.sum()
            out["overlap_frac"][i] = float(area / valid["pre"].sum().clamp_min(1))
            if area > 0.05 * P * P:
                trans = torch.einsum("ahw,bhw,hw->ab", mean_pre, wp, ov) / area
                out["trans"][i] = trans.cpu().numpy()
            out["map_post"][i] = F.interpolate((wp * ov)[None], (LOW, LOW), mode="area")[0].cpu().numpy()
            out["overlap"][i] = F.interpolate(ov[None, None], (LOW, LOW), mode="area")[0, 0].cpu().numpy()
        if (done + 1) % 300 == 0:
            el = time.time() - t0
            print(f"{done + 1}/{n} elapsed={el / 60:.1f}m eta={el / (done + 1) * (n - done - 1) / 60:.1f}m", flush=True)
    name = "landcover.npz" if limit is None else "landcover_test.npz"
    np.savez_compressed(ART / name, ids=np.array(ids), groups=np.array(GROUP_NAMES), **out)
    print("saved", ART / name, f"total {(time.time() - t0) / 60:.1f}m")
    for m in ("flair", "love"):
        print(m, "mean pre composition:", dict(zip(GROUP_NAMES, out[f"comp_pre_{m}"].mean(0).round(3).tolist())))
        print(m, "mean post composition:", dict(zip(GROUP_NAMES, out[f"comp_post_{m}"].mean(0).round(3).tolist())))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
