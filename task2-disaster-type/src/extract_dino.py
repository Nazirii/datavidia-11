"""DINOv3 features for every pair.

Usage: python extract_dino.py {lvd|sat}

Outputs artifacts/dino_{tag}.npz:
  cls_pre, cls_post, mean_pre, mean_post   (N, 1024) global embeddings, averaged over 8 dihedral views
  change      (N, 48, 48) cosine distance between registered patch tokens (NaN where invalid)
  overlap     (N, 48, 48) valid-overlap fraction per patch
  match_pre   (N, 32*32) for each pre patch: best cosine similarity to ANY post patch (registration-free)
  match_post  (N, 32*32) the converse
  valid32_pre, valid32_post (N, 32*32) patch validity for the match arrays
  dmg_pre, dmg_post (N, 1024) change-weighted mean patch token (registered pairs only)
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
from landcover import clean_for_segmentation
from warp import validity_mask, warp_to_pre

MODELS = {
    "lvd": ("facebook/dinov3-vitl16-pretrain-lvd1689m", (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "sat": ("facebook/dinov3-vitl16-pretrain-sat493m", (0.430, 0.411, 0.296), (0.213, 0.156, 0.143)),
}
GSIZE, CSIZE, MSIZE = 448, 768, 512   # global / change-map / matching input sizes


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
            out[f"valid_{name}"] = validity_mask(bgr).astype(np.float32)
        return out


def dihedral(x):
    """8 orientation variants of a (1,3,H,W) tensor."""
    views = []
    for f in (False, True):
        y = x.flip(-1) if f else x
        views += [torch.rot90(y, k, (-2, -1)) for k in range(4)]
    return torch.cat(views)


class Dino:
    def __init__(self, tag, device="cuda"):
        from transformers import AutoModel

        repo, mean, std = MODELS[tag]
        self.net = AutoModel.from_pretrained(repo).to(device).eval()
        self.n_reg = self.net.config.num_register_tokens
        self.mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, x):
        """x: (B,3,H,W) in [0,1]. Returns (cls (B,D), patches (B,h,w,D))."""
        h, w = x.shape[-2] // 16, x.shape[-1] // 16
        x = (x - self.mean) / self.std
        with torch.autocast("cuda", dtype=torch.float16):
            tok = self.net(pixel_values=x).last_hidden_state
        tok = tok.float()
        return tok[:, 0], tok[:, 1 + self.n_reg:].reshape(x.shape[0], h, w, -1)


def resize(x, s):
    return F.interpolate(x, (s, s), mode="area")


def patch_valid(valid, s):
    """Fraction of valid pixels inside each 16-px patch of an s x s input."""
    v = F.interpolate(valid[None, None], (s, s), mode="area")
    return F.avg_pool2d(v, 16)[0, 0]


def main(tag, limit=None):
    ids = sample_ids()[:limit]
    n = len(ids)
    reg = np.load(ART / "registration.npz")
    assert list(reg["ids"][:n]) == ids
    model = Dino(tag)
    G, C, M = GSIZE // 16, CSIZE // 16, MSIZE // 16
    out = {k: np.zeros((n, 1024), np.float32) for k in ["cls_pre", "cls_post", "mean_pre", "mean_post"]}
    out["change"] = np.full((n, C, C), np.nan, np.float16)
    out["overlap"] = np.zeros((n, C, C), np.float16)
    for k in ["match_pre", "match_post", "valid32_pre", "valid32_post"]:
        out[k] = np.zeros((n, M * M), np.float16)
    # change-weighted descriptors: what was there (pre) and what it became (post) where things changed
    for k in ["dmg_pre", "dmg_post"]:
        out[k] = np.zeros((n, 1024), np.float32)
    loader = DataLoader(Pairs(ids), batch_size=None, num_workers=8, prefetch_factor=2)
    t0 = time.time()
    for done, item in enumerate(loader):
        i = int(item["i"])
        img = {k: torch.as_tensor(item[k]).cuda().permute(2, 0, 1)[None].float() / 255 for k in ("pre", "post")}
        valid = {k: torch.as_tensor(item[f"valid_{k}"]).cuda() for k in ("pre", "post")}
        # (1) orientation-averaged global embeddings
        views = torch.cat([dihedral(resize(img["pre"], GSIZE)), dihedral(resize(img["post"], GSIZE))])
        cls, patches = model(views)
        patches = patches.mean((1, 2))
        for j, name in enumerate(("pre", "post")):
            out[f"cls_{name}"][i] = cls[j * 8:(j + 1) * 8].mean(0).cpu().numpy()
            out[f"mean_{name}"][i] = patches[j * 8:(j + 1) * 8].mean(0).cpu().numpy()
        # (2) registration-free best-match similarity
        _, pm = model(torch.cat([resize(img["pre"], MSIZE), resize(img["post"], MSIZE)]))
        a = F.normalize(pm[0].reshape(M * M, -1), dim=-1)
        b = F.normalize(pm[1].reshape(M * M, -1), dim=-1)
        va = patch_valid(valid["pre"], MSIZE).reshape(-1)
        vb = patch_valid(valid["post"], MSIZE).reshape(-1)
        sim = a @ b.T
        out["match_pre"][i] = sim.masked_fill(vb[None, :] < 0.9, -1).amax(1).cpu().numpy()
        out["match_post"][i] = sim.masked_fill(va[:, None] < 0.9, -1).amax(0).cpu().numpy()
        out["valid32_pre"][i] = va.cpu().numpy()
        out["valid32_post"][i] = vb.cpu().numpy()
        # (3) registered patch change map
        if reg["ok"][i]:
            T = reg["T"][i]
            post_w = warp_to_pre(img["post"][0], T, CSIZE)[None]
            vw = warp_to_pre(valid["post"][None], T, CSIZE)[0]
            pre_c = resize(img["pre"], CSIZE)
            ov = patch_valid(valid["pre"], CSIZE) * F.avg_pool2d((vw > 0.99).float()[None, None], 16)[0, 0]
            _, pc = model(torch.cat([pre_c, post_w]))
            na, nb = F.normalize(pc[0], dim=-1), F.normalize(pc[1], dim=-1)
            dist = 1 - (na * nb).sum(-1)
            ok_p = ov >= 0.9
            if ok_p.sum() > 100:
                wt = (dist - dist[ok_p].median()).clamp_min(0) * ok_p
                wt = wt / wt.sum().clamp_min(1e-6)
                out["dmg_pre"][i] = (wt[..., None] * na).sum((0, 1)).cpu().numpy()
                out["dmg_post"][i] = (wt[..., None] * nb).sum((0, 1)).cpu().numpy()
            dist[~ok_p] = float("nan")
            out["change"][i] = dist.cpu().numpy()
            out["overlap"][i] = ov.cpu().numpy()
        if (done + 1) % 200 == 0:
            el = time.time() - t0
            print(f"{done + 1}/{n} elapsed={el / 60:.1f}m eta={el / (done + 1) * (n - done - 1) / 60:.1f}m", flush=True)
    name = f"dino_{tag}.npz" if limit is None else f"dino_{tag}_test.npz"
    np.savez_compressed(ART / name, ids=np.array(ids), **out)
    print("saved", ART / name, f"total {(time.time() - t0) / 60:.1f}m")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
