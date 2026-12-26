"""Deep self-training on the RTX 5080: Siamese DINOv3 fine-tuned on weak (pseudo) labels.

- backbone: DINOv3 (public weights), last `unfreeze` blocks trained, the rest frozen
- input: pre and post pushed through the shared backbone; head on [pre, post, post - pre]
- augmentation mimics the competition perturbations, applied independently to pre and post (GPU)
- labels: soft pseudo-labels from the weak-supervision stage (never manual labels)
- out-of-fold prediction: every pair is predicted by a model that did not train on it
Usage: python finetune.py PROBS_NPZ NAME [--model facebook/dinov3-vitb16-pretrain-lvd1689m] [--epochs 6]
"""
import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset

from common import ART, CLASSES, SUBS, pair_paths, sample_ids
from landcover import clean_for_segmentation

CACHE_SIZE = 576


def build_cache(ids):
    """Cleaned, downscaled uint8 images (N, 2, S, S, 3) cached once on disk."""
    path = ART / f"imgcache_{CACHE_SIZE}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    from multiprocessing import Pool
    tmp = path.with_suffix(".tmp.npy")
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(ids), 2, CACHE_SIZE, CACHE_SIZE, 3))
    with Pool(24) as pool:
        for i, pair in enumerate(pool.imap(_load_pair, ids, chunksize=8)):
            arr[i] = pair
    arr.flush()
    tmp.rename(path)
    return np.load(path, mmap_mode="r")


def _load_pair(sid):
    cv2.setNumThreads(1)
    out = []
    for p in pair_paths(sid):
        img = clean_for_segmentation(cv2.imread(str(p)))
        out.append(cv2.resize(img, (CACHE_SIZE, CACHE_SIZE), interpolation=cv2.INTER_AREA)[..., ::-1])
    return np.stack(out)


class Pairs(Dataset):
    def __init__(self, cache, idx, targets=None, weights=None):
        self.cache, self.idx, self.targets, self.weights = cache, idx, targets, weights

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, j):
        i = self.idx[j]
        x = torch.from_numpy(np.array(self.cache[i]))          # (2, S, S, 3)
        if self.targets is None:
            return x, i
        return x, torch.from_numpy(self.targets[i]).float(), float(self.weights[i])


def gpu_augment(x, size, train):
    """x: (B, 3, S, S) float in [0,1]. Geometry + colour + noise like the competition perturbations."""
    b, dev = x.shape[0], x.device
    if not train:
        return F.interpolate(x, (size, size), mode="bilinear", align_corners=False)
    ang = torch.rand(b, device=dev) * 2 * math.pi
    sc = torch.exp((torch.rand(b, device=dev) - 0.5) * 0.5)        # zoom 0.78 .. 1.28
    tx, ty = (torch.rand(2, b, device=dev) - 0.5) * 0.3
    cos, sin = torch.cos(ang) * sc, torch.sin(ang) * sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, (b, 3, size, size), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    valid = (x.sum(1, keepdim=True) > 0.02).float()
    r = lambda lo, hi, n=1: torch.rand(b, n, 1, 1, device=dev) * (hi - lo) + lo
    x = x * r(0.7, 1.3) * r(0.85, 1.15, 3)                           # brightness + colour cast
    mean = x.mean((2, 3), keepdim=True)
    x = (x - mean) * r(0.7, 1.3) + mean                               # contrast
    gray = x.mean(1, keepdim=True)
    x = gray + (x - gray) * r(0.5, 1.5)                               # saturation
    x = torch.where(torch.rand(b, 1, 1, 1, device=dev) < 0.1, gray.expand_as(x), x)
    x = x.clamp(0, 1) ** r(0.8, 1.25)                                 # gamma
    stripes = torch.randn(b, 1, size, 1, device=dev) * 0.04 * (torch.rand(b, 1, 1, 1, device=dev) < 0.3)
    x = x + stripes + torch.randn_like(x) * r(0.0, 0.03)
    # synthetic cloud blobs
    low = torch.rand(b, 1, 6, 6, device=dev)
    cloud = F.interpolate(low, (size, size), mode="bicubic", align_corners=False)
    amount = (torch.rand(b, 1, 1, 1, device=dev) < 0.2).float()
    alpha = ((cloud - 0.7) * 5).clamp(0, 1) * amount
    x = x * (1 - alpha) + 0.92 * alpha
    return (x * valid).clamp(0, 1)


class Siamese(torch.nn.Module):
    def __init__(self, repo, unfreeze, n_classes=6):
        super().__init__()
        from transformers import AutoModel

        self.backbone = AutoModel.from_pretrained(repo)
        cfg = self.backbone.config
        dim = cfg.hidden_size
        self.n_reg = getattr(cfg, "num_register_tokens", 0)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        layers = self.backbone.layer if hasattr(self.backbone, "layer") else self.backbone.model.layer
        for blk in layers[-unfreeze:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        for p in self.backbone.norm.parameters():
            p.requires_grad_(True)
        self.head = torch.nn.Sequential(torch.nn.LayerNorm(6 * dim), torch.nn.Dropout(0.3),
                                        torch.nn.Linear(6 * dim, 512), torch.nn.GELU(), torch.nn.Dropout(0.3),
                                        torch.nn.Linear(512, n_classes))

    def embed(self, x):
        tok = self.backbone(pixel_values=x).last_hidden_state
        return torch.cat([tok[:, 0], tok[:, 1 + self.n_reg:].mean(1)], 1)

    def forward(self, pre, post):
        b = pre.shape[0]
        z = self.embed(torch.cat([pre, post]))
        a, c = z[:b], z[b:]
        return self.head(torch.cat([a, c, c - a], 1))


def prepare(x, size, train, mean, std):
    """x: (B,2,S,S,3) uint8 -> two normalised (B,3,size,size) tensors."""
    x = x.cuda(non_blocking=True).permute(0, 1, 4, 2, 3).float() / 255
    out = []
    for k in range(2):
        v = gpu_augment(x[:, k], size, train)
        out.append((v - mean) / std)
    return out


@torch.inference_mode()
def predict(model, loader, size, mean, std, n_classes=6):
    model.eval()
    probs, order = [], []
    for x, i in loader:
        pre, post = prepare(x, size, False, mean, std)
        acc = 0
        for k, flip in ((0, False), (1, False), (2, False), (3, False), (0, True), (2, True)):
            a, b = torch.rot90(pre, k, (-2, -1)), torch.rot90(post, k, (-2, -1))
            if flip:
                a, b = a.flip(-1), b.flip(-1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                acc = acc + model(a, b).float().softmax(1)
        probs.append((acc / 6).cpu().numpy())
        order.append(i.numpy())
    order = np.concatenate(order)
    out = np.zeros((len(order), n_classes), np.float32)
    out[np.argsort(np.argsort(order))] = np.concatenate(probs)
    return out, np.sort(order)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probs")
    ap.add_argument("name")
    ap.add_argument("--model", default="facebook/dinov3-vitb16-pretrain-lvd1689m")
    ap.add_argument("--unfreeze", type=int, default=4)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--blend", type=float, default=0.5, help="weight of the network vs the input soft labels")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    ids = sample_ids()
    src = np.load(args.probs)
    assert list(src["ids"]) == ids
    soft = src["probs"].astype(np.float32)
    soft /= soft.sum(1, keepdims=True)
    y = soft.argmax(1)
    conf = soft.max(1)
    freq = np.bincount(y, minlength=len(CLASSES)).astype(np.float32)
    weights = conf * np.sqrt(len(y) / (len(CLASSES) * np.maximum(freq, 1)))[y]   # mild class balancing
    targets = 0.7 * np.eye(len(CLASSES), dtype=np.float32)[y] + 0.3 * soft
    cache = build_cache(ids)
    mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1).cuda()
    std = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1).cuda()
    oof = np.zeros_like(soft)
    skf = StratifiedKFold(args.folds, shuffle=True, random_state=args.seed)
    ckpts = []
    for fold, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y)):
        t0 = time.time()
        model = Siamese(args.model, args.unfreeze).cuda()
        params = [{"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": 2e-5},
                  {"params": model.head.parameters(), "lr": 6e-4}]
        opt = torch.optim.AdamW(params, weight_decay=0.05)
        loader = DataLoader(Pairs(cache, tr, targets, weights), batch_size=args.batch, shuffle=True,
                            num_workers=8, drop_last=True, pin_memory=True, persistent_workers=True)
        steps = len(loader) * args.epochs
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-5, 6e-4], total_steps=steps, pct_start=0.15)
        for ep in range(args.epochs):
            model.train()
            tot, agree, n = 0.0, 0, 0
            for x, t, w in loader:
                pre, post = prepare(x, args.size, True, mean, std)
                t, w = t.cuda(), w.float().cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(pre, post)
                loss = (-(t * F.log_softmax(logits.float(), 1)).sum(1) * w).sum() / w.sum()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
                sched.step()
                tot += loss.item() * len(w)
                agree += (logits.argmax(1) == t.argmax(1)).sum().item()
                n += len(w)
            print(f"fold {fold} epoch {ep + 1}/{args.epochs} loss={tot / n:.3f} agree={agree / n:.3f} "
                  f"({(time.time() - t0) / 60:.1f}m)", flush=True)
        te_loader = DataLoader(Pairs(cache, te), batch_size=args.batch, num_workers=8)
        p, order = predict(model, te_loader, args.size, mean, std)
        oof[order] = p
        print(f"fold {fold}: held-out agreement with pseudo-labels = {(p.argmax(1) == y[order]).mean():.3f}")
        ck = ART / f"{args.name}_fold{fold}.pt"
        torch.save({"state_dict": {k: v for k, v in model.state_dict().items()}, "args": vars(args)}, ck)
        ckpts.append(str(ck))
        del model, opt
        torch.cuda.empty_cache()
    final = args.blend * oof + (1 - args.blend) * soft
    pred = np.array(CLASSES)[final.argmax(1)]
    import pandas as pd
    SUBS.mkdir(exist_ok=True)
    pd.DataFrame({"Id": ids, "Phenomenon": pred}).to_csv(SUBS / f"{args.name}.csv", index=False)
    np.savez_compressed(ART / f"{args.name}_probs.npz", ids=np.array(ids), probs=final, oof=oof, soft=soft)
    print("class counts:", pd.Series(pred).value_counts().to_dict(), "| checkpoints:", ckpts)


if __name__ == "__main__":
    main()
