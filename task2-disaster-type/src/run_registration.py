"""Co-register post -> pre for every pair with ALIKED + LightGlue.

For each pair, 16 dihedral-like variants of `post` (2 mirror states x 8 rotations of 45 deg)
are matched against `pre`; the variant with the most RANSAC (MAGSAC) homography inliers wins.
Output: artifacts/registration.npz with the composite transform T (post@1024 -> pre@1024).
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from common import ART, pair_paths, sample_ids
from registration import destripe, valid_mask

S = 768          # matching resolution
NROT = 8         # rotation hypotheses (45 deg steps)
EARLY = 250      # stop trying variants once this many inliers is reached


MODE = "clahe"   # contrast normalisation: "clahe" or "eq" (global histogram equalisation)


def prep_match(bgr):
    """Grayscale, denoised, destriped, contrast-equalised image for matching."""
    p = cv2.resize(bgr, (S, S), interpolation=cv2.INTER_AREA)
    p = cv2.medianBlur(p, 3)
    g = destripe(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY))
    if MODE == "eq":
        return cv2.equalizeHist(g)
    return cv2.createCLAHE(3.0, (8, 8)).apply(g)


def rot_matrix(k):
    A = np.eye(3)
    A[:2] = cv2.getRotationMatrix2D(((S - 1) / 2, (S - 1) / 2), 360.0 * k / NROT, 1.0)
    return A


FLIP = np.array([[-1.0, 0, S - 1], [0, 1, 0], [0, 0, 1]])
VARIANTS = [(f, k) for k in (0, 2, 4, 6, 1, 3, 5, 7) for f in (False, True)]


def configure(size, nrot, mode, flips):
    """Switch matching settings (used for the retry pass on failed pairs)."""
    global S, NROT, MODE, VARIANTS, FLIP
    S, NROT, MODE = size, nrot, mode
    order = sorted(range(nrot), key=lambda k: (k % 4, k))
    VARIANTS = [(f, k) for k in order for f in ((False, True) if flips else (False,))]
    FLIP = np.array([[-1.0, 0, S - 1], [0, 1, 0], [0, 0, 1]])


class Pairs(Dataset):
    def __init__(self, ids):
        self.ids = ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        cv2.setNumThreads(1)
        sid = self.ids[i]
        pre, post = (cv2.imread(str(p)) for p in pair_paths(sid))
        gpre, gpost = prep_match(pre), prep_match(post)
        mpre = cv2.resize(valid_mask(pre), (S, S), interpolation=cv2.INTER_NEAREST)
        mpost = cv2.resize(valid_mask(post), (S, S), interpolation=cv2.INTER_NEAREST)
        variants, masks = [], []
        for flip, k in VARIANTS:
            M = rot_matrix(k) @ (FLIP if flip else np.eye(3))
            variants.append(cv2.warpAffine(gpost, M[:2], (S, S), flags=cv2.INTER_LINEAR))
            masks.append(cv2.warpAffine(mpost, M[:2], (S, S), flags=cv2.INTER_NEAREST))
        return i, gpre, mpre, np.stack(variants), np.stack(masks)


def to_tensor(grays, device):
    t = torch.from_numpy(np.asarray(grays)).to(device).float() / 255.0
    return t[:, None].repeat(1, 3, 1, 1)


def keep_valid(feat, mask_t):
    """Drop keypoints that fall on no-data pixels."""
    kp = feat.keypoints
    xy = kp.round().long()
    x = xy[:, 0].clamp(0, S - 1)
    y = xy[:, 1].clamp(0, S - 1)
    ok = mask_t[y, x] > 0
    return kp[ok], feat.descriptors[ok]


def main(ids=None, out_path=None, workers=10):
    import kornia.feature as KF

    device = "cuda"
    extractor = KF.ALIKED.from_pretrained("aliked-n16").to(device).eval()
    matcher = KF.LightGlue("aliked").to(device).eval()
    ids = sample_ids() if ids is None else ids
    loader = DataLoader(Pairs(ids), batch_size=None, num_workers=workers, prefetch_factor=2)
    n = len(ids)
    out = {
        "T": np.zeros((n, 3, 3), np.float64), "inliers": np.zeros(n, np.int32),
        "matches": np.zeros(n, np.int32), "flip": np.zeros(n, bool), "rot": np.zeros(n, np.int32),
        "scale": np.full(n, np.nan), "ok": np.zeros(n, bool),
    }
    size_t = torch.tensor([[S, S]], device=device).float()
    D = np.diag([S / 1024, S / 1024, 1.0])
    U = np.diag([1024 / S, 1024 / S, 1.0])
    t0 = time.time()
    for done, (i, gpre, mpre, variants, vmasks) in enumerate(loader):
        gpre, mpre, variants, vmasks = (x.numpy() if torch.is_tensor(x) else x for x in (gpre, mpre, variants, vmasks))
        i = int(i)
        with torch.inference_mode():
            f_pre = extractor(to_tensor(gpre[None], device))[0]
            kp0, d0 = keep_valid(f_pre, torch.from_numpy(mpre).to(device))
            best = {"inl": 0}
            for start in range(0, len(VARIANTS), 4):
                feats = extractor(to_tensor(variants[start:start + 4], device))
                for j, feat in enumerate(feats):
                    v = start + j
                    kp1, d1 = keep_valid(feat, torch.from_numpy(vmasks[v]).to(device))
                    if len(kp0) < 8 or len(kp1) < 8:
                        continue
                    data = {"image0": {"keypoints": kp1[None], "descriptors": d1[None], "image_size": size_t},
                            "image1": {"keypoints": kp0[None], "descriptors": d0[None], "image_size": size_t}}
                    m = matcher(data)["matches"][0]
                    if len(m) < 8 or len(m) <= best["inl"]:
                        continue
                    src = kp1[m[:, 0]].cpu().numpy()
                    dst = kp0[m[:, 1]].cpu().numpy()
                    H, inl = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 4.0, maxIters=10000, confidence=0.999)
                    if H is None:
                        continue
                    cnt = int(inl.sum())
                    if cnt > best["inl"]:
                        inl = inl.ravel().astype(bool)
                        best = {"inl": cnt, "H": H, "v": v, "nm": len(m), "src": src[inl], "dst": dst[inl]}
                if best["inl"] >= EARLY:
                    break
        if best["inl"] >= 8:
            flip, k = VARIANTS[best["v"]]
            A = rot_matrix(k) @ (FLIP if flip else np.eye(3))
            H = best["H"] / best["H"][2, 2]
            sim, _ = cv2.estimateAffinePartial2D(best["src"], best["dst"], method=cv2.LMEDS)
            # A homography that is far from a similarity (strong shear / perspective) is unreliable
            # with few points: fall back to the similarity fit in that case.
            lin = H[:2, :2]
            sv = np.linalg.svd(lin, compute_uv=False)
            sane = (np.linalg.det(lin) > 0 and 0.5 < sv.min() and sv.max() < 2.0 and sv.max() / sv.min() < 1.4
                    and np.abs(H[2, :2]).max() < 8e-4)
            if not sane and sim is not None:
                H = np.vstack([sim, [0, 0, 1]])
                sv = np.linalg.svd(H[:2, :2], compute_uv=False)
                sane = 0.5 < sv.min() and sv.max() < 2.0
            T = U @ H @ A @ D
            out["T"][i] = T / T[2, 2]
            out["inliers"][i], out["matches"][i] = best["inl"], best["nm"]
            out["flip"][i], out["rot"][i] = flip, k
            out["scale"][i] = float(np.sqrt(abs(np.linalg.det(H[:2, :2]))))
            out["ok"][i] = bool(sane and best["inl"] >= 20)
        if (done + 1) % 200 == 0:
            el = time.time() - t0
            print(f"{done + 1}/{n} ok={out['ok'].sum()} elapsed={el / 60:.1f}m eta={el / (done + 1) * (n - done - 1) / 60:.1f}m",
                  flush=True)
    ART.mkdir(exist_ok=True)
    np.savez(out_path or ART / "registration.npz", ids=np.array(ids), **out)
    print("saved. ok fraction:", out["ok"].mean().round(4),
          "inlier percentiles:", np.percentile(out["inliers"], [5, 25, 50, 75, 95]).round(1))


if __name__ == "__main__":
    main()
