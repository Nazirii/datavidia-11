"""Radiometric / spatial change measurements relative to the *unchanged* part of the same pair.

Pre and post are colour-perturbed independently, so raw colour differences are meaningless.
Every measurement here is a difference-in-differences:
    (statistic change in CHANGED area) - (statistic change in UNCHANGED area)
where the changed/unchanged split comes from the registered DINOv3 patch distance map.

Output artifacts/pixel.npz: dark, gray, blue, texture, radial_corr, concentration, grayscale flags.
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

from common import ART, pair_paths, sample_ids
from landcover import clean_for_segmentation
from warp import cloud_mask, validity_mask

S = 512


def white_balance(bgr, mask):
    """Gray-world balance computed on valid pixels."""
    f = bgr.astype(np.float32)
    mu = f[mask].mean(0) if mask.any() else f.reshape(-1, 3).mean(0)
    f *= mu.mean() / np.maximum(mu, 1.0)
    return np.clip(f, 0, 255).astype(np.uint8)


def is_grayscale(bgr):
    d = bgr.astype(np.int16)
    return float(np.mean(np.abs(d[..., 0] - d[..., 2]))) < 3.0 and float(np.mean(np.abs(d[..., 0] - d[..., 1]))) < 3.0


def highfreq(gray):
    g = gray.astype(np.float32)
    mean = cv2.blur(g, (15, 15))
    std = np.sqrt(np.maximum(cv2.blur(g * g, (15, 15)) - mean * mean, 0))
    return np.abs(cv2.Laplacian(g, cv2.CV_32F)) / (std + 8.0)


def radial_stats(change, tau):
    """Correlation between change intensity and closeness to the change centroid (48x48 map)."""
    ok = np.isfinite(change)
    if ok.sum() < 200:
        return np.nan, np.nan
    yy, xx = np.mgrid[0:change.shape[0], 0:change.shape[1]].astype(np.float32)
    w = np.where(ok, np.maximum(np.nan_to_num(change) - tau, 0), 0)
    if w.sum() < 1e-6:
        return 0.0, 0.0
    cx, cy = (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()
    r = np.hypot(xx - cx, yy - cy)
    corr = np.corrcoef(change[ok], -r[ok])[0, 1]
    conc = 1 - ((w * r).sum() / w.sum()) / max(r[ok].mean(), 1e-6)
    return float(corr), float(conc)


def work(args):
    cv2.setNumThreads(1)
    sid, T, ok, change, tau = args
    out = dict(dark=np.nan, gray=np.nan, blue=np.nan, texture=np.nan, radial_corr=np.nan, concentration=np.nan)
    pre_raw, post_raw = (cv2.imread(str(p)) for p in pair_paths(sid))
    out["gray_pre"], out["gray_post"] = is_grayscale(pre_raw), is_grayscale(post_raw)
    if not ok or not np.isfinite(change).any():
        return out
    out["radial_corr"], out["concentration"] = radial_stats(change, tau)

    pre, post = clean_for_segmentation(pre_raw), clean_for_segmentation(post_raw)
    Sc = np.diag([S / 1024, S / 1024, 1.0])
    Ts = Sc @ T @ np.linalg.inv(Sc)
    pre_s = cv2.resize(pre, (S, S), interpolation=cv2.INTER_AREA)
    post_s = cv2.resize(post, (S, S), interpolation=cv2.INTER_AREA)
    post_w = cv2.warpPerspective(post_s, Ts, (S, S), flags=cv2.INTER_LINEAR)
    vpre = cv2.resize(validity_mask(pre_raw), (S, S), interpolation=cv2.INTER_NEAREST)
    vpost = cv2.resize(validity_mask(post_raw), (S, S), interpolation=cv2.INTER_NEAREST)
    cl_pre = cv2.resize(cloud_mask(pre_raw), (S, S), interpolation=cv2.INTER_NEAREST)
    cl_post = cv2.resize(cloud_mask(post_raw), (S, S), interpolation=cv2.INTER_NEAREST)
    vw = cv2.warpPerspective(vpost, Ts, (S, S), flags=cv2.INTER_NEAREST)
    cw = cv2.warpPerspective(cl_post, Ts, (S, S), flags=cv2.INTER_NEAREST)
    valid = (vpre > 0) & (vw > 0) & (cl_pre == 0) & (cw == 0)
    if valid.mean() < 0.1:
        return out

    cmap = cv2.resize(np.nan_to_num(change.astype(np.float32), nan=-1), (S, S), interpolation=cv2.INTER_NEAREST)
    valid &= cmap >= 0
    d = cmap[valid]
    if d.size < 5000:
        return out
    lo, hi = np.quantile(d, [0.3, 0.7])
    unch = valid & (cmap <= lo)
    chg = valid & (cmap >= max(hi, tau))
    if chg.sum() < 500:
        out.update(dark=0.0, gray=0.0, texture=0.0)
    wb_pre, wb_post = white_balance(pre_s, valid), white_balance(post_w, valid)
    L_pre = cv2.cvtColor(wb_pre, cv2.COLOR_BGR2GRAY).astype(np.float32)
    L_post = cv2.cvtColor(wb_post, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # standardise luminance by the unchanged area, so brightness/contrast jitter cancels
    def std_by(L):
        mu, sd = np.median(L[unch]), max(L[unch].std(), 8.0)
        return (L - mu) / sd
    zl_pre, zl_post = std_by(L_pre), std_by(L_post)
    hsv_pre = cv2.cvtColor(wb_pre, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv_post = cv2.cvtColor(wb_post, cv2.COLOR_BGR2HSV).astype(np.float32)
    color_ok = not (out["gray_pre"] or out["gray_post"])
    if chg.sum() >= 500:
        out["dark"] = float(-(np.median(zl_post[chg]) - np.median(zl_pre[chg])))
        hf_pre, hf_post = highfreq(L_pre), highfreq(L_post)
        ratio = lambda m: np.log((hf_post[m].mean() + 1e-3) / (hf_pre[m].mean() + 1e-3))
        out["texture"] = float(ratio(chg) - ratio(unch))
        if color_ok:
            sp, sq = hsv_pre[..., 1] / 255, hsv_post[..., 1] / 255
            out["gray"] = float((np.median(sp[chg]) - np.median(sq[chg])) - (np.median(sp[unch]) - np.median(sq[unch])))
    if color_ok:
        def blue_frac(hsv):
            h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
            return float(((h >= 100) & (h <= 128) & (s >= 120) & (v >= 70))[valid].mean())
        out["blue"] = blue_frac(hsv_post) - blue_frac(hsv_pre)
    return out


def global_tau(change, q=0.75):
    d = change[np.isfinite(change)]
    return float(np.quantile(d.astype(np.float32), q))


def main():
    ids = sample_ids()
    reg = np.load(ART / "registration.npz")
    lvd = np.load(ART / "dino_lvd.npz")["change"].astype(np.float32)
    sat = np.load(ART / "dino_sat.npz")["change"].astype(np.float32)
    # average the two change maps after scaling each to unit median, to be on a common scale
    ref = os.environ.get("ARKAV_REF")     # reuse the real data's scaling and threshold (synthetic check set)
    if ref:
        med = [np.nanmedian(np.load(Path(ref) / f"dino_{t}.npz")["change"].astype(np.float32)) for t in ("lvd", "sat")]
        change = (lvd / med[0] + sat / med[1]) / 2
        tau = float(np.load(Path(ref) / "pixel.npz")["tau"])
    else:
        change = (lvd / np.nanmedian(lvd) + sat / np.nanmedian(sat)) / 2
        tau = global_tau(change)
    args = [(sid, reg["T"][i], bool(reg["ok"][i]), change[i], tau) for i, sid in enumerate(ids)]
    with Pool(20) as pool:
        rows = pool.map(work, args, chunksize=8)
    out = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(ART / "pixel.npz", ids=np.array(ids), change=change.astype(np.float16), tau=tau, **out)
    for k, v in out.items():
        if v.dtype.kind == "f":
            print(f"{k:14s} n_valid={np.isfinite(v).sum():5d} q10/50/90 =", np.round(np.nanquantile(v, [.1, .5, .9]), 4))
        else:
            print(f"{k:14s} true={int(v.sum())}")
    print("global change tau", round(tau, 4))


if __name__ == "__main__":
    main()
