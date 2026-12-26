"""GPU homography warping and simple validity / cloud masks."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def warp_to_pre(post, T, out_size, mode="bilinear"):
    """Resample `post` (C,H,W; original 1024 frame, possibly downscaled) into the pre frame.

    T maps post@1024 -> pre@1024 pixel coordinates. Output is (C, out_size, out_size).
    Works for any resolution of `post` because coordinates are normalised.
    """
    device = post.device
    Tinv = torch.as_tensor(np.linalg.inv(T), dtype=torch.float32, device=device)
    c = (torch.arange(out_size, device=device, dtype=torch.float32) + 0.5) * (1024.0 / out_size) - 0.5
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    p = torch.stack([xx, yy, torch.ones_like(xx)], -1) @ Tinv.T
    q = p[..., :2] / p[..., 2:3]
    grid = (q + 0.5) / 1024.0 * 2 - 1
    return F.grid_sample(post[None].float(), grid[None], mode=mode, padding_mode="zeros", align_corners=False)[0]


def validity_mask(bgr, thr=8, erode=7):
    """1 where the pixel is real image content (not black no-data fill)."""
    m = (bgr.max(axis=2) >= thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    if erode:
        m = cv2.erode(m, np.ones((erode, erode), np.uint8))
    return m


def cloud_mask(bgr, size=256):
    """Heuristic mask of opaque cloud: very bright, nearly grey, smooth, and large blobs."""
    s = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    mx, mn = s.max(axis=2), s.min(axis=2)
    gray = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY)
    sat = (mx - mn) / np.maximum(mx, 1.0)
    mean = cv2.blur(gray, (9, 9))
    std = np.sqrt(np.maximum(cv2.blur(gray * gray, (9, 9)) - mean * mean, 0))
    cand = ((gray > 190) & (sat < 0.12) & (std < 22)).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cand)
    out = np.zeros_like(cand)
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] >= 0.004 * size * size:
            out[lab == k] = 1
    return cv2.dilate(out, np.ones((5, 5), np.uint8))
