"""Pre/post co-registration robust to the competition's perturbations.

Steps: destripe + denoise -> CLAHE -> SIFT -> ratio-test matching -> RANSAC similarity
(rotation, isotropic scale, translation). Mirrored versions of `post` are tried as well,
because SIFT descriptors are not flip-invariant.
"""
import cv2
import numpy as np


def valid_mask(bgr, thr=8, erode=9):
    """Pixels that are not black no-data fill."""
    m = (bgr.max(axis=2) >= thr).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    if erode:
        m = cv2.erode(m, np.ones((erode, erode), np.uint8))
    return m


def destripe(gray):
    """Remove row-wise offsets (horizontal scan-line noise) while keeping low-frequency content."""
    g = gray.astype(np.float32)
    row_med = np.median(g, axis=1)
    trend = cv2.GaussianBlur(row_med.reshape(-1, 1).astype(np.float32), (1, 0), sigmaX=1, sigmaY=6).ravel()
    g -= (row_med - trend)[:, None]
    return np.clip(g, 0, 255).astype(np.uint8)


def prep_gray(bgr, size=1024):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if gray.shape[0] != size:
        gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    gray = destripe(gray)
    gray = cv2.medianBlur(gray, 3)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def _features(gray, mask, nfeatures):
    sift = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=0.01)
    return sift.detectAndCompute(gray, mask)


def register(pre_bgr, post_bgr, nfeatures=6000, ratio=0.8, ransac_thr=4.0):
    """Estimate the 2x3 similarity transform mapping post -> pre coordinates.

    Returns dict(M, flip, inliers, matches). `flip` means `post` must be mirrored
    left-right BEFORE applying M. M is None when estimation fails.
    """
    g_pre = prep_gray(pre_bgr)
    m_pre = valid_mask(pre_bgr)
    kp1, d1 = _features(g_pre, m_pre, nfeatures)
    best = {"M": None, "flip": False, "inliers": 0, "matches": 0}
    if d1 is None or len(kp1) < 8:
        return best
    for flip in (False, True):
        p = post_bgr[:, ::-1].copy() if flip else post_bgr
        kp2, d2 = _features(prep_gray(p), valid_mask(p), nfeatures)
        if d2 is None or len(kp2) < 8:
            continue
        matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d2, d1, k=2)
        good = [m[0] for m in matches if len(m) == 2 and m[0].distance < ratio * m[1].distance]
        if len(good) < 6:
            continue
        src = np.float32([kp2[m.queryIdx].pt for m in good])
        dst = np.float32([kp1[m.trainIdx].pt for m in good])
        M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                             ransacReprojThreshold=ransac_thr, maxIters=5000, confidence=0.999)
        if M is None:
            continue
        n = int(inl.sum())
        scale = float(np.hypot(M[0, 0], M[1, 0]))
        if n > best["inliers"] and 0.5 < scale < 2.0:
            best = {"M": M, "flip": flip, "inliers": n, "matches": len(good)}
    return best


def warp_post(post_bgr, reg, size=1024):
    """Warp `post` into the `pre` frame. Returns (warped, overlap_mask)."""
    p = post_bgr[:, ::-1].copy() if reg["flip"] else post_bgr
    warped = cv2.warpAffine(p, reg["M"], (size, size), flags=cv2.INTER_LINEAR, borderValue=0)
    mask = cv2.warpAffine(valid_mask(p), reg["M"], (size, size), flags=cv2.INTER_NEAREST, borderValue=0)
    return warped, mask
