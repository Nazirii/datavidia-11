"""Procedural disaster effects -> DINOv3 "effect directions" (synthetic image prototypes).

A second, independent source of class evidence that needs no external labels and no generative AI:
generic effects derived from the organisers' class descriptions are painted onto the competition's
own pre images; the mean feature shift of each effect (minus the shift caused by augmentation only)
is a class prototype. A cluster's observed shift is compared to these prototypes.
"""
import cv2
import numpy as np

RNG_NOISE = 6.0


def fractal_noise(size, rng, octaves=(8, 16, 64, 256), weights=(1.0, 0.7, 0.5, 0.3)):
    acc = np.zeros((size, size), np.float32)
    for o, w in zip(octaves, weights):
        small = rng.random((o, o)).astype(np.float32)
        acc += w * cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)
    acc -= acc.min()
    return acc / max(acc.max(), 1e-6)


def blob_mask(size, rng, coverage, soft=9, scale=(4, 8, 24)):
    n = fractal_noise(size, rng, octaves=scale, weights=(1.0, 0.6, 0.3))
    m = (n > np.quantile(n, 1 - coverage)).astype(np.float32)
    return cv2.GaussianBlur(m, (0, 0), soft)


def speckle_polys(img, rng, mask, n, size_px, palette):
    """Many small random polygons (rubble / debris) drawn where mask > 0.5."""
    ys, xs = np.nonzero(mask > 0.5)
    if len(ys) == 0:
        return img
    idx = rng.integers(0, len(ys), n)
    for y, x in zip(ys[idx], xs[idx]):
        k = rng.integers(3, 6)
        pts = np.stack([x + rng.integers(-size_px, size_px + 1, k), y + rng.integers(-size_px, size_px + 1, k)], 1)
        color = palette[rng.integers(len(palette))] + rng.normal(0, 12, 3)
        cv2.fillPoly(img, [cv2.convexHull(pts.astype(np.int32))], np.clip(color, 0, 255).tolist())
    return img


def blend(img, layer, alpha):
    a = alpha[..., None] if alpha.ndim == 2 else alpha
    return img * (1 - a) + layer * a


def textured(color, size, rng, contrast=35):
    n = fractal_noise(size, rng, octaves=(16, 64, 256), weights=(0.6, 0.8, 1.0))
    return np.clip(np.array(color, np.float32)[None, None] + (n - 0.5)[..., None] * contrast * 2, 0, 255)


# --- effects (all images BGR float32) -------------------------------------------------------------
def eff_fire(img, lc, rng):
    s = img.shape[0]
    burn = blob_mask(s, rng, rng.uniform(0.35, 0.75))
    veg = np.clip(lc["veg"] + 0.35, 0, 1)
    dark = img.mean(2, keepdims=True) * 0.25 + textured((25, 30, 40), s, rng, 22) * 0.75
    out = blend(img, dark, burn * veg * 0.92)
    ash = textured((150, 150, 155), s, rng, 45)
    out = blend(out, ash, burn * lc["building"] * 0.85)
    return out


def eff_volcano(img, lc, rng):
    s = img.shape[0]
    cover = blob_mask(s, rng, rng.uniform(0.5, 0.95), soft=6, scale=(3, 6, 16))
    base = (90, 92, 95) if rng.random() < 0.6 else (40, 40, 42)      # ash grey or dark lava
    layer = textured(base, s, rng, 28)
    return blend(img, layer, cover * 0.93)


def eff_tsunami(img, lc, rng):
    s = img.shape[0]
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32) / s
    ang = rng.uniform(0, 2 * np.pi)
    ramp = (xx - 0.5) * np.cos(ang) + (yy - 0.5) * np.sin(ang) + (fractal_noise(s, rng) - 0.5) * 0.45
    thr = np.quantile(ramp, 1 - rng.uniform(0.35, 0.65))
    water_zone = cv2.GaussianBlur((ramp > thr).astype(np.float32), (0, 0), 3)
    deep = cv2.GaussianBlur((ramp > thr + 0.15).astype(np.float32), (0, 0), 6)
    mud = textured((80, 110, 135), s, rng, 22)
    water = textured((70, 75, 55), s, rng, 8)
    out = blend(img, mud, water_zone * 0.88)
    out = blend(out, water, deep * 0.9)
    edge = ((ramp > thr - 0.08) & (ramp <= thr + 0.12)).astype(np.float32)
    pal = np.array([(200, 200, 200), (90, 90, 120), (60, 80, 100), (170, 150, 130)], np.float32)
    return speckle_polys(out.copy(), rng, edge, int(rng.integers(500, 1400)), 3, pal)


def eff_hurricane(img, lc, rng):
    s = img.shape[0]
    out = img.copy()
    ys, xs = np.nonzero(lc["building"] > 0.4)
    if len(ys):
        for i in rng.integers(0, len(ys), int(rng.integers(5, 40))):
            w, h = rng.integers(5, 14, 2)
            color = (190, 110, 40) if rng.random() < 0.7 else (200, 200, 200)   # blue tarp / exposed roof
            box = cv2.boxPoints(((float(xs[i]), float(ys[i])), (float(w * 2), float(h * 2)), float(rng.uniform(0, 90))))
            cv2.fillPoly(out, [box.astype(np.int32)], color)
    scatter = blob_mask(s, rng, rng.uniform(0.1, 0.3), soft=3, scale=(16, 32, 64))
    pal = np.array([(70, 90, 110), (150, 150, 150), (60, 70, 70), (190, 190, 200)], np.float32)
    out = speckle_polys(out, rng, scatter, int(rng.integers(400, 1200)), 3, pal)
    flood = blob_mask(s, rng, rng.uniform(0.0, 0.35) + 1e-3, soft=4)
    out = blend(out, textured((75, 105, 125), s, rng, 10), flood * 0.85)
    brown = blend(out, textured((60, 90, 105), s, rng, 25), lc["veg"] * 0.35)   # defoliation
    return brown


def eff_earthquake(img, lc, rng):
    s = img.shape[0]
    out = img.copy()
    target = (lc["building"] > 0.4).astype(np.float32) * (blob_mask(s, rng, rng.uniform(0.25, 0.6), soft=2) > 0.5)
    pal = np.array([(160, 165, 170), (110, 120, 135), (80, 85, 95), (190, 195, 200)], np.float32)
    layer = speckle_polys(textured((130, 135, 145), s, rng, 50).copy(), rng, np.ones((s, s)), 3500, 3, pal)
    return blend(out, layer, cv2.GaussianBlur(target, (0, 0), 1.5) * 0.9)


def eff_explosion(img, lc, rng):
    s = img.shape[0]
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    cx, cy = rng.uniform(0.15 * s, 0.85 * s, 2)
    r = np.hypot(xx - cx, yy - cy) / s
    radius = rng.uniform(0.3, 0.7)
    strength = np.clip(1 - r / radius, 0, 1)
    pal = np.array([(150, 155, 160), (70, 75, 85), (40, 40, 45), (185, 190, 200)], np.float32)
    rubble = speckle_polys(textured((105, 110, 120), s, rng, 55).copy(), rng, np.ones((s, s)), 3500, 3, pal)
    struct = np.clip(lc["building"] + 0.25, 0, 1)
    out = blend(img, rubble, np.clip(strength * 1.8, 0, 1) * struct)
    scorch = np.clip(1 - r / (radius * 0.35), 0, 1)
    return blend(out, textured((35, 40, 50), s, rng, 20), scorch * 0.9)


EFFECTS = {"Fire": eff_fire, "Volcano": eff_volcano, "Tsunami": eff_tsunami, "Hurricane": eff_hurricane,
           "Earthquake": eff_earthquake, "Explosion": eff_explosion}


def nuisance(img, rng, return_matrix=False):
    """Independent perturbation resembling the competition data: geometry, colour, noise."""
    s = img.shape[0]
    M = cv2.getRotationMatrix2D((s / 2, s / 2), rng.uniform(-180, 180), rng.uniform(0.92, 1.08))
    M[:, 2] += rng.uniform(-0.05, 0.05, 2) * s
    out = cv2.warpAffine(img, M, (s, s), flags=cv2.INTER_LINEAR)
    gain = rng.uniform(0.75, 1.25, 3) if rng.random() < 0.5 else np.full(3, rng.uniform(0.75, 1.25))
    out = out * gain[None, None] + rng.uniform(-18, 18)
    if rng.random() < 0.08:
        out = np.repeat(out.mean(2, keepdims=True), 3, 2)
    if rng.random() < 0.3:
        out = out + rng.normal(0, 8, (s, 1, 1))                       # row stripes
    out = out + rng.normal(0, rng.uniform(0, RNG_NOISE), out.shape)
    out = np.clip(out, 0, 255)
    return (out, np.vstack([M, [0, 0, 1]])) if return_matrix else out
