"""Assemble per-pair physical measurements and representation spaces.

Measurements follow the pre-registered definitions in writeup/WRITEUP.md section 6.1.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from common import ART, sample_ids

GROUPS = ["building", "paved", "water", "bare", "herb", "tree", "other"]
IG = {g: i for i, g in enumerate(GROUPS)}


def l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def load(name):
    d = np.load(ART / f"{name}.npz")
    assert list(d["ids"]) == sample_ids(), name
    return d


def composition_measurements(lc, reg_ok):
    comp_pre = (lc["comp_pre_flair"] + lc["comp_pre_love"]) / 2
    comp_post = (lc["comp_post_flair"] + lc["comp_post_love"]) / 2
    trans = lc["trans"]
    has = np.isfinite(trans[:, 0, 0]) & reg_ok
    pre_ov = np.where(has[:, None], np.nan_to_num(trans).sum(2), comp_pre)
    post_ov = np.where(has[:, None], np.nan_to_num(trans).sum(1), comp_post)
    veg = lambda c: c[:, IG["tree"]] + c[:, IG["herb"]]
    return {
        "veg_pre": veg(comp_pre),
        "built_pre": comp_pre[:, IG["building"]] + comp_pre[:, IG["paved"]],
        "water_pre": comp_pre[:, IG["water"]],
        "to_water": post_ov[:, IG["water"]] - pre_ov[:, IG["water"]],
        "to_bare": post_ov[:, IG["bare"]] - pre_ov[:, IG["bare"]],
        "veg_loss": veg(pre_ov) - veg(post_ov),
        "bld_loss": pre_ov[:, IG["building"]] - post_ov[:, IG["building"]],
    }


def patch_change_measurements(pix, lvd, sat, ok):
    change = pix["change"].astype(np.float32)
    tau = float(pix["tau"])
    valid = np.isfinite(change).reshape(len(change), -1)
    flat = np.nan_to_num(change.reshape(len(change), -1))
    nv = np.maximum(valid.sum(1), 1)
    has = ok & (valid.sum(1) > 100)
    chg_ext = np.where(has, ((flat > tau) & valid).sum(1) / nv, np.nan)
    chg_mean = np.where(has, (flat * valid).sum(1) / nv, np.nan)

    # registration-free fallback: share of pre patches without a good counterpart in post
    match, v32 = [], []
    for d in (lvd, sat):
        m = d["match_pre"].astype(np.float32)
        match.append(m)
        v32.append(d["valid32_pre"] > 0.9)
    m = (match[0] + match[1]) / 2
    vm = v32[0]
    mt = np.quantile(m[vm], 0.25)
    free_ext = ((m < mt) & vm).sum(1) / np.maximum(vm.sum(1), 1)
    free_mean = ((1 - m) * vm).sum(1) / np.maximum(vm.sum(1), 1)
    out = {}
    for name, reg_val, free_val in (("chg_ext", chg_ext, free_ext), ("chg_mean", chg_mean, free_mean)):
        iso = IsotonicRegression(out_of_bounds="clip").fit(free_val[has], reg_val[has])
        out[name] = np.where(has, reg_val, iso.predict(free_val))
        out[f"{name}_free"] = free_val
        print(f"{name}: corr(registered, registration-free) on registered pairs = "
              f"{np.corrcoef(reg_val[has], free_val[has])[0, 1]:.3f}")
    return out


def build():
    reg, lvd, sat, lc, pix = (load(n) for n in ["registration", "dino_lvd", "dino_sat", "landcover", "pixel"])
    ok = reg["ok"]
    cols = {"Id": sample_ids(), "reg_ok": ok, "inliers": reg["inliers"]}
    cols.update(composition_measurements(lc, ok))
    cols.update(patch_change_measurements(pix, lvd, sat, ok))
    for k in ["dark", "gray", "blue", "texture", "radial_corr", "concentration"]:
        cols[k] = pix[k]
    cols["radial"] = pix["radial_corr"]
    cols["cloud_pre"], cols["cloud_post"] = lc["cloud_pre"], lc["cloud_post"]
    cols["grayscale_pre"], cols["grayscale_post"] = pix["gray_pre"], pix["gray_post"]
    df = pd.DataFrame(cols)
    df.to_csv(ART / "measurements.csv", index=False)

    # representation spaces
    spaces = {}
    for tag, d in (("lvd", lvd), ("sat", sat)):
        content = np.concatenate([l2(d["cls_pre"] + d["cls_post"]), l2(d["mean_pre"] + d["mean_post"])], 1) / np.sqrt(2)
        delta = np.concatenate([l2(d["cls_post"] - d["cls_pre"]), l2(d["mean_post"] - d["mean_pre"])], 1) / np.sqrt(2)
        post = np.concatenate([l2(d["cls_post"]), l2(d["mean_post"])], 1) / np.sqrt(2)
        pre = np.concatenate([l2(d["cls_pre"]), l2(d["mean_pre"])], 1) / np.sqrt(2)
        dmg = np.concatenate([l2(d["dmg_post"]), l2(d["dmg_post"] - d["dmg_pre"])], 1) / np.sqrt(2)
        spaces.update({f"{tag}_content": content, f"{tag}_delta": delta, f"{tag}_post": post, f"{tag}_pre": pre,
                       f"{tag}_dmg": dmg})
    np.savez_compressed(ART / "spaces.npz", ids=np.array(sample_ids()), **{k: v.astype(np.float32) for k, v in spaces.items()})
    num = df.select_dtypes("number")
    print(num.describe().T[["count", "mean", "std", "min", "50%", "max"]].round(3).to_string())
    return df, spaces


if __name__ == "__main__":
    build()
