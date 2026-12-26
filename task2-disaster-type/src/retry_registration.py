"""Second registration pass on the pairs that failed, with finer rotations and other contrast settings.

Usage: python retry_registration.py {test N | full SIZE NROT MODE}
The result replaces the first-pass transform only where the retry has more inliers and passes the sanity check.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import run_registration as rr
from common import ART

CONFIGS = {"eq768": (768, 16, "eq"), "clahe1024": (1024, 16, "clahe"), "clahe768": (768, 16, "clahe")}


def run(ids, size, nrot, mode, out):
    rr.configure(size, nrot, mode, flips=False)
    rr.main(ids=ids, out_path=out)
    return np.load(out)


if __name__ == "__main__":
    base = dict(np.load(ART / "registration.npz"))
    failed = [str(i) for i, ok in zip(base["ids"], base["ok"]) if not ok]
    print("failed pairs:", len(failed))
    if sys.argv[1] == "test":
        pick = list(np.random.default_rng(0).choice(failed, int(sys.argv[2]), replace=False))
        for name, (size, nrot, mode) in CONFIGS.items():
            r = run(pick, size, nrot, mode, ART / f"reg_test_{name}.npz")
            print(f"== {name}: rescued {int(r['ok'].sum())}/{len(pick)}")
    else:
        size, nrot, mode = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        r = run(failed, size, nrot, mode, ART / "registration_retry.npz")
        if not (ART / "registration_pass1.npz").exists():
            np.savez(ART / "registration_pass1.npz", **base)
        pos = {str(i): k for k, i in enumerate(base["ids"])}
        n_new = 0
        for k, sid in enumerate(r["ids"]):
            j = pos[str(sid)]
            if r["ok"][k] and r["inliers"][k] > base["inliers"][j]:
                for key in ("T", "inliers", "matches", "flip", "rot", "scale", "ok"):
                    base[key][j] = r[key][k]
                n_new += 1
        np.savez(ART / "registration.npz", **base)
        print(f"rescued {n_new}; ok fraction now {base['ok'].mean():.4f}")
