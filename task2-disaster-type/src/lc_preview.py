"""Compare FLAIR land-cover predictions at several input scales (quality check only)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import torch

from common import pair_paths, sample_ids
from landcover import GROUP_NAMES, LandCover, LoveDA, clean_for_segmentation

COLORS = {"building": (0, 0, 255), "paved": (200, 200, 200), "water": (255, 0, 0), "bare": (30, 100, 160),
          "herb": (120, 220, 120), "tree": (0, 110, 0), "other": (255, 0, 255)}

if __name__ == "__main__":
    picks = sys.argv[1].split(",")
    configs = ["flair", "loveda", "mean"]
    ids = sample_ids()
    model = LandCover()
    love = LoveDA()
    rows = []
    for p in picks:
        prefix, which = p.split(":")
        sid = next(i for i in ids if i.startswith(prefix))
        bgr = cv2.imread(str(pair_paths(sid)[0 if which == "pre" else 1]))
        rgb = torch.from_numpy(bgr[..., ::-1].copy()).cuda()
        cells = [cv2.resize(bgr, (360, 360))]
        rgb = torch.from_numpy(clean_for_segmentation(bgr)[..., ::-1].copy()).cuda()
        pf = model.group_probs(rgb, scale=0.75, norm="match")
        pl = love.group_probs(rgb, size=1024, norm="match")
        for pr in (pf, pl, (pf + pl) / 2):
            lab = pr.argmax(0).cpu().numpy()
            lab = cv2.resize(lab.astype(np.uint8), (360, 360), interpolation=cv2.INTER_NEAREST)
            col = np.zeros((360, 360, 3), np.uint8)
            for i, n in enumerate(GROUP_NAMES):
                col[lab == i] = COLORS[n]
            cells.append(cv2.addWeighted(cells[0], 0.45, col, 0.55, 0))
        row = []
        for c in cells:
            row += [c, np.full((360, 6, 3), 255, np.uint8)]
        rows += [np.hstack(row[:-1]), np.zeros((6, 360 * len(cells) + 6 * (len(cells) - 1), 3), np.uint8)]
    img = np.vstack(rows[:-1])
    x = 6
    for n in GROUP_NAMES:
        cv2.rectangle(img, (x, 4), (x + 14, 18), COLORS[n], -1)
        cv2.putText(img, n, (x + 18, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        x += 110
    cv2.imwrite(sys.argv[2], img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("saved", sys.argv[2], "configs", configs)
