"""Visual sanity check of land-cover segmentation weights (quality only, no disaster labels)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import torch
from transformers import SegformerForSemanticSegmentation

from common import pair_paths, sample_ids

# colour per semantic name (BGR)
COLORS = {"background": (80, 80, 80), "ignore": (0, 0, 0), "building": (0, 0, 255), "road": (0, 255, 255),
          "water": (255, 0, 0), "barren": (30, 100, 160), "forest": (0, 140, 0), "agricultural": (0, 220, 220),
          "agriculture": (120, 220, 120)}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


@torch.inference_mode()
def segment(model, bgr, size):
    img = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255
    x = torch.from_numpy((img - MEAN) / STD).permute(2, 0, 1)[None].cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(pixel_values=x).logits
    up = torch.nn.functional.interpolate(logits.float(), size=(size, size), mode="bilinear", align_corners=False)
    return up.argmax(1)[0].cpu().numpy()


def overlay(bgr, lab, names, size=360):
    img = cv2.resize(bgr, (size, size))
    col = np.zeros_like(img)
    lab = cv2.resize(lab.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    for i, n in names.items():
        col[lab == i] = COLORS[n.lower()]
    return cv2.addWeighted(img, 0.45, col, 0.55, 0)


def main(repos, picks, out, size):
    ids = sample_ids()
    models = [SegformerForSemanticSegmentation.from_pretrained(r).cuda().eval() for r in repos]
    rows = []
    for p in picks:
        prefix, which = p.split(":")
        sid = next(i for i in ids if i.startswith(prefix))
        bgr = cv2.imread(str(pair_paths(sid)[0 if which == "pre" else 1]))
        cells = [cv2.resize(bgr, (360, 360))]
        for m in models:
            names = {int(k): v for k, v in m.config.id2label.items()}
            cells.append(overlay(bgr, segment(m, bgr, size), names))
        row = []
        for c in cells:
            row += [c, np.full((360, 6, 3), 255, np.uint8)]
        rows += [np.hstack(row[:-1]), np.full((6, 360 * len(cells) + 6 * (len(cells) - 1), 3), 0, np.uint8)]
    img = np.vstack(rows[:-1])
    x = 6
    for n in ["building", "road", "water", "barren", "forest", "agriculture", "background"]:
        cv2.rectangle(img, (x, 4), (x + 14, 18), COLORS[n], -1)
        cv2.putText(img, n, (x + 18, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        x += 120
    cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("saved", out)


if __name__ == "__main__":
    repos = sys.argv[1].split(",")
    picks = sys.argv[2].split(",")
    main(repos, picks, sys.argv[3], int(sys.argv[4]))
