"""Land-cover segmentation with IGN's public FLAIR-HUB model (RGB aerial, Etalab-2.0).

Weights: huggingface.co/IGNF/FLAIR-HUB_LC-A_RGB_swinbase-upernet (Swin-B + UPerNet, 19 outputs).
Architecture is rebuilt with segmentation_models_pytorch==0.4.0 exactly as in IGNF/FLAIR-HUB
(single modality: encoder features go straight to the decoder). No weights are modified.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

REPO = "IGNF/FLAIR-HUB_LC-A_RGB_swinbase-upernet"
WEIGHT_FILE = "FLAIR-HUB_LC-A_RGB_swinbase-upernet.safetensors"
MEAN = (105.66, 111.35, 102.18)   # RGB, 0-255 scale (configs_train/config_modalities.yaml)
STD = (52.23, 45.62, 44.30)

FLAIR_CLASSES = ["building", "greenhouse", "swimming_pool", "impervious", "pervious", "bare_soil", "water",
                 "snow", "herbaceous", "agriculture", "plowed", "vineyard", "deciduous", "coniferous",
                 "brushwood", "clear_cut", "ligneous", "mixed", "undefined"]

# Merge to semantically robust groups used by the change features.
GROUPS = {
    "building": ["building", "greenhouse"],
    "paved": ["impervious", "swimming_pool"],
    "water": ["water"],
    "bare": ["bare_soil", "pervious", "plowed", "clear_cut"],
    "herb": ["herbaceous", "agriculture", "vineyard"],
    "tree": ["deciduous", "coniferous", "brushwood", "ligneous", "mixed"],
    "other": ["snow", "undefined"],
}
GROUP_NAMES = list(GROUPS)
_IDX = np.array([next(g for g, (n, mem) in enumerate(GROUPS.items()) if c in mem) for c in FLAIR_CLASSES])


class LandCover(torch.nn.Module):
    def __init__(self, tile=512, device="cuda"):
        super().__init__()
        import segmentation_models_pytorch as smp
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        kw = dict(encoder_name="tu-swin_base_patch4_window12_384", classes=19, encoder_weights=None,
                  img_size=tile, decoder_segmentation_channels=64)
        enc = smp.create_model("upernet", in_channels=3, **kw)
        dec = smp.create_model("upernet", in_channels=1, **kw)
        sd = load_file(hf_hub_download(REPO, WEIGHT_FILE))
        pick = lambda key: {k.split(key, 1)[1]: v for k, v in sd.items() if key in k}
        enc.encoder.load_state_dict(pick("encoders.AERIAL_RGBI.seg_model."), strict=True)
        dec.decoder.load_state_dict(pick("seg_model.decoder."), strict=True)
        dec.segmentation_head.load_state_dict(pick("seg_model.segmentation_head."), strict=True)
        self.encoder, self.decoder, self.head = enc.encoder, dec.decoder, dec.segmentation_head
        self.tile = tile
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        self.register_buffer("group_idx", torch.from_numpy(_IDX))
        self.to(device).eval()

    def logits(self, x):
        return self.head(self.decoder(*self.encoder(x)))

    def _normalise(self, x, valid, mode):
        """x: (1,3,H,W) in 0-255. mode 'train' = training stats; 'match' = per-image stats mapped to them."""
        if mode == "match":
            v = x[0][:, valid]
            mu, sd = v.mean(1).view(1, 3, 1, 1), v.std(1).clamp_min(8.0).view(1, 3, 1, 1)
            return (x - mu) / sd
        return (x - self.mean) / self.std

    @torch.inference_mode()
    def group_probs(self, rgb_u8, scale=1.0, batch=8, norm="match", overlap=0.5):
        """rgb_u8: (H, W, 3) uint8 tensor on GPU. Returns (n_groups, H, W) group probabilities.

        The image is rescaled by `scale` (to approach the training GSD) and processed in
        overlapping tiles that are averaged.
        """
        h, w = rgb_u8.shape[:2]
        x = rgb_u8.permute(2, 0, 1)[None].float()
        valid = rgb_u8.amax(2) >= 8
        x = self._normalise(x, valid, norm)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
        t = self.tile
        stride = t * (1 - overlap)
        starts = lambda n: sorted(set(np.linspace(0, n - t, int(np.ceil((n - t) / stride)) + 1).round().astype(int).tolist()))
        ys, xs = starts(nh), starts(nw)
        coords = [(yy, xx) for yy in ys for xx in xs]
        ramp = torch.minimum(torch.arange(t, device=x.device) + 1, t - torch.arange(t, device=x.device)).float()
        win = torch.outer(ramp, ramp).sqrt()
        win = (win / win.max()).clamp_min(0.05)
        acc = torch.zeros((len(GROUP_NAMES), nh, nw), device=x.device)
        cnt = torch.zeros((1, nh, nw), device=x.device)
        for i in range(0, len(coords), batch):
            part = coords[i:i + batch]
            tiles = torch.cat([x[..., yy:yy + t, xx:xx + t] for yy, xx in part])
            with torch.autocast("cuda", dtype=torch.float16):
                lg = self.logits(tiles)
            p = lg.float().softmax(1)
            gp = torch.zeros((p.shape[0], len(GROUP_NAMES), t, t), device=x.device)
            gp.index_add_(1, self.group_idx, p)
            for (yy, xx), g in zip(part, gp):
                acc[:, yy:yy + t, xx:xx + t] += g * win
                cnt[:, yy:yy + t, xx:xx + t] += win
        acc /= cnt.clamp_min(1e-6)
        return F.interpolate(acc[None], size=(h, w), mode="bilinear", align_corners=False)[0]


# ---------------------------------------------------------------------------
# Second, independent model: SegFormer-B5 trained on LoveDA (public checkpoint).
# The checkpoint's id2label is shifted by one with respect to its outputs (verified
# visually: ponds->output 4, roofs->output 2); true order is
# 0 nodata, 1 background, 2 building, 3 road, 4 water, 5 barren, 6 forest.
LOVEDA_REPO = "IgorNer/segformer-b5-loveda"
LOVEDA_TO_GROUP = {1: "herb", 2: "building", 3: "paved", 4: "water", 5: "bare", 6: "tree"}


class LoveDA(torch.nn.Module):
    def __init__(self, device="cuda"):
        super().__init__()
        from transformers import SegformerForSemanticSegmentation

        self.net = SegformerForSemanticSegmentation.from_pretrained(LOVEDA_REPO)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)
        self.to(device).eval()

    @torch.inference_mode()
    def group_probs(self, rgb_u8, size=1024, norm="match"):
        """Whole image at `size` px. Returns (n_groups, H, W)."""
        h, w = rgb_u8.shape[:2]
        x = rgb_u8.permute(2, 0, 1)[None].float()
        valid = rgb_u8.amax(2) >= 8
        if norm == "match":
            v = x[0][:, valid]
            x = (x - v.mean(1).view(1, 3, 1, 1)) / v.std(1).clamp_min(8.0).view(1, 3, 1, 1)
        else:
            x = (x - self.mean) / self.std
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        with torch.autocast("cuda", dtype=torch.float16):
            lg = self.net(pixel_values=x).logits
        p = F.interpolate(lg.float(), size=(h, w), mode="bilinear", align_corners=False)[0].softmax(0)
        out = torch.zeros((len(GROUP_NAMES), h, w), device=p.device)
        for i, g in LOVEDA_TO_GROUP.items():
            out[GROUP_NAMES.index(g)] += p[i]
        return out / out.sum(0, keepdim=True).clamp_min(1e-6)


def clean_for_segmentation(bgr):
    """Median denoise + per-channel destriping (the competition adds row noise and speckles)."""
    from registration import destripe

    img = cv2.medianBlur(bgr, 3)
    return np.dstack([destripe(img[..., c]) for c in range(3)])
