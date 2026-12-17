"""Worker-safe dataset for run 116 (DataLoader workers import this). Decodes a training crop from the Med zip,
optionally applies a run 115 evaluation view, and prepares it exactly as run 031 `prepare` + the Swin-T transform."""
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

R115 = Path(__file__).resolve().parent.parent / "115_phase_f2_augmentation"
sys.path.insert(0, str(R115))
import viewlib  # noqa: E402  (run 115, read-only)

_TF = None


def transform():
    global _TF
    if _TF is None:
        from torchvision.models import Swin_T_Weights
        _TF = Swin_T_Weights.IMAGENET1K_V1.transforms()
    return _TF


def prepare(image):
    """Copy of run 031 `stress.prepare`."""
    w, h = image.size
    corners = [image.getpixel(p) for p in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1))]
    side = math.ceil(max(w, h) * 1.12)
    canvas = Image.new("L", (side, side), int(np.median(corners)))
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    return transform()(canvas.convert("RGB"))


class Crops(torch.utils.data.Dataset):
    def __init__(self, rois, paths, view="clean"):
        self.rois, self.paths, self.view = list(rois), list(paths), view

    def __len__(self):
        return len(self.rois)

    def __getitem__(self, i):
        g = viewlib.lib._open(self.paths[i])
        if self.view != "clean":
            g = viewlib.perturb(g, self.rois[i], self.view)
        im = Image.fromarray(g)
        dims = torch.from_numpy(np.log1p(np.array(im.size, dtype=np.float64)).astype(np.float16).astype(np.float32))
        return prepare(im), dims, i
