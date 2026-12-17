"""Test-time dihedral views (run 121 arm A6, Addendum G).

The 8 views of a grayscale crop (rotations by 0/90/180/270 degrees, each with and without a left-right flip) are taken
before padding and sent through the frozen Swin-T path that produced the cached `x` (run 031 `prepare`, run 023 `encoder`
features[:6], spatial mean under fp16 autocast). The 384 embedding dimensions are averaged over the views; the two size
dimensions (log1p of the original width and height) come from the original crop and are not averaged.
"""

import numpy as np

N_VIEWS = 8
N_EMBED = 384


def dihedral_views(gray):
    """8 arrays; index 0 is the identity, then the rotations, then the left-right flips of each rotation."""
    gray = np.asarray(gray)
    rots = [np.rot90(gray, k) for k in range(4)]
    return [np.ascontiguousarray(v) for v in rots + [np.fliplr(r) for r in rots]]


def size_dims(shapes):
    """log1p([width, height]) of the original crops, cast through float16 as in the cached `x`. `shapes` are (h, w)."""
    return np.log1p([(w, h) for h, w in shapes]).astype(np.float16).astype(np.float32)


def combine(view_embeddings, shapes):
    """(n_crops, n_views, 384) per-view embeddings plus the original shapes -> (n_crops, 386)."""
    e = np.asarray(view_embeddings, dtype=np.float32)
    assert e.ndim == 3 and e.shape[2] == N_EMBED and len(e) == len(shapes)
    return np.column_stack((e.mean(axis=1, dtype=np.float32), size_dims(shapes)))


class Encoder:
    """Frozen Swin-T. `prepare` is run 031's function; CPU preparation runs on a thread pool."""

    def __init__(self, prepare, encoder, threads=6):
        from concurrent.futures import ThreadPoolExecutor

        import torch
        from torchvision.models import Swin_T_Weights
        self.torch = torch
        self.net = encoder().features[:6].eval()
        self.transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
        self.prepare = prepare
        self.pool = ThreadPoolExecutor(threads)

    def _one(self, array):
        from PIL import Image
        return self.prepare(Image.fromarray(array), self.transform)

    def embed(self, arrays):
        """Embeddings of the given grayscale arrays, rounded through float16 as in the cached path."""
        torch = self.torch
        batch = torch.stack(list(self.pool.map(self._one, arrays))).cuda()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            grid = self.net(batch)
        return grid.float().mean((1, 2)).to(device="cpu", dtype=torch.float16).numpy().astype(np.float32)

    def x8(self, grays):
        """(n, 386) view-averaged features of the crops."""
        flat = [v for g in grays for v in dihedral_views(g)]
        e = self.embed(flat).reshape(len(grays), N_VIEWS, N_EMBED)
        return combine(e, [g.shape for g in grays])

    def identity(self, grays):
        """(n, 386) features of the identity view only."""
        return combine(self.embed([dihedral_views(g)[0] for g in grays])[:, None], [g.shape for g in grays])


def cosine(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
