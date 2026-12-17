"""Supervised concept projections and an area-weighted bottleneck."""

import numpy as np
import torch
from torch import nn


def merge_tiles(values, areas):
    axes = tuple(range(1, areas.ndim))
    total = areas.sum(axis=axes)
    if np.any(total <= 0):
        raise ValueError('Empty image in tile merger')
    return (values * areas[..., None]).sum(axis=axes) / total[:, None]


def fit_projection(x, y, seed, mode, device, epochs=20):
    torch.manual_seed(seed)
    if mode == 'local':
        network = nn.Sequential(nn.Linear(768, 128), nn.GELU(), nn.Linear(128, 3), nn.Sigmoid())
        center, scale = np.zeros(3), np.ones(3)
    else:
        if mode == 'linear':
            network = nn.Linear(x.shape[1], y.shape[1])
        elif mode == 'wide':
            network = nn.Sequential(nn.Linear(x.shape[1], 256), nn.GELU(), nn.Linear(256, 128),
                                    nn.GELU(), nn.Linear(128, y.shape[1]))
        else:
            network = nn.Sequential(nn.Linear(x.shape[1], 128), nn.GELU(), nn.Linear(128, y.shape[1]))
        center = np.median(y, axis=0)
        scale = np.quantile(y, .75, axis=0) - np.quantile(y, .25, axis=0)
        if np.any(scale <= 0):
            raise ValueError('Zero training concept IQR')
    x = torch.as_tensor(x, device=device, dtype=torch.float32)
    target = torch.as_tensor((y - center) / scale, device=device, dtype=torch.float32)
    network = network.to(device)
    opt = torch.optim.AdamW(network.parameters(), lr=.001, weight_decay=.0001)
    loss_fn = nn.HuberLoss()
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for batch in np.array_split(rng.permutation(len(x)), (len(x) + 255) // 256):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(network(x[batch]), target[batch])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite projection loss')
            loss.backward()
            opt.step()
    return {'network': network.eval(), 'center': center, 'scale': scale,
            'minimum': y.min(axis=0), 'maximum': y.max(axis=0)}


@torch.inference_mode()
def project(model, x, device):
    rows = x.reshape(-1, x.shape[-1])
    predictions = []
    for start in range(0, len(rows), 2048):
        batch = torch.as_tensor(rows[start:start+2048], device=device, dtype=torch.float32)
        predictions.append(model['network'](batch).cpu().numpy())
    values = np.concatenate(predictions) * model['scale'] + model['center']
    return np.clip(values, model['minimum'], model['maximum']).reshape(*x.shape[:-1], -1)


def classify(head, concepts):
    if concepts.ndim != 2 or concepts.shape[1] != 19 or not np.isfinite(concepts).all():
        raise ValueError('Classifier requires exactly 19 finite named measurements per image')
    return head.predict(concepts)
