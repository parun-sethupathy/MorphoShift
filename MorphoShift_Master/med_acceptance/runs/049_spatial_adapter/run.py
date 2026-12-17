"""Compare spatial measurement adapters and diagnose isolated blur."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from time import monotonic
import zipfile

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import Swin_T_Weights

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
PRIOR = RUNS / '044_noise_robustness'
spec = importlib.util.spec_from_file_location('pilot044', PRIOR / 'run.py')
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)
from stress import restore

ARMS = ('pooled', 'spatial', 'spatial_consistency')
MODES = ('clean', 'noise03', 'defocus', 'motion')
GIB = 2**30


def save_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def guard_disk():
    if shutil.disk_usage(OUT).free < 10 * GIB:
        raise RuntimeError('C: below 10 GiB free')
    if sum(p.stat().st_size for p in OUT.glob('*.npz')) > 2 * GIB:
        raise RuntimeError('Feature cache exceeds 2 GiB')


def view(image, roi, mode):
    if mode == 'defocus':
        return image.filter(ImageFilter.GaussianBlur(1))
    if mode == 'motion':
        axis = hashlib.sha256(roi.encode()).digest()[0] % 2
        data = np.asarray(image, dtype=np.float32)
        pad = [(2, 2) if i == axis else (0, 0) for i in range(2)]
        pixels = np.lib.stride_tricks.sliding_window_view(np.pad(data, pad, mode='edge'), 5, axis=axis)
        return Image.fromarray(np.rint(pixels.mean(-1)).astype(np.uint8))
    return pilot.corrupted(image, roi, mode)


@torch.inference_mode()
def encode(images, network, transform, batch):
    grids, means = [], []
    for start in range(0, len(images), batch):
        tensor = torch.stack([pilot.prepare(image, transform) for image in images[start:start+batch]]).cuda()
        with torch.autocast('cuda', dtype=torch.float16):
            feature = network(tensor)
        feature = feature.float()
        grid = F.adaptive_avg_pool2d(feature.permute(0, 3, 1, 2), (4, 4))
        grids.append(grid.permute(0, 2, 3, 1).reshape(-1, 16, 384).cpu().numpy().astype(np.float16))
        means.append(feature.mean((1, 2)).cpu().numpy().astype(np.float16))
    return np.concatenate(grids), np.concatenate(means)


def capture(rows, name, mode, network, transform, batch_state, threshold):
    grids, means, direct = [], [], []
    generate_direct = mode in ('defocus', 'motion')
    start = monotonic()
    encoded = 0
    for offset in range(0, len(rows), 512):
        subset = rows.iloc[offset:offset+512]
        ids = subset.ROI.to_numpy(dtype=str)
        path = OUT / f'{name}_{offset:05}.npz'
        if not path.exists():
            guard_disk()
            with zipfile.ZipFile(pilot.SOURCE) as archive:
                images = []
                for row in subset.itertuples(index=False):
                    with archive.open(row.archive_path) as raw, Image.open(raw) as im:
                        images.append(view(im.convert('L'), row.ROI, mode))
            while True:
                try:
                    g, m = encode(images, network, transform, batch_state[0])
                    break
                except torch.OutOfMemoryError:
                    if batch_state[0] <= 2:
                        raise
                    batch_state[0] //= 2
                    torch.cuda.empty_cache()
            dims = np.log1p([i.size for i in images]).astype(np.float16)
            pooled = np.column_stack((m, dims))
            d = []
            if generate_direct:
                blur = ImageFilter.GaussianBlur(.6)
                for image in images:
                    local = image.filter(blur) if pilot.noise_estimate(image) > threshold else image
                    d.append(np.r_[pilot.measure(local).image_values, pilot.symmetry(image)])
            auxiliary = np.asarray(d, dtype=float).reshape(-1, 7)
            tmp = path.with_suffix('.tmp')
            with tmp.open('wb') as handle:
                np.savez(handle, ROI=ids, grid=g, pooled=pooled, direct=auxiliary)
            os.replace(tmp, path)
            encoded += len(subset)
            seconds = (monotonic() - start) / encoded
            if seconds * 53012 > 12 * 3600:
                raise RuntimeError('Feature pilot projects more than 12 hours')
            if offset == 0 or (offset + len(subset)) % 2048 == 0:
                print(f'{name} {offset+len(subset)}/{len(rows)}, {1/seconds:.1f} crops/s, '
                      f'CUDA peak {torch.cuda.max_memory_allocated()/GIB:.2f} GiB', flush=True)
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data['ROI'], ids)
            grids.append(data['grid'])
            means.append(data['pooled'])
            direct.append(data['direct'])
    guard_disk()
    return np.concatenate(grids), np.concatenate(means).astype(np.float32), np.concatenate(direct)


class Adapter(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.residual = nn.Sequential(nn.Linear(384, 32), nn.GELU(), nn.Linear(32, 384))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        self.projection = state['network'].requires_grad_(False)
        self.register_buffer('center', torch.as_tensor(state['center'], dtype=torch.float32))
        self.register_buffer('scale', torch.as_tensor(state['scale'], dtype=torch.float32))
        self.register_buffer('lower', torch.as_tensor(state['minimum'], dtype=torch.float32))
        self.register_buffer('upper', torch.as_tensor(state['maximum'], dtype=torch.float32))

    def forward(self, grid, mean):
        delta = self.residual(grid.float()).mean(1)
        return self.projection(torch.cat((mean[:, :384] + delta, mean[:, 384:]), dim=1))


def tensor(x):
    return torch.as_tensor(x, device='cuda')


def train_adapter(state, name, seed, fitting, target, paired_clean):
    torch.manual_seed(seed)
    model = Adapter(state).cuda()
    path = OUT / f'{name}_seed{seed}.pt'
    if path.exists():
        model.residual.load_state_dict(torch.load(path, map_location='cuda', weights_only=True))
        return model.eval()
    grid, means = fitting
    optimizer = torch.optim.AdamW(model.residual.parameters(), lr=.001, weight_decay=.0001)
    target = (target - model.center) / model.scale
    rng = np.random.default_rng(seed)
    start = monotonic()
    for epoch in range(20):
        perm = rng.permutation(len(means))
        for ids in np.array_split(perm, (len(perm)+127)//128):
            prediction = model(grid[ids], means[ids])
            loss = F.huber_loss(prediction, target[ids])
            if name == 'spatial_consistency':
                keep = paired_clean[ids] >= 0
                if keep.any():
                    pairs = paired_clean[ids[keep]]
                    other = model(grid[pairs], means[pairs])
                    loss = loss + .2 * F.huber_loss(prediction[keep], other)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite adapter loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    tmp = path.with_suffix('.tmp')
    torch.save(model.residual.state_dict(), tmp)
    os.replace(tmp, path)
    print(f'{name} seed {seed} fitted in {monotonic()-start:.1f}s', flush=True)
    return model.eval()


@torch.inference_mode()
def predict(model, grid, means):
    parts = []
    for start in range(0, len(means), 256):
        sl = slice(start, start+256)
        value = model(tensor(grid[sl]), tensor(means[sl])) * model.scale + model.center
        parts.append(torch.clamp(value, model.lower, model.upper).cpu().numpy())
    return np.concatenate(parts)


def verify_grid(grid, captured, reference):
    if grid.shape != (len(reference), 16, 384) or not np.isfinite(grid).all():
        raise ValueError('Invalid spatial-grid cache')
    diff = np.abs(captured.astype(float) - reference)
    print('Cached vs live pooled feature difference', float(diff.mean()), float(diff.max()), flush=True)
    np.testing.assert_allclose(captured, reference, rtol=.015, atol=.004)


def archive_cache(name, rois, keys):
    with np.load(PRIOR / f'{name}.npz', allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache['ROI'], rois)
        return [cache[k] for k in keys]


def main():
    guard_disk()
    cfg = json.loads((PRIOR / 'config.json').read_text())
    assert pilot.digest(PRIOR/'manifest.csv') == cfg['manifest_sha256']
    assert pilot.digest(pilot.SOURCE, 'md5') == '545596d0ec137e70b44cdddf5d28bec5'
    idx, x, y, _, _, scoring, _, _, _, names, classes = pilot.load_inputs()
    manifest = pd.read_csv(PRIOR/'manifest.csv')
    assert manifest.groupby('day_group').role.nunique().eq(1).all()
    fit = np.flatnonzero(idx.ROI.isin(manifest.loc[manifest.role.eq('fit'), 'ROI']))
    score_rows = idx.loc[scoring]
    assert len(fit) == 16852 and len(score_rows) == 7790
    assert score_rows.ROI.tolist() == manifest.loc[manifest.role.eq('scoring'), 'ROI'].tolist()
    aug = pd.Index(idx.ROI).get_indexer(cfg['augmentation_roi'])
    assert len(aug) == 5000 and np.isin(aug, fit).all()
    with np.load(RUNS/'026_concept_capacity/symmetry_cues.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['ROI'], idx.ROI)
        cues = saved['cues']
    head = joblib.load(PRIOR/'matched_ebm.joblib')
    assert list(head.feature_names_in_) == cfg['schema']
    states = [restore(PRIOR/f'noise_seed{s}.pt', 386, 16) for s in pilot.SEEDS]
    references, scores = {}, {}
    for mode in MODES[:2]:
        inputs, d = archive_cache(f'{mode}_scoring', score_rows.ROI, ('features', 'filtered'))
        baseline = pilot.forecast(states, inputs, d)
        previous = pd.read_csv(PRIOR/f'{mode}_predictions.csv')
        np.testing.assert_array_equal(previous.ROI, score_rows.ROI)
        np.testing.assert_array_equal(head.predict(baseline), previous.noise_trained)
        references[mode] = baseline
        scores[mode] = inputs, d
    aug_x, = archive_cache('training_noise_augmentation', idx.ROI.iloc[aug], ('features',))
    net = pilot.encoder().features[:6].eval()
    transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
    bs = [8]
    threshold = cfg['noise_threshold']
    hash_names = ['manifest.csv', 'config.json', 'matched_ebm.joblib', 'clean_scoring.npz',
                  'noise03_scoring.npz', 'training_noise_augmentation.npz',
                  *(f'noise_seed{s}.pt' for s in pilot.SEEDS)]
    lock = {'run_sha256': pilot.digest(Path(__file__)), 'input_sha256': {k:pilot.digest(PRIOR/k) for k in hash_names},
            'fit': len(fit), 'scoring': len(score_rows), 'seeds': list(pilot.SEEDS),
            'defocus_radius_px': 1, 'motion_kernel_px': 5, 'basis': '4x4 Swin regions'}
    lock_path = OUT/'config.json'
    if lock_path.exists() and json.loads(lock_path.read_text()) != lock:
        raise ValueError('Configuration or cache provenance changed')
    save_json(lock_path, lock)
    print('Exact clean and Gaussian baseline replay passed', flush=True)
    # Measure where blur affects the current pipeline before fitting adapters.
    for mode in MODES[2:]:
        grid, mean, direct = capture(score_rows, f'score_{mode}', mode, net, transform, bs, threshold)
        scores[mode] = mean, direct
        references[mode] = pilot.forecast(states, mean, direct)
        del grid
    labels, days = score_rows['class'].to_numpy(), score_rows.day_group.to_numpy()
    measured = y[scoring, :16]
    scale = np.quantile(y[fit, :16], .75, axis=0) - np.quantile(y[fit, :16], .25, axis=0)
    direct_fit = np.column_stack((y[fit, 16:], cues[fit]))
    direct_scale = np.quantile(direct_fit, .75, axis=0) - np.quantile(direct_fit, .25, axis=0)
    assert (scale > 0).all() and (direct_scale > 0).all()
    clean = references['clean']
    clean_f1 = pilot.metrics(labels, head.predict(clean), classes)['macro_f1']
    clean_error = (np.abs(clean[:, :16] - measured) / scale).mean()
    blur_metrics = {}
    for mode in MODES[2:]:
        v = references[mode]
        before = head.predict(v)
        learned = head.predict(np.column_stack((clean[:, :16], v[:, 16:])))
        direct = head.predict(np.column_stack((v[:, :16], clean[:, 16:])))
        f1, a, b = (pilot.metrics(labels, p, classes)['macro_f1'] for p in (before, learned, direct))
        drop = clean_f1-f1
        error = (np.abs(v[:, :16]-measured)/scale).mean()
        increased = error/clean_error-1
        gain_a, gain_b = a-f1, b-f1
        blur_metrics[mode] = {'macro_f1': f1, 'drop': drop, 'learned_gain': gain_a, 'direct_gain': gain_b,
                              'learned_gain_95': pilot.interval(labels, before, learned, days, classes),
                              'direct_gain_95': pilot.interval(labels, before, direct, days, classes),
                              'relative_error_increase': float(increased),
                              'direct_drift_nmae': (np.abs(v[:, 16:]-clean[:, 16:])/direct_scale).mean(0).tolist(),
                              'learned_gate': bool(drop >= .01 and increased >= .03 and gain_a >= .01 and gain_a > gain_b),
                              'direct_gate': bool(drop >= .01 and gain_b >= .01 and gain_b > gain_a)}
        score_rows[['ROI','day_group','class']].assign(blurred=before, restore_learned=learned,
                                                      restore_direct=direct).to_csv(OUT/f'{mode}_diagnostic.csv', index=False)
    save_json(OUT/'blur_metrics.json', blur_metrics)
    print('Blur gates', {k:(r['learned_gate'],r['direct_gate']) for k,r in blur_metrics.items()}, flush=True)
    train_clean, pooled, _ = capture(idx.iloc[fit], 'fit_clean', 'clean', net, transform, bs, threshold)
    verify_grid(train_clean, pooled, x[fit])
    train_noise, pooled, _ = capture(idx.iloc[aug], 'fit_noise', 'training_noise', net, transform, bs, threshold)
    verify_grid(train_noise, pooled, aug_x)
    fitting_grid = tensor(np.concatenate((train_clean, train_noise)))
    del train_clean, train_noise
    fitting_mean = tensor(np.concatenate((x[fit], aug_x)))
    fitting_target = tensor(np.concatenate((y[fit, :16], y[aug, :16])).astype(np.float32))
    indexing = np.r_[np.full(len(fit), -1), pd.Index(fit).get_indexer(aug)]
    adapters = {name: [] for name in ARMS}
    for name in ARMS:
        grid = fitting_mean[:, None, :384] if name == 'pooled' else fitting_grid
        for seed, state in zip(pilot.SEEDS, states):
            adapters[name].append(train_adapter(state, name, seed, (grid, fitting_mean), fitting_target, indexing))
    del fitting_grid
    # Refit the eccentricity recipe solely on current fit station-days.
    col = names.index('Eccentricity')
    cue_center, cue_scale = cues[fit].mean(0), np.maximum(cues[fit].std(0), 1e-8)
    specialist_features = np.column_stack((x[fit], (cues[fit]-cue_center)/cue_scale))
    experts = [pilot.fit_projection(specialist_features, y[fit][:,[col]], s, 'wide', 'cuda', 40)
               for s in pilot.SEEDS]
    result = {}
    for mode, (means, direct) in scores.items():
        grid, pooled, _ = capture(score_rows, f'score_{mode}', mode, net, transform, bs, threshold)
        verify_grid(grid, pooled, means)
        candidates = {'frozen': references[mode]}
        specialist = references[mode].copy()
        expert_input = np.column_stack((means, (direct[:, 3:]-cue_center)/cue_scale))
        specialist[:, col] = np.mean([pilot.project(model, expert_input, 'cuda')[:, 0] for model in experts], axis=0)
        candidates['eccentricity_specialist'] = specialist
        for name, models in adapters.items():
            features = means[:, None, :384] if name == 'pooled' else grid
            prediction = np.mean([predict(model, features, means) for model in models], axis=0)
            candidates[name] = np.column_stack((prediction, direct))
        before = head.predict(references[mode])
        frame = score_rows[['ROI','day_group','class']].copy()
        stats = {}
        for name, values in candidates.items():
            np.testing.assert_array_equal(values[:, 16:], direct)
            pred = head.predict(values)
            frame[name] = pred
            errors = (values[:, :16]-measured)/scale
            stats[name] = {**pilot.metrics(labels, pred, classes), 'nmae': float(np.abs(errors).mean()),
                           'per_concept_nmae': dict(zip(names[:16], np.abs(errors).mean(0).tolist())),
                           'bias': dict(zip(names[:16], errors.mean(0).tolist())),
                           'vs_frozen_f1_95': pilot.interval(labels, before, pred, days, classes)}
        for name in ARMS[1:]:
            stats[name]['vs_pooled_f1_95'] = pilot.interval(labels, frame.pooled.to_numpy(), frame[name].to_numpy(), days, classes)
        frame.to_csv(OUT/f'{mode}_predictions.csv',index=False)
        result[mode] = stats
        print(mode, {k:round(v['macro_f1'],4) for k,v in stats.items()}, flush=True)
    strongest = max(('frozen', 'pooled', 'eccentricity_specialist'), key=lambda k:result['clean'][k]['macro_f1'])
    base = result['clean'][strongest]
    promotion = {}
    for name in ARMS[1:]:
        s = result['clean'][name]
        promotion[name] = {'clean_f1': s['macro_f1'] >= base['macro_f1'] + .01,
                           'lower_nmae': s['nmae'] < base['nmae'],
                           'geometry_bias': all(abs(s['bias'][k]) <= abs(base['bias'][k])+.05
                                                for k in ('Eccentricity','MinorAxisLength')),
                           'noise_guard': result['noise03'][name]['macro_f1'] >= result['noise03'][strongest]['macro_f1']-.005}
    save_json(OUT/'metrics.json', {'scores': result, 'blur': blur_metrics, 'strongest_control': strongest,
                                  'promotion': promotion, 'reference_names': names[:16],
                                  'reserved_test_evaluated': False, 'da_flowcam_evaluated': False})


if __name__ == '__main__':
    main()
