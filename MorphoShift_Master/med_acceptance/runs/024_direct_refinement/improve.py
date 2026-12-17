"""Select a direct-branch refinement on source days, then score one frozen candidate."""

import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import torch
from sklearn.model_selection import GroupKFold

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / '023_grid_swin'))
from evaluate import SEEDS, load_cache, manifest, metrics, paired_interval
from extract import HERE, SOURCE, write_json
from grid_models import classify, fit_projection, project


def affine(predicted, measured):
    pc = predicted - predicted.mean(axis=0)
    mc = measured - measured.mean(axis=0)
    variance = np.sum(pc**2, axis=0)
    slopes = np.divide(np.sum(pc * mc, axis=0), variance, out=np.ones_like(variance), where=variance > 1e-10)
    slopes = np.clip(slopes, .5, 2.)
    return slopes, np.median(measured - predicted * slopes, axis=0)


def refine():
    frame = manifest()
    train, val, dev = (frame.role.eq(name).to_numpy() for name in ('source_train','source_valid','development'))
    classes = sorted(frame.loc[train,'class'].unique())
    cache = load_cache('clean', frame.ROI)
    with zipfile.ZipFile(SOURCE) as archive:
        sizes = []
        for name in frame.archive_path:
            with archive.open(name) as handle, Image.open(handle) as image:
                sizes.append(image.size)
    dims = np.log1p(np.asarray(sizes))
    x = np.column_stack((cache['whole'], (dims - dims[train].mean(axis=0)) / dims[train].std(axis=0))).astype(np.float32)
    head = joblib.load(HERE / 'matched_ebm.joblib')
    groups = frame.loc[val,'day_group'].to_numpy()
    labels = frame['class'].to_numpy()
    all_vectors, all_stats = {}, {}
    for seed in SEEDS:
        with np.load(HERE / f'concepts_seed{seed}.npz') as stored:
            if stored['ROI'].tolist() != frame.ROI.tolist():
                raise ValueError('Pilot prediction order changed')
            measured = stored['measured']
            baseline = stored['source_selected_direct']
        lo, hi = measured[train,:16].min(axis=0), measured[train,:16].max(axis=0)
        iqr = np.quantile(measured[train,:16],.75,axis=0) - np.quantile(measured[train,:16],.25,axis=0)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        geom = fit_projection(x[train], measured[train,:16], seed, 'mlp', device)
        geom_vector = np.column_stack((project(geom, x, device), baseline[:,16:]))
        model = {**geom, 'network': {k:v.cpu() for k,v in geom['network'].state_dict().items()},
                 'dimension_mean': dims[train].mean(axis=0), 'dimension_sd': dims[train].std(axis=0)}
        torch.save(model, OUT / f'geometry_seed{seed}.pt')
        p, m = baseline[val,:16], measured[val,:16]
        affine_valid = np.empty_like(p)
        for a,b in GroupKFold(n_splits=3).split(p, groups=groups):
            assert set(groups[a]).isdisjoint(groups[b])
            slope, offset = affine(p[a], m[a])
            affine_valid[b] = np.clip(p[b] * slope + offset, lo, hi)
        slope, offset = affine(p,m)
        affine_vector = baseline.copy()
        affine_vector[:,:16] = np.clip(baseline[:,:16] * slope + offset, lo, hi)
        affine_vector[val,:16] = affine_valid
        np.savez(OUT / f'calibration_seed{seed}.npz', slope=slope, offset=offset, minimum=lo, maximum=hi)
        all_vectors[seed] = {'baseline': baseline, 'native_dimensions': geom_vector, 'affine_calibration': affine_vector}
        stats = {}
        for name, vector in all_vectors[seed].items():
            stats[name] = {'nmae': float((np.abs(vector[val,:16] - m) / iqr).mean()),
                           'macro_f1': metrics(labels[val], classify(head, vector[val]), classes)['macro_f1']}
        all_stats[seed] = stats
        print(seed, stats, flush=True)
    means = {name:{key:float(np.mean([v[name][key] for v in all_stats.values()])) for key in ('nmae','macro_f1')}
             for name in stats}
    base = means['baseline']
    passing = [name for name,v in means.items() if name != 'baseline' and v['nmae'] <= .95 * base['nmae']
               and v['macro_f1'] >= base['macro_f1'] - .005]
    winner = min(passing, key=lambda name:means[name]['nmae']) if passing else None
    frozen = {'source_valid': means, 'per_seed': all_stats, 'winner': winner, 'min_relative_error_improvement': .05,
              'max_source_f1_loss': .005}
    write_json(OUT / 'selection.json', frozen)
    print('selection', frozen['winner'], flush=True)
    if winner is None:
        return
    frames, result = [], {}
    for seed, vectors in all_vectors.items():
        rows = frame.loc[dev,['ROI','day_group','class']].assign(seed=seed)
        rows['baseline'] = classify(head,vectors['baseline'][dev])
        rows['selected'] = classify(head,vectors[winner][dev])
        result[seed] = {k: metrics(labels[dev],rows[k],classes) for k in ('baseline','selected')}
        frames.append(rows)
    result = {'winner': winner, 'seeds': result,
              'macro_f1': {k:float(np.mean([v[k]['macro_f1'] for v in result.values()])) for k in ('baseline','selected')},
              'paired_delta_95': paired_interval(pd.concat(frames),'selected','baseline',classes),
              'reserved_test_evaluated': False, 'da_flowcam_evaluated': False}
    pd.concat(frames).to_csv(OUT / 'development_predictions.csv',index=False)
    write_json(OUT / 'development_metrics.json', result)
    print('development', result['macro_f1'], flush=True)


if __name__ == '__main__':
    refine()
