"""Compare existing image representations with the same concept head and source days."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / '025_full_direct'))
from scale import load_inputs, manifest, SEEDS, fit_projection, project, write_json
from evaluate import load_cache
from extract import SAMPLE, digest


def main():
    index, mid, targets, *_ = load_inputs()
    sample = manifest()
    order = pd.Index(index.ROI).get_indexer(sample.ROI)
    if (order < 0).any():
        raise ValueError('Pilot ROI missing from full cache')
    raw_order = pd.read_csv(SAMPLE, usecols=['ROI'])
    clip_order = pd.Index(raw_order.ROI).get_indexer(sample.ROI)
    clip_dir = OUT.parent / '016_clip_adapter_seed42'
    config = json.loads((clip_dir / 'config.json').read_text())
    if config['sample_sha256'] != digest(SAMPLE) or (clip_order < 0).any():
        raise ValueError('CLIP cache does not match the sample')
    clip = np.load(clip_dir / 'embeddings.npy',allow_pickle=False)[clip_order].astype(np.float32)
    whole = load_cache('clean', sample.ROI)['whole'].astype(np.float32)
    dims = mid[order,384:]
    embeddings = {'swin_mid':mid[order], 'swin_full':np.column_stack((whole,dims)),
                  'clip':np.column_stack((clip,dims)), 'swin_mid_plus_clip':np.column_stack((mid[order],clip))}
    y = targets[order,:16]
    train = sample.role.eq('source_train').to_numpy()
    valid = sample.role.eq('source_valid').to_numpy()
    iqr = np.quantile(y[train],.75,axis=0)-np.quantile(y[train],.25,axis=0)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    scores = {}
    for name, features in embeddings.items():
        center = features[train].mean(axis=0)
        scale = np.maximum(features[train].std(axis=0),1e-6)
        x = (features-center)/scale
        scores[name] = []
        for seed in SEEDS:
            model = fit_projection(x[train],y[train],seed,'mlp',device)
            error = np.abs(project(model,x[valid],device)-y[valid])/iqr
            scores[name].append(float(error.mean()))
        print(name,scores[name],flush=True)
    baseline = np.array(scores['swin_mid'])
    choices = [k for k,r in scores.items() if np.mean(r) <= .97*baseline.mean() and np.sum(np.array(r)<baseline)>=2]
    winner = min(choices,key=lambda k:np.mean(scores[k])) if choices else None
    write_json(OUT / 'selection.json', {'winner':winner,'source_valid_nmae':scores,
               'min_relative_improvement':.03,'sample_sha256':digest(SAMPLE),'scored_development':False})
    print('winner',winner,flush=True)


if __name__ == '__main__':
    main()
