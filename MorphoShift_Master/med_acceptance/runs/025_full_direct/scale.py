"""Check whether more source examples improve the direct-measurement CBM."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
sys.path.insert(0, str(RUNS / '023_grid_swin'))
from evaluate import SEEDS, manifest, metrics, paired_interval, prior
from extract import digest, write_json
from grid_models import classify, fit_projection, project


def load_inputs():
    pooled = RUNS / '008_image_pilot'
    tuned = RUNS / '022_additive_tuning'
    source_config = json.loads((pooled / 'config.json').read_text())
    tune_config = json.loads((tuned / 'config.json').read_text())
    idx = pd.read_csv(pooled / 'feature_index.csv', usecols=['ROI','class','role','day_group','archive_path'])
    x = np.load(pooled / 'features.npy', allow_pickle=False).astype(np.float32)
    if x.shape != (36983,386) or not np.isfinite(x).all() or idx.ROI.duplicated().any():
        raise ValueError('Unexpected feature cache')
    split = digest(prior.SPLIT)
    if split != source_config['split_sha256'] or split != tune_config['source'][prior.SPLIT.name]:
        raise ValueError('Split hash changed')
    for name in ('FeaturesV2.zip','FeaturesV4.zip'):
        if digest(prior.DATA_ROOT / name) != tune_config['source'][name]:
            raise ValueError(f'Feature hash changed: {name}')
    grid = RUNS / '021_layered_grid/grid_measurements.csv'
    if digest(grid) != tune_config['grid_sha256']:
        raise ValueError('Grid measurement CSV changed')
    features = prior.join_selected()
    if set(features.ROI) != set(idx.ROI):
        raise ValueError('Cache ROI coverage differs from frozen train and development')
    join = idx.merge(features, on=['ROI','class','role','day_group'], how='left', validate='one_to_one')
    join = join.merge(pd.read_csv(grid,float_precision='round_trip'), on='ROI', how='left', validate='one_to_one')
    if join.ROI.tolist() != idx.ROI.tolist():
        raise ValueError('Cache order changed')
    head_path = tuned / 'selected_ebm.joblib'
    head = joblib.load(head_path)
    names = list(head.feature_names_in_)
    if names != tune_config['concepts']:
        raise ValueError('Unexpected concept head')
    y = prior.feature_matrix(join,names)
    sample = manifest()
    valid_days = set(sample.loc[sample.role.eq('source_valid'),'day_group'])
    train = idx.role.eq('train').to_numpy()
    dev = idx.role.eq('development').to_numpy()
    valid = train & idx.day_group.isin(valid_days).to_numpy()
    inner = train & ~valid
    small = idx.ROI.isin(sample.loc[sample.role.eq('source_train'),'ROI']).to_numpy()
    if np.any(small & ~inner) or int(small.sum()) != 4000 or valid_days != set(idx.loc[valid,'day_group']):
        raise ValueError('Source training/validation groups overlap or differ')
    labels = idx['class'].to_numpy()
    classes = sorted(set(labels[train]))
    if set(labels[valid]) != set(classes) or set(labels[inner]) != set(classes):
        raise ValueError('Class coverage differs in source-only selection')
    return idx, x, y, train, dev, valid, inner, small, head, names, classes


def main():
    idx, x, y, train, dev, valid, inner, small, head, names, classes = load_inputs()
    labels = idx['class'].to_numpy()
    pooled = RUNS / '008_image_pilot'
    head_path = RUNS / '022_additive_tuning/selected_ebm.joblib'
    valid_days = set(idx.loc[valid,'day_group'])
    split = digest(prior.SPLIT)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    choices = {'mlp': (384,'mlp'), 'mlp_dims': (386,'mlp'), 'linear_dims': (386,'linear')}
    iqr = np.quantile(y[inner,:16], .75,axis=0) - np.quantile(y[inner,:16], .25,axis=0)
    if np.any(iqr <= 0):
        raise ValueError('Zero concept IQR')
    scores = {}
    for kind, (width, mode) in choices.items():
        scores[kind] = []
        for seed in SEEDS:
            projected = fit_projection(x[inner,:width], y[inner,:16], seed, mode, device)
            pred = project(projected, x[valid,:width], device)
            scores[kind].append(float((np.abs(pred - y[valid,:16]) / iqr).mean()))
        print(kind, scores[kind], flush=True)
    winner = min(scores,key=lambda k:np.mean(scores[k]))
    write_json(OUT / 'frozen_selection.json', {'winner':winner, 'source_validation_nmae':scores,
               'held_out_station_days':sorted(valid_days), 'n_inner':int(inner.sum()), 'n_valid':int(valid.sum()),
               'feature_cache_sha256':digest(pooled / 'features.npy'), 'feature_index_sha256':digest(pooled / 'feature_index.csv'),
               'head_sha256':digest(head_path), 'split_sha256':split, 'source_rows':int(train.sum())})
    width, mode = choices[winner]
    oracle = classify(head, y[dev])
    baseline = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight='balanced',max_iter=1000,random_state=42))
    baseline.fit(x[train],labels[train])
    image_only = baseline.predict(x[dev])
    result = {'winner':winner,'oracle':metrics(labels[dev],oracle,classes),'image_only':metrics(labels[dev],image_only,classes),
              'seeds':{}, 'reserved_test_evaluated':False, 'da_flowcam_evaluated':False}
    rows = []
    iqr = np.quantile(y[train,:16],.75,axis=0) - np.quantile(y[train,:16],.25,axis=0)
    for seed in SEEDS:
        predictions = idx.loc[dev,['ROI','class','day_group']].assign(seed=seed,oracle=oracle,image_only=image_only)
        per_seed = {}
        for name, mask in (('small',small),('full',train)):
            fitted = fit_projection(x[mask,:width], y[mask,:16], seed, mode, device)
            concepts = project(fitted,x[dev,:width],device)
            vector = np.column_stack((concepts,y[dev,16:]))
            pred = classify(head,vector)
            predictions[name] = pred
            correct = labels[dev] == pred
            oracle_correct = labels[dev] == oracle
            per_seed[name] = {**metrics(labels[dev],pred,classes),
                             'concept_nmae':dict(zip(names[:16],(np.abs(concepts-y[dev,:16])/iqr).mean(axis=0).tolist())),
                             'replace_corrected':int((~correct & oracle_correct).sum()),
                             'replace_broken':int((correct & ~oracle_correct).sum())}
            if name == 'full':
                state = {**fitted,'network':{k:v.cpu() for k,v in fitted['network'].state_dict().items()}}
                torch.save(state,OUT / f'{winner}_seed{seed}.pt')
                np.savez(OUT / f'concepts_seed{seed}.npz', ROI=idx.loc[dev,'ROI'].to_numpy(dtype='U'), predicted=vector)
        result['seeds'][seed] = per_seed
        rows.append(predictions)
        print(seed, {k:round(v['macro_f1'],4) for k,v in per_seed.items()}, flush=True)
    table = pd.concat(rows)
    table.to_csv(OUT / 'development_predictions.csv',index=False)
    result['macro_f1'] = {k:float(np.mean([v[k]['macro_f1'] for v in result['seeds'].values()])) for k in ('small','full')}
    result['paired_full_minus_small_95'] = paired_interval(table,'full','small',classes)
    result['within_10_points_image_only'] = result['macro_f1']['full'] >= result['image_only']['macro_f1'] - .10
    write_json(OUT / 'development_metrics.json', result)
    print('full summary',result['macro_f1'],'image-only',result['image_only']['macro_f1'],flush=True)


if __name__ == '__main__':
    main()
