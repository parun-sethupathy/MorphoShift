"""Choose small additive EBM changes on training station-days only."""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
GRID = HERE.parent / '021_layered_grid'
sys.path.insert(0, str(HERE.parent / '020_concept_repair'))
import concept_repair as prior

SETTINGS = {
    'baseline': (200, 1024, 1.0),
    'rounds400': (400, 1024, 1.0),
    'rounds800': (800, 1024, 1.0),
    'bins256': (400, 256, 1.0),
    'weight075': (400, 1024, .75),
}
MIN_CV_GAIN = .0047
GATE = .867


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def inputs():
    if shutil.disk_usage(HERE).free < 10 * 2**30:
        raise RuntimeError('Below the 10 GiB disk floor')
    source = read(GRID / 'config.json')
    for name, expected in source['source_sha256'].items():
        paths = {prior.SPLIT.name: prior.SPLIT, prior.SAMPLE.name: prior.SAMPLE}
        if prior.sha256(paths.get(name, prior.DATA_ROOT / name)) != expected:
            raise ValueError(f'Frozen input hash changed: {name}')
    path = GRID / 'grid_measurements.csv'
    measured = pd.read_csv(path, float_precision='round_trip')
    names = source['concepts']
    data = prior.join_selected()
    if set(data.ROI) != set(measured.ROI) or list(measured.columns) != ['ROI', *names[-3:]]:
        raise ValueError('Grid CSV does not match the frozen ROI and feature schema')
    data = data.merge(measured, on='ROI', how='left', sort=False, validate='one_to_one')
    train = data.role.eq('train').to_numpy()
    if (int(train.sum()), int((~train).sum())) != (27385, 9598):
        raise ValueError('Unexpected partition counts')
    if set(data.loc[train, 'day_group']) & set(data.loc[~train, 'day_group']):
        raise ValueError('Station-day overlap')
    config = {'source': source['source_sha256'], 'grid_sha256': prior.sha256(path),
              'script_sha256': prior.sha256(Path(__file__)), 'concepts': names,
              'group': 'station-day', 'folds': 3, 'seed': 42, 'settings': {k:list(v) for k,v in SETTINGS.items()},
              'min_cv_gain': MIN_CV_GAIN, 'gate': GATE}
    target = HERE / 'config.json'
    if target.exists() and read(target) != config:
        raise ValueError('Run configuration changed')
    write(target, config)
    return data, prior.feature_matrix(data, names), train, names


def fit(name, names, x, labels):
    rounds, bins, power = SETTINGS[name]
    counts = labels.value_counts()
    weights = labels.map(counts).to_numpy(dtype=float) ** -power
    weights /= weights.mean()
    model = ExplainableBoostingClassifier(feature_names=names, interactions=0, outer_bags=1, inner_bags=0,
                                          max_rounds=rounds, max_bins=bins, early_stopping_rounds=20,
                                          n_jobs=4, random_state=42)
    model.fit(x, labels.to_numpy(), sample_weight=weights)
    return model


def cv(name, data, x, train, names):
    path = HERE / f'cv_{name}.json'
    result = read(path) if path.exists() else {'folds': {}}
    source = data.loc[train].reset_index(drop=True)
    x = x[train]
    y = source['class']
    groups = source.day_group
    classes = sorted(y.unique())
    fold_splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    fold_pairs = list(fold_splitter.split(x, y, groups))
    if sorted(np.concatenate([b for _, b in fold_pairs]).tolist()) != list(range(len(y))):
        raise ValueError('Training fold coverage is invalid')
    predictions = np.empty(len(y), dtype=object)
    for k, (a, b) in enumerate(fold_pairs):
        if set(groups.iloc[a]) & set(groups.iloc[b]) or set(y.iloc[b]) != set(classes) or set(y.iloc[a]) != set(classes):
            raise ValueError(f'Invalid station-day or class coverage in fold {k}')
        fold = str(k)
        if fold not in result['folds']:
            start = time.perf_counter()
            model = fit(name, names, x[a], y.iloc[a])
            pred = model.predict(x[b]).tolist()
            result['folds'][fold] = {'validation_groups': sorted(groups.iloc[b].unique()),
                                     'macro_f1': f1_score(y.iloc[b], pred, labels=classes, average='macro'),
                                     'prediction': pred, 'seconds': time.perf_counter()-start,
                                     'best_iterations': model.best_iteration_.tolist()}
            write(path, result)
            print(name, 'fold', k, result['folds'][fold]['macro_f1'], flush=True)
        predictions[b] = result['folds'][fold]['prediction']
    result['pooled_macro_f1'] = f1_score(y, predictions, labels=classes, average='macro')
    write(path, result)
    print(name, 'pooled', result['pooled_macro_f1'], flush=True)


def select():
    base = read(HERE / 'cv_baseline.json')
    rows = []
    for name in SETTINGS:
        path = HERE / f'cv_{name}.json'
        if name == 'baseline' or not path.exists():
            continue
        run = read(path)
        if 'pooled_macro_f1' not in run:
            continue
        delta = run['pooled_macro_f1'] - base['pooled_macro_f1']
        wins = sum(run['folds'][f]['macro_f1'] > base['folds'][f]['macro_f1'] for f in base['folds'])
        rows.append({'name': name, 'macro_f1': run['pooled_macro_f1'], 'gain': delta, 'folds_improved': wins})
    eligible = [row for row in rows if row['gain'] >= MIN_CV_GAIN and row['folds_improved'] >= 2]
    winner = max(eligible, key=lambda row: row['macro_f1'])['name'] if eligible else None
    return {'baseline_macro_f1': base['pooled_macro_f1'], 'candidates': rows, 'winner': winner}


def final(data, x, train, names):
    result_path = HERE / 'development_metrics.json'
    if result_path.exists():
        raise RuntimeError('This run already scored the frozen candidate on development')
    selection = select()
    if selection['winner'] is None:
        raise RuntimeError('No candidate qualified on training station-days')
    path = HERE / 'frozen_selection.json'
    if path.exists() and read(path) != selection:
        raise ValueError('Frozen candidate selection changed')
    write(path, selection)
    name = selection['winner']
    dev = data.loc[~train, ['ROI', 'class', 'day_group']].copy()
    labels = data.loc[train, 'class']
    model = fit(name, names, x[train], labels)
    dev['prediction'] = model.predict(x[~train])
    scores = prior.scores(dev['class'], dev.prediction, labels.value_counts().index.tolist())
    previous = read(GRID / 'gate_metrics.json')['models']['19_concepts']['macro_f1']
    result = {'candidate': name, 'previous_macro_f1': previous, 'target': GATE,
              'passed': scores['macro_f1'] >= GATE, 'reserved_test_evaluated': False,
              'da_flowcam_evaluated': False, **scores}
    dev.to_csv(HERE / 'development_predictions.csv', index=False)
    joblib.dump(model, HERE / 'selected_ebm.joblib')
    write(result_path, result)
    print('development', name, scores['macro_f1'], 'pass', result['passed'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['cv', 'select', 'final'])
    parser.add_argument('candidates', nargs='*', choices=list(SETTINGS))
    args = parser.parse_args()
    if args.stage == 'select':
        print(json.dumps(select(), indent=2))
    else:
        inputs_ = inputs()
        if args.stage == 'cv':
            for candidate in args.candidates:
                cv(candidate, *inputs_)
        else:
            final(*inputs_)
