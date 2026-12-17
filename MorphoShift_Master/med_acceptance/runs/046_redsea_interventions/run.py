"""Audit measured-concept replacements on the existing Red Sea slice."""

import importlib.util
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score
from torchvision.models import Swin_T_Weights

OUT = Path(__file__).resolve().parent
EXTERNAL = OUT.parent / '045_external_redsea'
spec = importlib.util.spec_from_file_location('redsea045', EXTERNAL / 'run.py')
redsea = importlib.util.module_from_spec(spec)
spec.loader.exec_module(redsea)
CONCEPTS = redsea.CONCEPTS
MODES = ('clean', 'noise03')
MODELS = ('clean', 'noise')


def replace(vector, measured, valid, columns, selected):
    eligible = valid[:, selected].all(axis=1)
    row = np.flatnonzero(eligible)
    revised = vector.copy()
    revised[np.ix_(row, columns[selected])] = measured[np.ix_(row, selected)]
    return revised, eligible


def fixture():
    vector = np.arange(15, dtype=float).reshape(3, 5)
    measured = np.array([[100., 200.], [101., np.nan], [102., 202.]])
    valid = np.isfinite(measured)
    cols = np.array([3, 1])
    joint, eligible = replace(vector, measured, valid, cols, np.array([0, 1]))
    single, _ = replace(vector, measured, valid, cols, np.array([0]))
    expected = np.array([[0., 200., 2., 100., 4.], [5., 6., 7., 8., 9.], [10., 202., 12., 102., 14.]])
    np.testing.assert_array_equal(eligible, [True, False, True])
    np.testing.assert_array_equal(joint, expected)
    np.testing.assert_array_equal(single[:, 3], [100., 101., 102.])
    np.testing.assert_array_equal(single[:, [0, 1, 2, 4]], vector[:, [0, 1, 2, 4]])
    np.testing.assert_array_equal(vector, np.arange(15).reshape(3, 5))


def results(truth, before, after, days, classes, interval):
    correct, revised = before == truth, after == truth
    fixed, broken = ~correct & revised, correct & ~revised
    net = fixed.astype(int) - broken.astype(int)
    base_f1 = f1_score(truth, before, labels=classes, average='macro', zero_division=0)
    edit_f1 = f1_score(truth, after, labels=classes, average='macro', zero_division=0)
    info = {
        'macro_f1_before': float(base_f1), 'macro_f1_after': float(edit_f1),
        'macro_f1_change': float(edit_f1 - base_f1),
        'accuracy_before': float(correct.mean()), 'accuracy_after': float(revised.mean()),
        'fixed': int(fixed.sum()), 'broken': int(broken.sum()), 'net_fixed': int(net.sum()),
        'changed_to_other_wrong': int((~correct & ~revised & (before != after)).sum()),
        'recall_after': dict(zip(classes.tolist(), recall_score(truth, after, labels=classes, average=None).tolist())),
    }
    if interval:
        info['macro_f1_change_95'] = redsea.paired(truth, before, after, days, classes)
        _, group = np.unique(days, return_inverse=True)
        n = group.max() + 1
        weights = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=2000)
        day_net = np.bincount(group, weights=net)
        info['net_fixed_fraction_95'] = np.quantile((weights @ day_net) / (weights @ np.bincount(group)), [.025, .975]).tolist()
    return info


def main():
    fixture()
    if shutil.disk_usage(OUT).free < 10 * 1024**3:
        raise RuntimeError('Below 10 GiB free')
    pilot, prior = redsea.pilot, redsea.PRIOR
    audited = json.loads((EXTERNAL / 'audit.json').read_text())
    for name, checksum in audited['files'].items():
        if 'md5:' + pilot.digest(EXTERNAL / name, 'md5') != checksum:
            raise ValueError(f'External checksum mismatch for {name}')
    rows = pd.read_csv(EXTERNAL / 'audit_manifest.csv', usecols=['image', 'day', 'label', 'path', 'class', *CONCEPTS])
    feature = pd.read_csv(EXTERNAL / f'{redsea.PREFIX}_features.csv', usecols=['image', 'class', *CONCEPTS])
    chosen = feature.loc[feature.image.isin(rows.image)].set_index('image')
    if len(rows) != audited['rows'] or not rows.image.is_unique or not chosen.index.is_unique:
        raise ValueError('External cohort or feature join changed')
    source = chosen.loc[rows.image].reset_index()
    pd.testing.assert_frame_equal(rows[source.columns], source)
    if not rows.label.equals(rows['class'].map(redsea.LABELS)):
        raise ValueError('Label mapping changed')
    raw = source.loc[:, CONCEPTS].to_numpy(dtype=float, copy=True)
    valid = np.isfinite(raw) & (raw >= 0)
    for j, name in enumerate(CONCEPTS):
        if name in redsea.LOG:
            valid[:, j] &= raw[:, j] > 0
            raw[valid[:, j], j] = np.log1p(raw[valid[:, j], j])
        else:
            valid[:, j] &= raw[:, j] <= 1
    previous = json.loads((EXTERNAL / 'metrics.json').read_text())
    if valid.sum(0).tolist() != [previous['valid_concept_pairs'][k] for k in CONCEPTS]:
        raise ValueError('Measurement validity differs from run 045')
    config = json.loads((prior / 'config.json').read_text())
    head = joblib.load(prior / 'matched_ebm.joblib')
    if list(head.feature_names_in_) != config['schema']:
        raise ValueError('Frozen EBM schema changed')
    columns = np.array([config['schema'].index(k) for k in CONCEPTS])
    models = {k: [redsea.restore(prior / f'{k}_seed{s}.pt', 386, 16) for s in pilot.SEEDS] for k in MODELS}
    net = pilot.encoder().features[:6].eval()
    transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
    truth, days = rows.label.to_numpy(), rows.day.to_numpy()
    classes = np.unique(truth)
    records = {}
    for mode in MODES:
        old = pd.read_csv(EXTERNAL / f'{mode}_predictions.csv')
        pd.testing.assert_frame_equal(rows[['image', 'day', 'label']], old[['image', 'day', 'label']])
        vectors, flag = redsea.vectors(rows, net, transform, models, config['noise_threshold'], mode)
        if flag != previous['modes'][mode]['filter_flag_rate']:
            raise ValueError(f'Preprocessing differs from run 045 for {mode}')
        saved = old.copy()
        records[mode] = {}
        for k in MODELS:
            v = vectors[k]
            if v.shape != (len(rows), len(config['schema'])) or not np.isfinite(v).all():
                raise ValueError(f'Invalid predicted concept matrix for {mode} / {k}')
            before = redsea.predict(head, v)
            np.testing.assert_array_equal(before, old[k].to_numpy(), err_msg=f'Baseline mismatch for {mode} / {k}')
            records[mode][k] = {}
            for name in ('joint', *CONCEPTS):
                joint = name == 'joint'
                selected = np.arange(len(CONCEPTS)) if joint else np.array([CONCEPTS.index(name)])
                revised, eligible = replace(v, raw, valid, columns, selected)
                after = redsea.predict(head, revised)
                info = results(truth, before, after, days, classes, joint)
                info['eligible_images'] = int(eligible.sum())
                info['values_changed'] = int(np.count_nonzero(revised != v))
                records[mode][k][name] = info
                saved[f'{k}_{name}'] = after
                if joint:
                    print(mode, k, 'joint', info, flush=True)
        saved.to_csv(OUT / f'{mode}_paired.csv', index=False)
        pilot.write_json(OUT / f'{mode}_metrics.json', records[mode])
    primary = records['clean']['noise']['joint']
    favorable = primary['net_fixed'] > 0 and primary['macro_f1_change'] > 0
    pilot.write_json(OUT / 'metrics.json', {
        'rows': len(rows), 'days': int(rows.day.nunique()), 'modes': records,
        'primary_favorable': favorable,
        'primary_clear_positive': favorable and primary['macro_f1_change_95'][0] > 0 and primary['net_fixed_fraction_95'][0] > 0,
        'inputs_sha256': {str(path.relative_to(OUT.parent)): pilot.digest(path) for path in (
            EXTERNAL / 'audit_manifest.csv', EXTERNAL / 'clean_predictions.csv', EXTERNAL / 'noise03_predictions.csv',
            prior / 'config.json', prior / 'matched_ebm.joblib',
            *(prior / f'{k}_seed{s}.pt' for k in MODELS for s in pilot.SEEDS),
        )},
        'reserved_test_evaluated': False, 'da_flowcam_evaluated': False,
    })


if __name__ == '__main__':
    main()
