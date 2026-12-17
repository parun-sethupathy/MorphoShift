"""Replay the published IFCB extractor, then compare same-crop measurements."""

import hashlib
import importlib.util
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic
import zipfile

import joblib
import numpy as np
import pandas as pd
from PIL import Image

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
EXTERNAL = RUNS / '045_external_redsea'
PRIOR = RUNS / '044_noise_robustness'
VENDOR = OUT / 'vendor'
for item in ('ifcb-features-1.0.0', 'phasepack-1.6.1', 'fft-wheel'):
    sys.path.insert(0, str(VENDOR / item))
from ifcb_features import RoiFeatures, compute_features

CONCEPTS = ['Area', 'Eccentricity', 'Solidity', 'numBlobs', 'MinorAxisLength', 'Extent']
LOG = [0, 3, 4]
PUBLISHED = 'ifcbdata-redsea-steinsdottir'


def digest(path, method='sha256'):
    with path.open('rb') as f:
        return hashlib.file_digest(f, method).hexdigest()


def write(path, data):
    temporary = path.with_name(path.name + '.tmp')
    if isinstance(data, pd.DataFrame):
        data.to_csv(temporary, index=False)
    else:
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def measure_batch(batch):
    archive, paths, slim = batch
    result = []
    with zipfile.ZipFile(archive) as z:
        for path in paths:
            try:
                with z.open(path) as f, Image.open(f) as image:
                    pixels = np.asarray(image)
                if pixels.ndim != 2 or pixels.dtype != np.uint8:
                    raise ValueError('Expected original 8-bit grayscale pixels')
                if slim:
                    roi = RoiFeatures(pixels)
                    if not roi.num_blobs:
                        raise ValueError('No valid segmented particle')
                    b = roi.blobs[0]
                    v = [b.area, b.eccentricity, b.solidity, roi.num_blobs, b.minor_axis_length, b.extent]
                else:
                    _, entries = compute_features(pixels)
                    values = dict(entries)
                    v = [float(values[k]) for k in CONCEPTS]
                if not np.isfinite(v).all() or v[0] <= 0 or v[3] <= 0 or v[4] <= 0:
                    raise ValueError('No valid segmented particle')
                if not all(0 <= v[j] <= 1 for j in (1, 2, 5)):
                    raise ValueError('Geometry ratio outside its range')
                result.append([*v, ''])
            except (ValueError, ArithmeticError, IndexError, OSError, KeyError, TypeError) as e:
                result.append([*[np.nan] * len(CONCEPTS), f'{type(e).__name__}: {e}'])
    return result


def extract(archive, rows, path_col, id_col, name, slim=False):
    path = OUT / f'{name}_extraction.csv'
    if path.exists():
        frame = pd.read_csv(path, keep_default_na=False, na_values=['NaN'], float_precision='round_trip')
        np.testing.assert_array_equal(frame[id_col], rows[id_col])
        frame[CONCEPTS] = frame[CONCEPTS].apply(pd.to_numeric, errors='coerce')
        return frame
    start = monotonic()
    paths = rows[path_col].tolist()
    chunk = max(24, min(128, (len(paths) + 3) // 4))
    jobs = [(archive, paths[i:i + chunk], slim) for i in range(0, len(paths), chunk)]
    records = []
    batches = OUT / f'{name}_batches'
    batches.mkdir(exist_ok=True)
    ids = rows[id_col].to_numpy()
    cache = [batches / f'{i:03}.csv' for i in range(len(jobs))]
    with ProcessPoolExecutor(max_workers=4) as pool:
        pending = iter(pool.map(measure_batch, [job for job, p in zip(jobs, cache) if not p.exists()]))
        for i, p in enumerate(cache):
            batch_ids = ids[i * chunk:(i + 1) * chunk]
            if p.exists():
                frame = pd.read_csv(p, keep_default_na=False, na_values=['NaN'], float_precision='round_trip')
                np.testing.assert_array_equal(frame[id_col], batch_ids)
                frame[CONCEPTS] = frame[CONCEPTS].apply(pd.to_numeric, errors='coerce')
            else:
                frame = pd.DataFrame(next(pending), columns=[*CONCEPTS, 'failure'])
                frame.insert(0, id_col, batch_ids)
                write(p, frame)
            records.extend(frame.to_dict(orient='records'))
            if len(records) % 1024 == 0:
                print(f'{name}: {len(records)}/{len(paths)}', flush=True)
    frame = pd.DataFrame(records, columns=[id_col, *CONCEPTS, 'failure'])
    write(path, frame)
    print(f'{name}: extracted {len(frame)} crops in {monotonic()-start:.1f}s', flush=True)
    return frame


def replay():
    archive = EXTERNAL / f'{PUBLISHED}.zip'
    feature = EXTERNAL / f'{PUBLISHED}_features.csv'
    hashes = {archive: '9c776e94d5f359c63e4897b1ee1c6e5c',
              feature: '0a2d16aa912fca7d3b58806fb5f2ad3f'}
    if any(digest(p, 'md5') != expected for p, expected in hashes.items()):
        raise ValueError('Red Sea publisher checksum mismatch')
    rows = pd.read_csv(EXTERNAL / 'audit_manifest.csv', usecols=['image', 'label', 'day', 'class', 'path'])
    assert rows.image.is_unique and len(rows) == 3111
    rows['order'] = rows.image.map(lambda roi: hashlib.sha256(f'42:{roi}'.encode()).hexdigest())
    rows = rows.sort_values('order').drop_duplicates(['label', 'day']).groupby('label').head(24).reset_index(drop=True)
    reference = pd.read_csv(feature, usecols=['image', 'class', *CONCEPTS])
    rows = rows.merge(reference, on=['image', 'class'], how='left', validate='one_to_one')
    assert len(rows) == 120 and rows[CONCEPTS].notna().all().all()
    python = extract(archive, rows, 'path', 'image', 'redsea')
    slim = extract(archive, rows, 'path', 'image', 'redsea_six_properties', slim=True)
    np.testing.assert_allclose(python[CONCEPTS], slim[CONCEPTS], rtol=0, atol=0, equal_nan=True)
    np.testing.assert_array_equal(python.failure.eq(''), slim.failure.eq(''))
    matches = np.isclose(python[CONCEPTS], rows[CONCEPTS], atol=1e-9, rtol=1e-8)
    result = {'rows': len(rows), 'days': int(rows.day.nunique()), 'failures': int(python.failure.ne('').sum()),
              'match_counts': dict(zip(CONCEPTS, matches.sum(0).tolist())),
              'joint_matches': int(matches.all(1).sum()), 'passed': bool((matches.mean(0) >= .95).all()),
              'six_property_replay_identical': True,
              'source_sha256': {p.name: digest(p) for p in (VENDOR / 'ifcb-features-v1.0.0.zip',
                                                            VENDOR / 'phasepack-v1.6.1.zip')}}
    write(OUT / 'redsea_pairs.csv', rows.drop(columns='order').merge(
        python, on='image', suffixes=('_published', '_python'), validate='one_to_one'))
    write(OUT / 'replay.json', result)
    print(result, flush=True)
    return result


def med():
    spec = importlib.util.spec_from_file_location('pilot044', PRIOR / 'run.py')
    pilot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pilot)
    from stress import restore
    idx, x, y, _, _, scoring, _, _, _, names, classes = pilot.load_inputs()
    config = json.loads((PRIOR / 'config.json').read_text())
    assert digest(PRIOR / 'manifest.csv') == config['manifest_sha256']
    assert digest(pilot.SOURCE, 'md5') == '545596d0ec137e70b44cdddf5d28bec5'
    manifest = pd.read_csv(PRIOR / 'manifest.csv')
    rows = idx.loc[scoring, ['ROI', 'day_group', 'class', 'archive_path']].reset_index(drop=True)
    assert rows.ROI.tolist() == manifest.loc[manifest.role.eq('scoring'), 'ROI'].tolist()
    assert rows.ROI.is_unique and len(rows) == 7790 and rows.day_group.nunique() == 9
    columns = [names.index(c) for c in CONCEPTS]
    fit = idx.ROI.isin(manifest.loc[manifest.role.eq('fit'), 'ROI']).to_numpy()
    fitting = y[fit][:, columns]
    scale = np.quantile(fitting, .75, axis=0) - np.quantile(fitting, .25, axis=0)
    assert (scale > 0).all()
    target = y[scoring][:, columns]
    matlab = target.copy()
    matlab[:, LOG] = np.expm1(matlab[:, LOG])
    python = extract(pilot.SOURCE, rows, 'archive_path', 'ROI', 'med', slim=True)
    raw = python[CONCEPTS].to_numpy(dtype=float, copy=True)
    converted = raw.copy()
    converted[:, LOG] = np.log1p(converted[:, LOG])
    valid = np.isfinite(converted).all(1)
    days = rows.day_group.to_numpy()
    groups = np.unique(days)
    weights = np.random.default_rng(42).multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=2000)
    grouped_counts = np.array([np.sum(valid & (days == day)) for day in groups])
    denom = weights @ grouped_counts
    if not valid.any() or np.any(denom == 0):
        raise ValueError('No usable paired measurement support for the grouped comparison')
    diff = (converted - target) / scale
    pairs = rows[['ROI', 'day_group', 'class']].copy()
    pairs['failure'] = python.failure
    measures = {}
    by_day = []
    for j, name in enumerate(CONCEPTS):
        d = diff[:, j]
        signed = np.array([d[valid & (days == day)].sum() for day in groups])
        absolute = np.array([np.abs(d[valid & (days == day)]).sum() for day in groups])
        delta = raw[valid, j] - matlab[valid, j]
        measures[name] = {'nmae': float(np.abs(d[valid]).mean()), 'signed_iqr': float(d[valid].mean()),
                          'signed_iqr_95': np.quantile((weights @ signed) / denom, [.025, .975]).tolist(),
                          'nmae_95': np.quantile((weights @ absolute) / denom, [.025, .975]).tolist(),
                          'raw_mae': float(np.abs(delta).mean()), 'raw_signed': float(delta.mean()),
                          'fit_iqr': float(scale[j]),
                          'value_match_rate': float(np.isclose(raw[valid, j], matlab[valid, j],
                                                               atol=1e-9, rtol=1e-8).mean())}
        pairs[f'{name}_matlab'] = matlab[:, j]
        pairs[f'{name}_python'] = raw[:, j]
        for day, n, s, a in zip(groups, grouped_counts, signed, absolute):
            by_day.append({'day_group': day, 'concept': name, 'valid': n,
                           'failures': int((days == day).sum() - n),
                           'signed_iqr': s / n if n else None, 'nmae': a / n if n else None})
    write(OUT / 'med_pairs.csv', pairs)
    write(OUT / 'med_by_day.csv', pd.DataFrame(by_day))
    head = joblib.load(PRIOR / 'matched_ebm.joblib')
    assert list(head.feature_names_in_) == config['schema']
    with np.load(PRIOR / 'clean_scoring.npz', allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache['ROI'], rows.ROI)
        models = [restore(PRIOR / f'noise_seed{s}.pt', 386, 16) for s in pilot.SEEDS]
        x = pilot.forecast(models, cache['features'], cache['filtered'])
    before = head.predict(x)
    previous = pd.read_csv(PRIOR / 'clean_predictions.csv')
    np.testing.assert_array_equal(previous.ROI, rows.ROI)
    np.testing.assert_array_equal(previous.noise_trained, before)
    x = x[valid]
    truth, groups = rows['class'].to_numpy()[valid], days[valid]
    before = before[valid]
    correct = before == truth
    decisions = pairs.loc[valid, ['ROI', 'day_group', 'class']].copy()
    decisions['unedited'] = before
    result = {'unedited': pilot.metrics(truth, before, classes)}
    for name, replacement in (('matlab', target[valid, 1]), ('python', converted[valid, 1])):
        modified = x.copy()
        modified[:, columns[1]] = replacement
        after = head.predict(modified)
        good = after == truth
        info = pilot.metrics(truth, after, classes)
        fixed, broken = int((~correct & good).sum()), int((correct & ~good).sum())
        info.update(fixed=fixed, broken=broken, net_fixed=fixed-broken,
                    vs_unedited_f1_95=pilot.interval(truth, before, after, groups, classes))
        decisions[name] = after
        result[name] = info
    write(OUT / 'med_edit_predictions.csv', decisions)
    return {'rows': len(rows), 'valid': int(valid.sum()), 'failures': int((~valid).sum()),
            'measurements': measures, 'edit': result,
            'edit_disagreement': int(decisions.matlab.ne(decisions.python).sum()),
            'python_minus_matlab_f1_95': pilot.interval(truth, decisions.matlab.to_numpy(),
                                                       decisions.python.to_numpy(), groups, classes)}


if __name__ == '__main__':
    from importlib.metadata import version
    result = replay()
    if '--replay-only' not in sys.argv:
        if not result['passed']:
            raise SystemExit('Published-value replay gate failed')
        write(OUT / 'metrics.json', {'redsea': result, 'med': med(),
              'packages': {p: version(p) for p in ('numpy', 'scipy', 'scikit-image', 'Pillow', 'pyFFTW')},
              'run_sha256': digest(Path(__file__)), 'reserved_test_evaluated': False, 'da_flowcam_evaluated': False})
