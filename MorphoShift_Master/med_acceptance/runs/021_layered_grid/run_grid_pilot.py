"""Run the measured-concept gate before starting any learned grid stages."""

import hashlib
import json
import shutil
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from interpret.glassbox import ExplainableBoostingClassifier

from grid_measurements import NAMES, measure

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / '020_concept_repair'
sys.path.insert(0, str(PRIOR))
import concept_repair as prior

FLOOR = 10 * 2**30
CACHE_LIMIT = 2 * 2**30
GATE = .867
IMAGE_MD5 = '545596d0ec137e70b44cdddf5d28bec5'
ARCHIVE = prior.DATA_ROOT / 'IFCB_images.zip'
_zip = None


def write_json(name, content):
    path = HERE / name
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(content, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def disk_check():
    if shutil.disk_usage(HERE).free < FLOOR:
        raise RuntimeError('Below the 10 GiB free disk floor')
    if sum(p.stat().st_size for p in HERE.rglob('*') if p.is_file()) > CACHE_LIMIT:
        raise RuntimeError('Run directory exceeds the 2 GiB cache limit')


def provenance():
    disk_check()
    audit = json.loads((PRIOR / 'candidate_audit.json').read_text(encoding='utf-8'))
    frozen = json.loads((PRIOR / 'frozen_concepts.json').read_text(encoding='utf-8'))
    if frozen['additions'] != audit['proposed_retained'] or frozen['split_sha256'] != audit['split_sha256']:
        raise ValueError('Prior concept freeze does not match its audit')
    paths = {prior.SPLIT: audit['split_sha256'], prior.SAMPLE: audit['sample_sha256'],
             **{prior.DATA_ROOT / name: value for name, value in audit['source_zip_sha256'].items()}}
    for path, expected in paths.items():
        if prior.sha256(path) != expected:
            raise ValueError(f'SHA-256 mismatch for {path.name}')
    with ARCHIVE.open('rb') as handle:
        if hashlib.file_digest(handle, 'md5').hexdigest() != IMAGE_MD5:
            raise ValueError('Image archive differs from verified Zenodo checksum')
    names = [*prior.OLD_V4, *prior.OLD_V2, *frozen['additions']]
    if len(names) != 16:
        raise ValueError('Expected the frozen 16 concepts')
    write_json('config.json', {
        'source_sha256': {p.name: h for p, h in paths.items()}, 'image_zip_md5': IMAGE_MD5,
        'code_sha256': {p.name: prior.sha256(p) for p in (Path(__file__), HERE / 'grid_measurements.py')},
        'image_index_sha256': prior.sha256(HERE.parent / '004_image_manifest.csv'),
        'concepts': [*names, *NAMES], 'gate': GATE, 'train_rows': 27385, 'development_rows': 9598,
        'reserved_test_evaluated': False, 'da_flowcam_evaluated': False,
    })
    return names


def init_archive():
    global _zip
    _zip = zipfile.ZipFile(ARCHIVE)


def measure_member(record):
    roi, path = record
    with _zip.open(path) as handle, Image.open(handle) as image:
        return roi, *measure(image).image_values.tolist()


def measure_dataset(data):
    index = pd.read_csv(HERE.parent / '004_image_manifest.csv',
                        usecols=['ROI', 'archive_path', 'archive_class', 'index_class_match'])
    index = index[index.ROI.isin(data.ROI)]
    selected = data[['ROI', 'class', 'role']].merge(index, on='ROI', how='left', validate='one_to_one')
    if (selected.archive_path.isna().any() or not selected.index_class_match.eq(True).all()
            or not selected['class'].eq(selected.archive_class).all()):
        raise ValueError('Image paths or labels do not match selected ROIs')
    train = selected.loc[selected.role.eq('train')]
    probe = train.sample(n=256, random_state=42).ROI.tolist()
    order = selected.set_index('ROI').loc[probe].reset_index()
    order = pd.concat((order, selected.loc[~selected.ROI.isin(probe)]), ignore_index=True)
    entries = list(order[['ROI', 'archive_path']].itertuples(index=False, name=None))
    rows = []
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=4, initializer=init_archive) as pool:
        for begin in range(0, len(entries), 1024):
            end = 256 if begin == 0 else begin
            # Measure the source-only probe before starting the remaining corpus.
            for a, b in ((begin, end), (end, min(begin + 1024, len(entries)))):
                if b <= a:
                    continue
                rows.extend(pool.map(measure_member, entries[a:b], chunksize=16))
                disk_check()
                elapsed = time.perf_counter() - start
                projected = elapsed * len(entries) / len(rows)
                print(f'Measured {len(rows)}/{len(entries)} images, {elapsed:.1f}s elapsed', flush=True)
                write_json('measurement_progress.json', {'rows': len(rows), 'elapsed_seconds': elapsed,
                                                         'projected_seconds': projected})
                if projected > 12 * 3600:
                    raise RuntimeError('Measurement exceeds the 12-hour projection')
    frame = pd.DataFrame(rows, columns=['ROI', *NAMES])
    frame.to_csv(HERE / 'grid_measurements.csv', index=False)
    return data.merge(frame, on='ROI', validate='one_to_one', how='left', sort=False)


def fit_head(names, train_values, labels):
    counts = labels.value_counts()
    weights = len(labels) / (len(counts) * labels.map(counts).to_numpy())
    model = ExplainableBoostingClassifier(feature_names=list(names), interactions=0, outer_bags=1,
                                          inner_bags=0, max_rounds=200, early_stopping_rounds=20,
                                          n_jobs=4, random_state=42)
    model.fit(train_values, labels.to_numpy(), sample_weight=weights)
    return model


def main():
    if (HERE / 'gate_metrics.json').exists():
        raise SystemExit('Gate is already recorded in this run')
    write_json('status.json', {'stage': 'measurement_gate', 'state': 'running'})
    names = provenance()
    data = measure_dataset(prior.join_selected())
    train, dev = data.role.eq('train'), data.role.eq('development')
    if (int(train.sum()), int(dev.sum())) != (27385, 9598):
        raise ValueError('Unexpected train/development counts')
    if set(data.loc[train, 'day_group']) & set(data.loc[dev, 'day_group']):
        raise ValueError('Station-day overlap')
    additions = data.loc[:, list(NAMES)].to_numpy()
    iqr = np.quantile(additions[train], .75, axis=0) - np.quantile(additions[train], .25, axis=0)
    if not np.isfinite(additions).all() or np.any(iqr <= 0):
        write_json('status.json', {'stage': 'measurement_gate', 'state': 'stopped_invalid_measurements',
                                   'finite': bool(np.isfinite(additions).all()),
                                   'train_iqr': [float(v) if np.isfinite(v) else None for v in iqr]})
        return
    original = prior.feature_matrix(data, names)
    expanded = np.column_stack((original, additions))
    labels = data.loc[train, 'class']
    classes = labels.value_counts().index.tolist()
    truth = data.loc[dev, 'class'].to_numpy()
    prediction = data.loc[dev, ['ROI', 'class', 'day_group']].copy()
    report = {'gate': GATE, 'train_iqr': dict(zip(NAMES, iqr.tolist())), 'models': {},
              'reserved_test_evaluated': False, 'da_flowcam_evaluated': False}
    for key, columns, matrix in (('16_concepts', names, original), ('19_concepts', [*names, *NAMES], expanded)):
        start = time.perf_counter()
        model = fit_head(columns, matrix[train], labels)
        predicted = model.predict(matrix[dev])
        scores = prior.scores(truth, predicted, classes)
        report['models'][key] = {'features': columns, 'fit_and_predict_seconds': time.perf_counter() - start, **scores}
        prediction[key] = predicted
        joblib.dump(model, HERE / f'{key}_ebm.joblib')
        print(key, scores['macro_f1'], flush=True)
        if key == '16_concepts' and abs(scores['macro_f1'] - .8468421012999232) > .005:
            raise RuntimeError('16-concept reproduction missed the 0.005 tolerance')
    passed = report['models']['19_concepts']['macro_f1'] >= GATE
    report['passed'] = passed
    prediction.to_csv(HERE / 'development_predictions.csv', index=False)
    write_json('gate_metrics.json', report)
    write_json('status.json', {'stage': 'measurement_gate', 'state': 'passed' if passed else 'failed_stop_rule',
                               'fixed_grid': 'eligible' if passed else 'closed', 'router': 'pending_fixed_grid' if passed else 'closed'})


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write_json('status.json', {'stage': 'measurement_gate', 'state': 'error', 'reason': str(error)})
        raise
