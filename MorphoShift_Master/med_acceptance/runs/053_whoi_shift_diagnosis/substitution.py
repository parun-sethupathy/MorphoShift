"""Replay the frozen WHOI scores and substitute the six measured values."""

import importlib.util
import json
from pathlib import Path
import zipfile

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.metrics import f1_score
from torchvision.models import Swin_T_Weights

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
WHOI = RUNS / '052_whoi_confirmation'
spec = importlib.util.spec_from_file_location('external045', RUNS / '045_external_redsea/run.py')
red = importlib.util.module_from_spec(spec)
spec.loader.exec_module(red)
pilot, prior = red.pilot, red.PRIOR


def main():
    model = json.loads((WHOI / 'metrics.json').read_text())
    for filename, expected in model['frozen_sha256'].items():
        assert pilot.digest(prior / filename) == expected
    cohort = json.loads((WHOI / 'cohort.json').read_text())
    archive_path = WHOI / 'selected_pngs.zip'
    assert pilot.digest(archive_path) == cohort['image_sha256']
    rows = pd.read_csv(WHOI / 'manifest.csv')
    saved = pd.read_csv(WHOI / 'clean_predictions.csv')
    measurements = pd.read_csv(WHOI / 'measurements.csv')
    pd.testing.assert_frame_equal(rows[['ROI', 'label', 'day']], saved[['ROI', 'label', 'day']])
    assert rows.ROI.is_unique and rows.ROI.equals(measurements.ROI)
    measured = measurements[list(red.CONCEPTS)].to_numpy(dtype=float, copy=True)
    valid = np.isfinite(measured).all(axis=1)
    assert int(valid.sum()) == model['valid_reference']
    for j, k in enumerate(red.CONCEPTS):
        if k in red.LOG:
            measured[:, j] = np.log1p(measured[:, j])
    head = joblib.load(prior / 'matched_ebm.joblib')
    cfg = json.loads((prior / 'config.json').read_text())
    assert list(head.feature_names_in_) == cfg['schema']
    columns = [cfg['schema'].index(k) for k in red.CONCEPTS]
    models = [red.restore(prior / f'noise_seed{s}.pt', 386, 16) for s in pilot.SEEDS]
    encoder = pilot.encoder().features[:6].eval()
    transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
    blur = ImageFilter.GaussianBlur(.6)
    predictions = []
    with zipfile.ZipFile(archive_path) as archive:
        for start in range(0, len(rows), 8):
            images = []
            for path in rows.path.iloc[start:start+8]:
                with archive.open(path) as handle, Image.open(handle) as image:
                    images.append(image.convert('L'))
            features = pilot.encode(images, encoder, transform)
            direct = []
            for image in images:
                local = image.filter(blur) if pilot.noise_estimate(image) > cfg['noise_threshold'] else image
                direct.append(np.r_[pilot.measure(local).image_values, pilot.symmetry(image)])
            predictions.append(pilot.forecast(models, features, np.asarray(direct)))
            if (start + 8) % 1024 == 0:
                print(f'WHOI replay {start+8}/{len(rows)}', flush=True)
    values = np.concatenate(predictions)
    before = red.predict(head, values)
    np.testing.assert_array_equal(before, saved.noise)
    result = rows.loc[valid, ['ROI', 'label', 'day']].copy()
    truth, day = result.label.to_numpy(), result.day.to_numpy()
    classes = np.unique(truth)
    result['original'] = before[valid]
    stats = {}
    for name, replacement in [('size', ('Area', 'MinorAxisLength')), ('all_six', red.CONCEPTS)]:
        edit = values[valid].copy()
        subset = [red.CONCEPTS.index(k) for k in replacement]
        edit[:, np.asarray(columns)[subset]] = measured[valid][:, subset]
        after = red.predict(head, edit)
        original = before[valid]
        result[name] = after
        ok, good = original == truth, after == truth
        stats[name] = {'macro_f1': f1_score(truth, after, labels=classes, average='macro', zero_division=0),
                       'original_f1': f1_score(truth, original, labels=classes, average='macro', zero_division=0),
                       'fixed': int((~ok & good).sum()), 'broken': int((ok & ~good).sum()),
                       'outside': float((~np.isin(after, classes)).mean()),
                       'f1_change_95': red.paired(truth, original, after, day, classes)}
    result.to_csv(OUT / 'substitution_predictions.csv', index=False)
    (OUT / 'substitution.json').write_text(json.dumps(stats, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == '__main__':
    main()
