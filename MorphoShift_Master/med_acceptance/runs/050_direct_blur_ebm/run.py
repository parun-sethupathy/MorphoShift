"""Fit and evaluate a defocus-aware EBM with paired direct measurements."""

import importlib.util
import json
from pathlib import Path
from time import monotonic
import zipfile

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.base import clone

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
SPATIAL = RUNS / '049_spatial_adapter'
PRIOR = RUNS / '044_noise_robustness'
spec = importlib.util.spec_from_file_location('spatial049', SPATIAL / 'run.py')
spatial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(spatial)
pilot = spatial.pilot


def direct(rows, threshold):
    path = OUT / 'fit_defocus_direct.npz'
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['ROI'], rows.ROI)
            assert float(saved['threshold']) == threshold
            result = saved['values']
        assert result.shape == (len(rows), 7) and np.isfinite(result).all()
        return result
    captures = []
    blur = ImageFilter.GaussianBlur(.6)
    with zipfile.ZipFile(pilot.SOURCE) as archive:
        for j, row in enumerate(rows.itertuples(index=False)):
            with archive.open(row.archive_path) as src, Image.open(src) as raw:
                image = spatial.view(raw.convert('L'), row.ROI, 'defocus')
            local = image.filter(blur) if pilot.noise_estimate(image) > threshold else image
            captures.append(np.r_[pilot.measure(local).image_values, pilot.symmetry(image)])
            if (j+1) % 2048 == 0:
                print(f'Defocus fitting measurements: {j+1}/{len(rows)}', flush=True)
    result = np.asarray(captures)
    assert result.shape == (len(rows), 7) and np.isfinite(result).all()
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as handle:
        np.savez_compressed(handle, ROI=rows.ROI.to_numpy(dtype=str), values=result, threshold=threshold)
    tmp.replace(path)
    return result


def scoring(rows, models):
    for mode in spatial.MODES:
        if mode in ('clean', 'noise03'):
            values = spatial.archive_cache(f'{mode}_scoring', rows.ROI, ('features', 'filtered'))
        else:
            means, measurements = [], []
            for path in sorted(SPATIAL.glob(f'score_{mode}_*.npz')):
                with np.load(path, allow_pickle=False) as batch:
                    start = int(path.stem.rsplit('_', 1)[1])
                    np.testing.assert_array_equal(batch['ROI'], rows.ROI.iloc[start:start+512])
                    means.append(batch['pooled'])
                    measurements.append(batch['direct'])
            values = np.concatenate(means).astype(np.float32), np.concatenate(measurements)
        yield mode, pilot.forecast(models, *values)


def main():
    spatial.guard_disk()
    b = json.loads((SPATIAL/'blur_metrics.json').read_text())['defocus']
    assert b['direct_gate'] and not b['learned_gate']
    cfg = json.loads((PRIOR/'config.json').read_text())
    assert pilot.digest(PRIOR/'manifest.csv') == cfg['manifest_sha256']
    assert pilot.digest(pilot.SOURCE, 'md5') == '545596d0ec137e70b44cdddf5d28bec5'
    idx, _, y, _, _, score, _, _, _, names, classes = pilot.load_inputs()
    manifest = pd.read_csv(PRIOR/'manifest.csv')
    fit = idx.ROI.isin(manifest.loc[manifest.role.eq('fit'),'ROI']).to_numpy()
    rows = idx.loc[score]
    assert len(rows) == 7790 and fit.sum() == 16852
    assert rows.ROI.tolist() == manifest.loc[manifest.role.eq('scoring'),'ROI'].tolist()
    assert set(idx.loc[fit, 'day_group']).isdisjoint(rows.day_group)
    with np.load(RUNS/'026_concept_capacity/symmetry_cues.npz', allow_pickle=False) as cues:
        np.testing.assert_array_equal(cues['ROI'], idx.ROI)
        measured = np.column_stack((y[fit], cues['cues'][fit]))
    head = joblib.load(PRIOR/'matched_ebm.joblib')
    pairs = [t for t in head.term_features_ if len(t) == 2]
    assert len(pairs) == 3 and cfg['schema'] == list(head.feature_names_in_)
    assert cfg['schema'][:19] == names
    models = [spatial.restore(PRIOR/f'noise_seed{s}.pt', 386, 16) for s in pilot.SEEDS]
    vectors = dict(scoring(rows, models))
    for mode, vector in vectors.items():
        ref = pd.read_csv(SPATIAL/f'{mode}_predictions.csv')
        np.testing.assert_array_equal(ref.ROI, rows.ROI)
        np.testing.assert_array_equal(head.predict(vector), ref.frozen)
    print('Frozen decisions match run 049 in all four conditions', flush=True)
    shifted = direct(idx.loc[fit], cfg['noise_threshold'])
    clean = measured[:,16:]
    residual = shifted-clean
    shuffled = clean + residual[np.random.default_rng(42).permutation(len(residual))]
    limits = np.concatenate((clean,shifted))
    shuffled = np.clip(shuffled, limits.min(0), limits.max(0))
    labels = idx.loc[fit,'class']
    w = labels.map(labels.value_counts()).to_numpy(dtype=float)**-1
    weights = np.tile(w/w.mean()/2, 2)
    heads = {'frozen':head}
    for name, augmented in (('clean_repeat', clean), ('shuffled', shuffled), ('paired', shifted)):
        path = OUT/f'{name}.joblib'
        if path.exists():
            model = joblib.load(path)
        else:
            start = monotonic()
            values = np.vstack((measured, np.column_stack((measured[:,:16], augmented))))
            model = clone(head).set_params(interactions=pairs, outer_bags=1, validation_size=0, early_stopping_rounds=0)
            model.fit(values, np.tile(labels,2), sample_weight=weights)
            tmp = path.with_suffix('.tmp')
            joblib.dump(model,tmp)
            tmp.replace(path)
            print(f'{name} fit in {monotonic()-start:.1f}s', flush=True)
        assert model.term_features_ == head.term_features_
        np.testing.assert_array_equal(model.classes_, head.classes_)
        heads[name] = model
    result = {}
    truth, days = rows['class'].to_numpy(), rows.day_group.to_numpy()
    for mode, vector in vectors.items():
        predictions = {name:model.predict(vector) for name,model in heads.items()}
        result[mode] = {}
        for name,pred in predictions.items():
            stats = pilot.metrics(truth, pred, classes)
            stats['vs_frozen_f1_95'] = pilot.interval(truth, predictions['frozen'], pred, days, classes)
            result[mode][name] = stats
        control = max(('frozen','clean_repeat','shuffled'), key=lambda k:result[mode][k]['macro_f1'])
        info = result[mode]['paired']
        info.update(strongest_control=control, vs_control_gain=info['macro_f1']-result[mode][control]['macro_f1'],
                    vs_control_f1_95=pilot.interval(truth,predictions[control],predictions['paired'],days,classes))
        rows[['ROI','day_group','class']].assign(**predictions).to_csv(OUT/f'{mode}_predictions.csv',index=False)
        print(mode, {k:round(v['macro_f1'],4) for k,v in result[mode].items()}, flush=True)
    gate = {'defocus_gain':result['defocus']['paired']['vs_control_gain']>=.01,
            'clean_noninferiority':result['clean']['paired']['vs_control_gain']>=-.005}
    spatial.save_json(OUT/'metrics.json', {'scores':result,'gate':gate,'qualifies':all(gate.values()),
        'run_sha256':pilot.digest(Path(__file__)), 'reference_sha256':pilot.digest(PRIOR/'matched_ebm.joblib'),
        'manifest_sha256':cfg['manifest_sha256'],'reserved_test_evaluated':False,'da_flowcam_evaluated':False})


if __name__ == '__main__':
    main()
