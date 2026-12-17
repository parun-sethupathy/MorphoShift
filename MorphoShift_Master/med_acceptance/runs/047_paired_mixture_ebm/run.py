"""Matched EBM comparison using group-held-out concept forecasts and paired edits."""

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from time import monotonic

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
PRIOR = RUNS / '044_noise_robustness'
spec = importlib.util.spec_from_file_location('pilot044', PRIOR / 'run.py')
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)
from stress import restore

MODES = pilot.MODES
BUDGETS = (0, 1, 3, 6, 16)
ARMS = ('measured', 'predicted', 'paired', 'shuffled')


def save(path, value, kind):
    temporary = path.with_name(path.name + '.tmp')
    if kind == 'json':
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    elif kind == 'csv':
        value.to_csv(temporary, index=False)
    elif kind == 'model':
        joblib.dump(value, temporary)
    else:
        with temporary.open('wb') as handle:
            np.savez_compressed(handle, **value)
    os.replace(temporary, path)


def order(rois, columns, purpose):
    seeds = (int.from_bytes(hashlib.sha256(f'42:{purpose}:{roi}'.encode()).digest()[:8], 'little') for roi in rois)
    return np.stack([np.random.default_rng(seed).permutation(columns) for seed in seeds])


def edited(values, measured, permutation, budget):
    result = values.copy()
    slots = permutation[:, :budget]
    rows = np.arange(len(result))[:, None]
    result[rows, slots] = measured[rows, slots]
    return result


def capture(name, rois, feature_keys):
    with np.load(PRIOR / f'{name}.npz', allow_pickle=False) as data:
        np.testing.assert_array_equal(data['ROI'], rois)
        values = tuple(data[key] for key in feature_keys)
    if not all(np.isfinite(value).all() for value in values):
        raise ValueError(f'Nonfinite capture {name}')
    return values


def oof(idx, x, target, fit, aug, aug_x, folds):
    predictions = np.empty((len(fit), 16))
    start = monotonic()
    for k, (train, validation) in enumerate(folds):
        a, b = fit[train], fit[validation]
        if set(idx.day_group.iloc[a]) & set(idx.day_group.iloc[b]):
            raise ValueError('Station-day crosses an OOF fold')
        extra = np.isin(aug, a)
        features = np.concatenate((x[a], aug_x[extra]))
        measured = np.concatenate((target[a, :16], target[aug[extra], :16]))
        ids = idx.ROI.iloc[b].to_numpy(dtype=str)
        fold_values = []
        for seed in pilot.SEEDS:
            path = OUT / f'fold{k}_seed{seed}.npz'
            if path.exists():
                with np.load(path, allow_pickle=False) as cached:
                    np.testing.assert_array_equal(cached['ROI'], ids)
                    forecast = cached['forecast']
            else:
                model = pilot.fit_projection(features, measured, seed, 'wide', 'cuda', 40)
                forecast = pilot.project(model, x[b], 'cuda')
                save(path, {'ROI': ids, 'forecast': forecast}, 'npz')
                print(f'OOF fold {k + 1} seed {seed} finished after {(monotonic() - start):.1f}s', flush=True)
            if forecast.shape != (len(b), 16) or not np.isfinite(forecast).all():
                raise ValueError(f'Invalid forecast in {path.name}')
            fold_values.append(forecast)
        predictions[validation] = np.mean(fold_values, axis=0)
    return np.column_stack((predictions, target[fit, 16:]))


def fit_heads(reference, measured, predicted, labels, rois, pairs):
    weights = pd.Series(labels).map(pd.Series(labels).value_counts()).to_numpy(dtype=float) ** -1
    weights /= weights.mean()
    permutation = order(rois, np.arange(16), 'fit')
    residual = predicted[:, :16] - measured[:, :16]
    residual -= np.median(residual, axis=0)
    shuffled = measured.copy()
    shuffle = np.random.default_rng(42).permutation(len(residual))
    shuffled[:, :16] = np.clip(measured[:, :16] + residual[shuffle],
                               measured[:, :16].min(0), measured[:, :16].max(0))
    heads = {'frozen': reference}
    for name in ARMS:
        path = OUT / f'{name}_ebm.joblib'
        if path.exists():
            head = joblib.load(path)
        else:
            if name in ('measured', 'predicted'):
                train = measured if name == 'measured' else predicted
                y, w = labels, weights
            else:
                base = predicted if name == 'paired' else shuffled
                train = np.concatenate([edited(base, measured, permutation, k) for k in BUDGETS])
                y = np.tile(labels, len(BUDGETS))
                w = np.tile(weights / len(BUDGETS), len(BUDGETS))
                np.testing.assert_allclose(w.reshape(len(BUDGETS), -1).sum(0), weights)
            start = monotonic()
            head = clone(reference).set_params(interactions=pairs, validation_size=0,
                                               outer_bags=1, early_stopping_rounds=0)
            head.fit(train, y, sample_weight=w)
            save(path, head, 'model')
            print(f'{name} EBM fitted in {monotonic() - start:.1f}s', flush=True)
        if head.term_features_ != reference.term_features_ or list(head.feature_names_in_) != list(reference.feature_names_in_):
            raise ValueError(f'EBM layout changed for {name}')
        np.testing.assert_array_equal(head.classes_, reference.classes_)
        heads[name] = head
    return heads


def score(heads, score_rows, target, vectors, classes, eccentricity, iqr):
    rois = score_rows.ROI.to_numpy(dtype=str)
    labels, days = score_rows['class'].to_numpy(), score_rows.day_group.to_numpy()
    others = np.delete(np.arange(16), eccentricity)
    permutation = np.column_stack((np.full(len(rois), eccentricity), order(rois, others, 'score')))
    np.testing.assert_array_equal(edited(vectors['clean'], target, permutation, 0), vectors['clean'])
    all_results = {}
    for mode, vector in vectors.items():
        frame = score_rows[['ROI', 'day_group', 'class']].copy()
        inputs = {k: edited(vector, target, permutation, k) for k in BUDGETS}
        np.testing.assert_array_equal(inputs[1][:, eccentricity], target[:, eccentricity])
        np.testing.assert_array_equal(np.delete(inputs[1], eccentricity, axis=1),
                                      np.delete(vector, eccentricity, axis=1))
        np.testing.assert_array_equal(inputs[16][:, :16], target[:, :16])
        difference = vector[:, :16] - target[:, :16]
        concepts = {'mean_nmae': float((np.abs(difference) / iqr).mean()),
                    'per_concept_nmae': (np.abs(difference) / iqr).mean(0).tolist(),
                    'per_concept_signed_bias': (difference / iqr).mean(0).tolist()}
        unedited = {name: head.predict(vector) for name, head in heads.items()}
        result = {'concepts': concepts, 'heads': {}}
        terms = {'ROI': rois}
        for name, head in heads.items():
            before = unedited[name]
            ok = labels == before
            base_f1 = pilot.metrics(labels, before, classes)['macro_f1']
            per_budget = {}
            for k, values in inputs.items():
                after = before if k == 0 else head.predict(values)
                good = labels == after
                stats = pilot.metrics(labels, after, classes)
                fixed = int((~ok & good).sum())
                broken = int((ok & ~good).sum())
                stats.update(fixed=fixed, broken=broken, net_fixed=fixed - broken,
                             wrong_to_wrong=int((~ok & ~good & (before != after)).sum()),
                             f1_change=float(stats['macro_f1'] - base_f1),
                             edit_f1_change_95=pilot.interval(labels, before, after, days, classes),
                             vs_frozen_same_budget_95=pilot.interval(
                                 labels, heads['frozen'].predict(values), after, days, classes))
                per_budget[str(k)] = stats
                frame[f'{name}_{k}'] = after
            result['heads'][name] = per_budget
            if mode == 'clean':
                original = head.eval_terms(vector)
                replacement = head.eval_terms(inputs[1])
                before_scores = head.decision_function(vector)
                after_scores = head.decision_function(inputs[1])
                np.testing.assert_allclose(original.sum(1) + head.intercept_, before_scores, atol=1e-9)
                np.testing.assert_allclose(replacement.sum(1) + head.intercept_, after_scores, atol=1e-9)
                np.testing.assert_allclose(head.decision_function(inputs[0]), before_scores, atol=0, rtol=0)
                delta = replacement - original
                for j, term in enumerate(head.term_features_):
                    if eccentricity not in term and np.any(delta[:, j]):
                        raise ValueError('Unedited EBM term changed')
                terms[f'{name}_before_scores'] = before_scores
                terms[f'{name}_after_scores'] = after_scores
                terms[f'{name}_term_delta'] = delta
        save(OUT / f'{mode}_predictions.csv', frame, 'csv')
        save(OUT / f'{mode}_metrics.json', result, 'json')
        if mode == 'clean':
            save(OUT / 'primary_edit_terms.npz', terms, 'npz')
        all_results[mode] = result
        print(f'{mode} scored', flush=True)
    return all_results


def main():
    if not torch.cuda.is_available() or shutil.disk_usage(OUT).free < 10 * 2**30:
        raise RuntimeError('Requires local CUDA and 10 GiB free')
    frozen = json.loads((PRIOR / 'config.json').read_text())
    assert pilot.digest(PRIOR / 'manifest.csv') == frozen['manifest_sha256']
    idx, x, y, train, _, scoring, _, _, _, names, classes = pilot.load_inputs()
    manifest = pd.read_csv(PRIOR / 'manifest.csv')
    pd.testing.assert_frame_equal(manifest[['ROI', 'day_group']], idx.loc[train, ['ROI', 'day_group']].reset_index(drop=True))
    assert manifest.role.value_counts().to_dict() == frozen['role_counts'] == {
        'fit': 16852, 'reference': 1560, 'calibration': 1183, 'scoring': 7790}
    assert manifest.groupby('day_group').role.nunique().eq(1).all()
    fit = np.flatnonzero(idx.ROI.isin(manifest.loc[manifest.role.eq('fit'), 'ROI']))
    score_rows = idx.loc[scoring]
    assert score_rows.ROI.tolist() == manifest.loc[manifest.role.eq('scoring'), 'ROI'].tolist()
    assert set(idx['class'].iloc[fit]) == set(score_rows['class']) == set(classes)
    aug = pd.Index(idx.ROI).get_indexer(frozen['augmentation_roi'])
    assert len(aug) == 5000 and len(np.unique(aug)) == len(aug) and np.isin(aug, fit).all()
    aug_x, = capture('training_noise_augmentation', idx.ROI.iloc[aug], ('features',))
    cues_path = RUNS / '026_concept_capacity/symmetry_cues.npz'
    with np.load(cues_path, allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored['ROI'], idx.ROI)
        target = np.column_stack((y, stored['cues']))
    reference = joblib.load(PRIOR / 'matched_ebm.joblib')
    assert frozen['schema'] == list(reference.feature_names_in_) and names == frozen['schema'][:19]
    assert target.shape == (len(idx), 23) and np.isfinite(target).all()
    pairs = [term for term in reference.term_features_ if len(term) == 2]
    assert len(pairs) == 3
    eccentricity = names.index('Eccentricity')
    iqr = np.quantile(target[fit, :16], .75, axis=0) - np.quantile(target[fit, :16], .25, axis=0)
    assert np.all(iqr > 0)
    checkpoints = [PRIOR / f'noise_seed{s}.pt' for s in pilot.SEEDS]
    models = [restore(path, 386, 16) for path in checkpoints]
    vectors = {}
    for mode in MODES:
        features, direct = capture(f'{mode}_scoring', score_rows.ROI, ('features', 'filtered'))
        vector = pilot.forecast(models, features, direct)
        old = pd.read_csv(PRIOR / f'{mode}_predictions.csv')
        pd.testing.assert_frame_equal(old[['ROI', 'day_group', 'class']], score_rows[['ROI', 'day_group', 'class']].reset_index(drop=True))
        np.testing.assert_array_equal(reference.predict(vector), old.noise_trained)
        vectors[mode] = vector
    print('Exact baseline replay passed for all three conditions', flush=True)
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    folds = list(splitter.split(x[fit], idx['class'].iloc[fit], idx.day_group.iloc[fit]))
    np.testing.assert_array_equal(np.sort(np.concatenate([b for _, b in folds])), np.arange(len(fit)))
    inputs = [PRIOR / name for name in ('run.py', 'config.json', 'manifest.csv', 'matched_ebm.joblib',
              'training_noise_augmentation.npz', *(f'{mode}_scoring.npz' for mode in MODES),
              *(f'{mode}_predictions.csv' for mode in MODES))]
    inputs.extend([*checkpoints, cues_path, RUNS / '008_image_pilot/features.npy', RUNS / '008_image_pilot/feature_index.csv'])
    config = {'schema': frozen['schema'], 'classes': list(classes), 'pairs': [list(p) for p in pairs],
              'seed': 42, 'projection_seeds': list(pilot.SEEDS), 'budgets': list(BUDGETS),
              'inputs_sha256': {str(p.relative_to(RUNS)): pilot.digest(p) for p in inputs},
              'code_sha256': pilot.digest(Path(__file__)), 'source_fit_count': len(fit),
              'source_scoring_count': len(score_rows), 'torch_version': str(torch.__version__),
              'packages': {name: importlib.metadata.version(name) for name in
                           ('interpret-core', 'numpy', 'pandas', 'scikit-learn')}}
    path = OUT / 'config.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != config:
        raise ValueError('Configuration changed since prior invocation')
    save(path, config, 'json')
    fold_id = np.empty(len(fit), dtype=int)
    for k, (_, b) in enumerate(folds):
        fold_id[b] = k
    save(OUT / 'fold_manifest.csv', idx.iloc[fit][['ROI', 'day_group', 'class']].assign(oof_fold=fold_id), 'csv')
    if '--preflight' in sys.argv:
        return
    predicted = oof(idx, x, target, fit, aug, aug_x, folds)
    save(OUT / 'fit_concepts.npz', {'ROI': idx.ROI.iloc[fit].to_numpy(dtype=str),
                                   'predicted': predicted, 'measured': target[fit]}, 'npz')
    heads = fit_heads(reference, target[fit], predicted, idx['class'].iloc[fit].to_numpy(), idx.ROI.iloc[fit], pairs)
    results = score(heads, score_rows, target[scoring], vectors, classes, eccentricity, iqr)
    clean = results['clean']['heads']
    paired = clean['paired']
    primary = paired['1']
    gate = {'positive_edit_f1': primary['f1_change'] > 0,
            'positive_net_fixes': primary['net_fixed'] > 0,
            'more_net_fixes_than_measured': primary['net_fixed'] > clean['measured']['1']['net_fixed'],
            'clean_noninferiority': paired['0']['macro_f1'] >= max(clean[k]['0']['macro_f1'] for k in ('frozen', 'measured')) - .005}
    flagged = {mode: [k for k in ('3', '6', '16') if result['heads']['paired'][k]['f1_change'] < -.005]
               for mode, result in results.items()}
    save(OUT / 'metrics.json', {'modes': results, 'primary_gate': gate, 'primary_pass': all(gate.values()),
                               'secondary_drops_over_0_005': flagged,
                               'reserved_test_evaluated': False, 'da_flowcam_evaluated': False}, 'json')


if __name__ == '__main__':
    main()
