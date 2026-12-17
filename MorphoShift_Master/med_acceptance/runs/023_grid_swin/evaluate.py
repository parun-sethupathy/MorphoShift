"""Compare fixed-grid heads with matched controls on the frozen Med pilot."""

import json
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from extract import HERE, RUNS, digest, manifest, write_json
from grid_models import classify, fit_projection, merge_tiles, project

sys.path.insert(0, str(RUNS / '020_concept_repair'))
import concept_repair as prior

SEEDS = (42, 43, 44)
METHODS = ('whole', 'coarse', 'direct', 'dense')


def load_cache(folder, rois):
    cache = HERE / folder
    config = json.loads((cache / 'config.json').read_text(encoding='utf-8'))
    if config['sample_sha256'] != digest(prior.SAMPLE):
        raise ValueError('Feature cache manifest changed')
    items = []
    for path in sorted(cache.glob('*.npz')):
        with np.load(path, allow_pickle=False) as stored:
            items.append(dict(stored))
    result = {key: np.concatenate([item[key] for item in items]) for key in items[0]}
    if result['ROI'].tolist() != list(rois):
        raise ValueError(f'Incomplete or reordered {folder} cache')
    if not np.all(result['areas'][:,:,0] == result['areas'][:,:,1:].sum(axis=2)):
        raise ValueError('Parent area mismatch')
    return result


def fit_pilot_head(full, x, y):
    counts = y.value_counts()
    weights = y.map(counts).to_numpy(dtype=float) ** -1
    return clone(full).fit(x, y.to_numpy(), sample_weight=weights / weights.mean())


def metrics(y, pred, classes):
    return {'macro_f1': f1_score(y, pred, labels=classes, average='macro', zero_division=0),
            'accuracy': float(np.mean(y == pred)),
            'per_class_recall': dict(zip(classes, recall_score(y, pred, labels=classes, average=None,
                                                               zero_division=0).tolist()))}


def paired_interval(frame, method, reference, classes):
    groups = list(frame.groupby('day_group', sort=True))
    resampling = np.random.default_rng(42).multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=1000)
    k = len(classes)

    def all_f1(column):
        results = []
        for seed in SEEDS:
            blocks = []
            for _, group in groups:
                rows = group[group.seed.eq(seed)]
                blocks.append(confusion_matrix(rows['class'], rows[column], labels=classes).ravel())
            cm = (resampling @ np.stack(blocks)).reshape(-1,k,k)
            denom = cm.sum(axis=1) + cm.sum(axis=2)
            f1 = np.divide(2*np.diagonal(cm, axis1=1, axis2=2), denom,
                           out=np.zeros_like(denom, dtype=float), where=denom > 0)
            results.append(f1.mean(axis=1))
        return np.mean(results, axis=0)

    return np.quantile(all_f1(method) - all_f1(reference), [.025, .975]).tolist()


def main():
    frame = manifest()
    run_dir = RUNS / '022_additive_tuning'
    if not json.loads((run_dir / 'development_metrics.json').read_text())['passed']:
        raise ValueError('Measured-input threshold not cleared')
    head_path = run_dir / 'selected_ebm.joblib'
    full_head = joblib.load(head_path)
    names = list(full_head.feature_names_in_)
    tuning = json.loads((run_dir / 'config.json').read_text())
    if full_head.max_rounds != 400 or full_head.interactions != 0 or names != tuning['concepts']:
        raise ValueError('Unexpected frozen EBM or concept order')
    for name in ('FeaturesV2.zip', 'FeaturesV4.zip'):
        if digest(prior.DATA_ROOT / name) != tuning['source'][name]:
            raise ValueError(f'Frozen feature source changed: {name}')
    grid_path = RUNS / '021_layered_grid/grid_measurements.csv'
    if digest(grid_path) != tuning['grid_sha256']:
        raise ValueError('Frozen grid measurements changed')
    source = prior.join_selected()
    source = source.drop(columns=['class','role','day_group'])
    values = frame[['ROI']].merge(source, on='ROI', how='left', validate='one_to_one')
    grid_table = pd.read_csv(grid_path, float_precision='round_trip')
    values = values.merge(grid_table, on='ROI', how='left', validate='one_to_one')
    targets = prior.feature_matrix(values, names)
    cache = load_cache('clean', frame.ROI)
    whole, local, areas, tile_targets = (cache[k] for k in ('whole','local','areas','targets'))
    direct = merge_tiles(tile_targets[:,:,1:], areas[:,:,1:])
    np.testing.assert_allclose(direct, targets[:,16:], atol=1e-6, rtol=0)
    train, valid, dev = [frame.role.eq(role).to_numpy() for role in ('source_train','source_valid','development')]
    labels = frame['class']
    classes = sorted(labels[train].unique())
    y = labels[dev].to_numpy()
    if set(y) != set(classes) or len(classes) != 15:
        raise ValueError('Unexpected class coverage')
    dev_frame = frame.loc[dev, ['ROI','class','day_group']]
    iqr = np.quantile(targets[train], .75, axis=0) - np.quantile(targets[train], .25, axis=0)
    if np.any(iqr <= 0):
        raise ValueError('Invalid concept IQR')
    config = {'source_sample_sha256': digest(prior.SAMPLE), 'measured_head_sha256': digest(head_path),
              'seeds': SEEDS, 'full_measured_head': 'secondary sensitivity', 'matched_head': '400 rounds, 4000 source train',
              'train_iqr': dict(zip(names, iqr.tolist())), 'reserved_test_evaluated': False,
              'da_flowcam_evaluated': False}
    write_json(HERE / 'evaluation_config.json', config)
    head = fit_pilot_head(full_head, targets[train], labels[train])
    joblib.dump(head, HERE / 'matched_ebm.joblib')
    oracle = classify(head, targets[dev])
    full_oracle = classify(full_head, targets[dev])
    image_only = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight='balanced', max_iter=1000,
                                                                    random_state=42))
    image_only.fit(whole[train], labels[train])
    image_pred = image_only.predict(whole[dev])
    output = {'oracle': metrics(y, oracle, classes), 'full_oracle': metrics(y, full_oracle, classes),
              'image_only': metrics(y, image_pred, classes), 'seeds': {}}
    local_fit = (areas[train] > 0)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    all_predictions = []
    for seed in SEEDS:
        linear16 = fit_projection(whole[train], targets[train,:16], seed, 'linear', device)
        linear19 = fit_projection(whole[train], targets[train], seed, 'linear', device)
        crop = fit_projection(local[train][local_fit], tile_targets[train][local_fit], seed, 'local', device)
        pred16 = project(linear16, whole, device)
        pred19 = project(linear19, whole, device)
        crops = project(crop, local, device)
        coarse = merge_tiles(crops[:,:,0], areas[:,:,0])
        dense = merge_tiles(crops[:,:,1:], areas[:,:,1:])
        variants = {'whole': pred19, 'coarse': np.column_stack((pred16, coarse)),
                    'direct': np.column_stack((pred16, direct)), 'dense': np.column_stack((pred16, dense))}
        # The prespecified fallback only selects its global projection on source validation.
        mlp = fit_projection(whole[train], targets[train,:16], seed, 'mlp', device)
        pred_mlp = project(mlp, whole, device)
        norm = lambda p: float(np.mean(np.abs(p[valid] - targets[valid,:16]) / iqr[:16]))
        cv_linear, cv_mlp = norm(pred16), norm(pred_mlp)
        fallback = 'mlp' if cv_mlp <= .95 * cv_linear else 'linear'
        variants['source_selected_direct'] = np.column_stack((pred_mlp if fallback == 'mlp' else pred16, direct))
        result = {'source_valid_global_nmae': {'linear': cv_linear, 'mlp': cv_mlp, 'fallback': fallback}}
        predictions = dev_frame.assign(seed=seed, oracle=oracle, image_only=image_pred)
        np.savez(HERE / f'concepts_seed{seed}.npz', ROI=frame.ROI.to_numpy(dtype='U'),
                 measured=targets, local=crops, **variants)
        for key, model in (('linear16',linear16), ('linear19',linear19), ('crop',crop), ('mlp16',mlp)):
            state = {**model, 'network': {k:v.cpu() for k,v in model['network'].state_dict().items()}}
            torch.save(state, HERE / f'{key}_seed{seed}.pt')
        for key, vector in variants.items():
            pred = classify(head, vector[dev])
            ref = classify(full_head, vector[dev])
            errors = (np.abs(vector[dev] - targets[dev]) / iqr).mean(axis=0)
            predictions[key] = pred
            result[key] = {**metrics(y, pred, classes), 'full_head_macro_f1': metrics(y, ref, classes)['macro_f1'],
                           'local_nmae': float(errors[-3:].mean()), 'concept_nmae': dict(zip(names, errors.tolist())),
                           'replace_all_corrected': int(((pred != y) & (oracle == y)).sum()),
                           'replace_all_broken': int(((pred == y) & (oracle != y)).sum())}
        output['seeds'][seed] = result
        all_predictions.append(predictions)
        pd.concat(all_predictions).to_csv(HERE / 'development_predictions.csv', index=False)
        write_json(HERE / 'metrics_partial.json', output)
        print(seed, {k: round(result[k]['macro_f1'],4) for k in variants}, flush=True)
    means = {name: {key: float(np.mean([s[name][key] for s in output['seeds'].values()]))
                    for key in ('macro_f1','full_head_macro_f1','local_nmae','replace_all_corrected','replace_all_broken')}
             for name in (*METHODS, 'source_selected_direct')}
    dense = means['dense']
    tests = {'dense_f1_above_learned': dense['macro_f1'] >= max(means['whole']['macro_f1'], means['coarse']['macro_f1']) + .02,
             'dense_local_error_lower': dense['local_nmae'] <= .95 * min(means['whole']['local_nmae'], means['coarse']['local_nmae']),
             'dense_within_image_only': dense['macro_f1'] >= output['image_only']['macro_f1'] - .10,
             'replacement_net_positive': dense['replace_all_corrected'] > dense['replace_all_broken'],
             'dense_f1_above_direct': dense['macro_f1'] >= means['direct']['macro_f1'] + .02}
    output.update(means=means, gates=tests, dense_needs_stress=bool(all(tests.values())),
                  paired_dense_delta_95={k:paired_interval(pd.concat(all_predictions), 'dense', k, classes)
                                         for k in ('whole','coarse','direct')})
    write_json(HERE / 'metrics.json', output)
    print('gates', tests, flush=True)


if __name__ == '__main__':
    main()
