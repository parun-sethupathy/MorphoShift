"""Test whether labeled calibration transports from earlier to later WHOI dates."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
LOCAL = RUNS / '056_whoi_label_budget'
spec = importlib.util.spec_from_file_location('local056', LOCAL / 'run.py')
local = importlib.util.module_from_spec(spec)
spec.loader.exec_module(local)
BUDGETS = (10, 25, 100)
SEEDS = (42, 43, 44, 45, 46)


def main():
    known = pd.read_csv(LOCAL / 'predictions.csv')
    full = pd.read_csv(RUNS / '052_whoi_confirmation/manifest.csv')
    ids = pd.Index(full.ROI).get_indexer(known.ROI)
    assert (ids >= 0).all() and known.ROI.is_unique
    with np.load(LOCAL / 'whoi_concepts.npz', allow_pickle=False) as concept, np.load(
            RUNS / '054_transfer_image_control/WHOI_clean_features.npz', allow_pickle=False) as image:
        np.testing.assert_array_equal(concept['ROI'], full.ROI)
        np.testing.assert_array_equal(image['ROI'], full.image)
        data = {'concept': concept['v'][ids], 'image': image['features'][ids]}
    calendar = np.sort(known.day.unique())
    cutoff = calendar[int(.60 * len(calendar))]
    fit = known.loc[known.day.lt(cutoff)].copy()
    score = known.day.ge(cutoff)
    rows = known.loc[score, ['ROI', 'day', 'label', 'frozen_five', 'concept_med', 'image_med']].copy()
    assert fit.day.max() < rows.day.min() and len(rows.label.unique()) == 5
    assert fit.groupby('label').day.nunique().ge(max(BUDGETS)).all()
    classes = np.sort(rows.label.unique())
    truth, days = rows.label.to_numpy(), rows.day.to_numpy()
    source = {name: local.pilot.metrics(truth, rows[name].to_numpy(), classes)
              for name in ('frozen_five', 'concept_med', 'image_med')}
    result = {'cutoff': cutoff, 'fit_dates': int(fit.day.nunique()), 'score_dates': int(rows.day.nunique()),
              'score_rows': len(rows), 'source': source, 'local': {}}
    sampled = []
    with threadpool_limits(limits=3):
        for seed in SEEDS:
            fit['order'] = fit.ROI.map(lambda roi: hashlib.sha256(f'{seed}:{roi}'.encode()).hexdigest())
            sample = fit.sort_values('order').drop_duplicates(['label', 'day']).groupby('label').head(max(BUDGETS))
            sampled.append(sample[['ROI', 'day', 'label']].assign(seed=seed, rank=sample.groupby('label').cumcount()+1))
            for budget in BUDGETS:
                selected = sample.groupby('label').head(budget)
                for arm, values in data.items():
                    rows[f'{arm}_{budget}_{seed}'] = local.fit_predict(
                        values[selected.index], selected.label, values[score])
        for arm in data:
            for budget in BUDGETS:
                names = [f'{arm}_{budget}_{seed}' for seed in SEEDS]
                pred = rows[names].to_numpy()
                votes = (pred[:, :, None] == classes[None, None, :]).sum(1)
                vote = classes[votes.argmax(1)]
                key = f'{arm}_{budget}'
                rows[key] = vote
                result['local'][key] = {'seed_f1': [f1_score(truth, p, labels=classes, average='macro') for p in pred.T],
                    'vote': local.pilot.metrics(truth, vote, classes),
                    'vote_minus_source_95': local.red.paired(truth, rows[f'{arm}_med'].to_numpy(), vote, days, classes),
                    'head_type': arm, 'labels_per_group_per_fit': budget}
    rows.to_csv(OUT / 'predictions.csv', index=False)
    pd.concat(sampled).to_csv(OUT / 'fit_labels.csv', index=False)
    local.pilot.write_json(OUT / 'metrics.json', result)
    print(json.dumps({'cutoff': cutoff, 'rows': len(rows),
        'source': {k: v['macro_f1'] for k, v in source.items()},
        'local': {k: {'f1': v['vote']['macro_f1'], 'single_fit_mean': float(np.mean(v['seed_f1'])),
                      'interval': v['vote_minus_source_95']} for k, v in result['local'].items()}}, indent=2))


if __name__ == '__main__':
    main()
