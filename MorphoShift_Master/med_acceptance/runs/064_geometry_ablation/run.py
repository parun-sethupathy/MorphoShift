"""Isolate which geometry additions changed WHOI and SMHI classification."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
spec = importlib.util.spec_from_file_location('local056', RUNS / '056_whoi_label_budget/run.py')
local = importlib.util.module_from_spec(spec)
spec.loader.exec_module(local)
ADDED = ['largest_blob_fraction', 'foreground_occupancy', 'feret_aspect', 'convex_perimeter_ratio']


def main():
    whoi = pd.read_csv(RUNS / '052_whoi_confirmation/manifest.csv')
    chrono = pd.read_csv(RUNS / '061_whoi_chronological/predictions.csv')
    fit = pd.read_csv(RUNS / '061_whoi_chronological/fit_labels.csv')
    smhi = pd.read_csv(RUNS / '060_smhi_four_group_transfer/manifest.csv', dtype={'day': str})
    assert fit.day.max() < chrono.day.min() and set(smhi.ROI).isdisjoint(whoi.ROI)
    with np.load(RUNS / '056_whoi_label_budget/whoi_concepts.npz', allow_pickle=False) as data:
        np.testing.assert_array_equal(data['ROI'], whoi.ROI)
        base = pd.DataFrame(data['v'], index=whoi.ROI)
    with np.load(RUNS / '060_smhi_four_group_transfer/features.npz', allow_pickle=False) as data:
        np.testing.assert_array_equal(data['ROI'], smhi.ROI)
        smhi_base = data['concept']
    added = pd.read_csv(RUNS / '062_whoi_named_geometry/measurements.csv').set_index('ROI')[ADDED]
    smhi_added = pd.read_csv(RUNS / '063_smhi_named_geometry/shape.csv').set_index('ROI').loc[smhi.ROI, ADDED]
    assert np.isfinite(added).all().all() and np.isfinite(smhi_added).all().all()
    targets = {'WHOI': (chrono, base.loc[chrono.ROI].to_numpy(), added.loc[chrono.ROI]),
               'SMHI': (smhi, smhi_base, smhi_added)}
    arms = {'base': [], 'full': ADDED}
    for feature in ADDED:
        arms['add_' + feature] = [feature]
        arms['drop_' + feature] = [key for key in ADDED if key != feature]
    checks = {'WHOI': RUNS / '062_whoi_named_geometry/predictions.csv',
              'SMHI': RUNS / '063_smhi_named_geometry/predictions.csv'}
    classes = np.sort(fit.label.unique())
    result = {}
    with threadpool_limits(limits=3):
        for cohort, (rows, vectors, ratios) in targets.items():
            truth, days = rows.label.to_numpy(), rows.day.to_numpy()
            evaluated = np.unique(truth)
            ref = pd.read_csv(checks[cohort]).set_index('ROI').loc[rows.ROI]
            old_full = 'concept_plus' if cohort == 'WHOI' else 'expanded'
            decisions, rows_out = {}, []
            for name, cols in arms.items():
                train_preds = []
                test = np.column_stack((vectors, ratios[cols]))
                for _, sample in fit.groupby('seed'):
                    train = np.column_stack((base.loc[sample.ROI], added.loc[sample.ROI, cols]))
                    train_preds.append(local.fit_predict(train, sample.label, test))
                votes = np.stack(train_preds, axis=1)
                decisions[name] = classes[(votes[:, :, None] == classes).sum(1).argmax(1)]
                rows_out.append({'arm': name, 'macro_f1': f1_score(
                    truth, decisions[name], labels=evaluated, average='macro', zero_division=0)})
            np.testing.assert_array_equal(decisions['base'], ref.concept)
            np.testing.assert_array_equal(decisions['full'], ref[old_full])
            for entry in rows_out:
                name = entry['arm']
                compare = 'full' if name.startswith('drop_') else 'base'
                entry['vs'] = compare
                entry['interval'] = local.red.paired(
                    truth, decisions[compare], decisions[name], days, evaluated)
            result[cohort] = rows_out
            rows[['ROI', 'label', 'day']].assign(**decisions).to_csv(OUT / f'{cohort}_predictions.csv', index=False)
    (OUT / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
