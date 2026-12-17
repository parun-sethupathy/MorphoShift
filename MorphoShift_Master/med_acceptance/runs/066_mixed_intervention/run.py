"""Replay and audit a single measured concept edit after mixed calibration."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
MIXED = RUNS/'065_multisite_calibration'
JOBS = ('whoi', 'redsea')


def inputs(local):
    pilot = local.pilot
    cfg = json.loads((local.prior/'config.json').read_text())
    k = cfg['schema'].index('Eccentricity')
    assert pilot.digest(local.prior/'manifest.csv') == cfg['manifest_sha256']
    for name, expected in json.loads((local.WHOI/'metrics.json').read_text())['frozen_sha256'].items():
        assert pilot.digest(local.prior/name) == expected
    idx, embeddings, targets, _, _, _, _, _, _, _, _ = pilot.load_inputs()
    med = pd.read_csv(local.prior/'manifest.csv')
    ids = np.flatnonzero(idx.ROI.isin(med.loc[med.role.eq('fit'), 'ROI']))
    predictors = [local.red.restore(local.prior/f'noise_seed{s}.pt', 386, 16) for s in pilot.SEEDS]
    with np.load(RUNS/'026_concept_capacity/symmetry_cues.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['ROI'], idx.ROI)
        observed = np.column_stack((targets[ids, 16:], saved['cues'][ids]))
    med_features = pd.DataFrame(pilot.forecast(predictors, embeddings[ids], observed), index=idx.ROI.iloc[ids])
    old = pd.read_csv(local.WHOI/'manifest.csv')
    with np.load(RUNS/'056_whoi_label_budget/whoi_concepts.npz', allow_pickle=False) as c:
        np.testing.assert_array_equal(c['ROI'], old.ROI)
        whoi_features = pd.DataFrame(c['v'], index=c['ROI'])
    with np.load(MIXED/'redsea_concepts.npz', allow_pickle=False) as c:
        red_features = pd.DataFrame(c['concept'], index=c['ROI'])
    data = pd.concat((med_features, whoi_features), verify_integrity=True)
    red = RUNS/'045_external_redsea'
    recorded = pd.read_csv(red/f'{local.red.PREFIX}_features.csv', usecols=['image','Eccentricity'])
    red_rows = pd.read_csv(red/'audit_manifest.csv', usecols=['image','Eccentricity'])
    found = recorded.loc[recorded.image.isin(red_rows.image)].set_index('image')
    assert found.index.is_unique
    np.testing.assert_array_equal(found.loc[red_rows.image, 'Eccentricity'], red_rows.Eccentricity)
    truth_values = {'whoi':pd.read_csv(local.WHOI/'measurements.csv').set_index('ROI').Eccentricity,
                    'redsea':red_rows.set_index(red_rows.image.str.removesuffix('.png')).Eccentricity}
    fit_measured = pd.concat((pd.Series(targets[ids,k],index=idx.ROI.iloc[ids]),truth_values['whoi']),
                             verify_integrity=True)
    return k, data, {'whoi':whoi_features, 'redsea':red_features}, truth_values, fit_measured


def main():
    spec = importlib.util.spec_from_file_location('mixed065', MIXED/'run.py')
    mixed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mixed)
    chrono = mixed.load('chrono061', '061_whoi_chronological')
    edits = mixed.load('edits046', '046_redsea_interventions')
    local, pilot = chrono.local, chrono.local.pilot
    classes = np.asarray(local.GROUPS)
    k, data, by_site, truth_values, _ = inputs(local)
    labels = pd.read_csv(MIXED/'fit_labels.csv')
    results = {}
    with threadpool_limits(limits=3):
        for tag in JOBS:
            rows = pd.read_csv(MIXED/f'{tag}_predictions.csv')
            all_values = by_site[tag].loc[rows.ROI].to_numpy()
            values = truth_values[tag].loc[rows.ROI].to_numpy()
            eligible = np.isfinite(values) & (values>=0) & (values<=1)
            edit = all_values[eligible].copy()
            edit[:, k] = values[eligible]
            np.testing.assert_array_equal(np.delete(edit,k,axis=1), np.delete(all_values[eligible],k,axis=1))
            output = rows.loc[eligible,['ROI','label','day']].copy()
            output['predicted_eccentricity'] = all_values[eligible,k]
            output['measured_eccentricity'] = values[eligible]
            stats = {}
            for arm in mixed.ARMS:
                predictions = []
                for seed, sample in labels.loc[labels.arm.eq(arm)].groupby('seed'):
                    joined = data.loc[sample.ROI].to_numpy()
                    assert len(joined)==500 and sample.label.value_counts().eq(100).all()
                    both = local.fit_predict(joined, sample.label, np.concatenate((all_values,edit)))
                    np.testing.assert_array_equal(both[:len(rows)], rows[f'concept_{arm}_{seed}'])
                    predictions.append(both[len(rows):])
                after = classes[(np.stack(predictions,axis=1)[:,:,None] == classes).sum(1).argmax(1)]
                before = rows.loc[eligible,f'concept_{arm}'].to_numpy()
                stats[arm] = edits.results(output.label.to_numpy(), before, after, output.day.to_numpy(), classes, True)
                output[f'{arm}_before'], output[f'{arm}_after'] = before, after
            results[tag] = {'eligible':len(output), 'excluded':int((~eligible).sum()), 'arms':stats}
            output.to_csv(OUT/f'{tag}_predictions.csv', index=False)
    pilot.write_json(OUT/'metrics.json',results)
    print({tag: {arm: (round(a['macro_f1_change'],5), a['fixed'],a['broken'],a['macro_f1_change_95'])
                 for arm,a in group['arms'].items()} for tag,group in results.items()}, flush=True)


if __name__ == '__main__':
    main()
