"""Evaluate fixed source-supervised heads on matching published geometry values."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
spec = importlib.util.spec_from_file_location('external045',RUNS/'045_external_redsea/run.py')
external = importlib.util.module_from_spec(spec)
spec.loader.exec_module(external)
pilot, prior = external.pilot, external.PRIOR
CONCEPTS = list(external.CONCEPTS)
GROUPS = sorted(set(external.LABELS.values()))
FIELDS = {'shape': ['Eccentricity', 'Solidity', 'Extent'], 'geometry': CONCEPTS}


def external_rows(folder, whoi):
    saved = pd.read_csv(folder/'clean_predictions.csv')
    if whoi:
        features = pd.read_csv(folder/'measurements.csv')
        assert features.ROI.equals(saved.ROI)
    else:
        features = pd.read_csv(folder/'audit_manifest.csv')
        pd.testing.assert_frame_equal(features[['image','day','label']], saved[['image','day','label']])
    values = features[CONCEPTS].copy()
    valid = np.isfinite(values).all(axis=1)
    for name in external.LOG:
        assert (values.loc[valid,name] > 0).all()
        values[name] = np.log1p(values[name])
    return saved.loc[valid].reset_index(drop=True), values.loc[valid].reset_index(drop=True)


def evaluate(tag, rows, values, models):
    keep = rows.label.isin(GROUPS)
    rows, values = rows.loc[keep].copy(), values.loc[keep]
    assert set(rows.label) == set(GROUPS)
    truth, days = rows.label.to_numpy(), rows.day.to_numpy()
    pred = {'frozen_cbm': rows.noise.to_numpy()}
    for name, model in models.items():
        columns = FIELDS[name.split('_')[0]]
        pred[name] = external.predict(model, values[columns].to_numpy())
    result = {'rows': len(rows), 'dates': int(rows.day.nunique()), 'scores': {}}
    for name, decisions in pred.items():
        result['scores'][name] = {
            'macro_f1': f1_score(truth, decisions, labels=GROUPS, average='macro', zero_division=0),
            'accuracy': float((truth == decisions).mean()),
            'outside': float((~np.isin(decisions, GROUPS)).mean()),
        }
    result['geometry_minus_shape_95'] = {style: external.paired(truth, pred[f'shape_{style}'],
        pred[f'geometry_{style}'], days, np.asarray(GROUPS)) for style in ('linear','quadratic')}
    id_ = 'ROI' if 'ROI' in rows else 'image'
    rows[[id_, 'label', 'day']].assign(**pred).to_csv(OUT/f'{tag}_predictions.csv',index=False)
    print(tag, {k:round(v['macro_f1'],4) for k,v in result['scores'].items()},flush=True)
    return result


def main():
    config = json.loads((prior/'config.json').read_text())
    assert pilot.digest(prior/'manifest.csv') == config['manifest_sha256']
    idx, _, y, _, _, scoring, _, _, _, names, classes = pilot.load_inputs()
    manifest = pd.read_csv(prior/'manifest.csv')
    fit = idx.ROI.isin(manifest.loc[manifest.role.eq('fit'), 'ROI']).to_numpy()
    assert fit.sum()==16852 and set(idx.loc[fit,'day_group']).isdisjoint(idx.loc[scoring,'day_group'])
    values = pd.DataFrame(y[:, [names.index(k) for k in CONCEPTS]],columns=CONCEPTS)
    models = {}
    with threadpool_limits(limits=3):
        for name, columns in FIELDS.items():
            for style in ('linear','quadratic'):
                layers = [StandardScaler()]
                if style == 'quadratic':
                    layers.extend([PolynomialFeatures(degree=2,include_bias=False),StandardScaler()])
                model = make_pipeline(*layers, LogisticRegression(C=1,class_weight='balanced',max_iter=1000,random_state=42))
                model.fit(values.loc[fit,columns],idx.loc[fit,'class'])
                assert set(model.classes_)==set(classes) and model.steps[-1][1].n_iter_.max()<1000
                models[f'{name}_{style}'] = model
    old = pd.read_csv(prior/'clean_predictions.csv')
    assert old.ROI.tolist()==idx.loc[scoring,'ROI'].tolist()
    rows = old[['ROI','class','day_group','noise_trained']].rename(
        columns={'class':'label','day_group':'day','noise_trained':'noise'})
    with np.load(prior/'clean_scoring.npz',allow_pickle=False) as capture:
        np.testing.assert_array_equal(capture['ROI'], rows.ROI)
        checkpoints = [external.restore(prior/f'noise_seed{s}.pt',386,16) for s in pilot.SEEDS]
        vector = pilot.forecast(checkpoints,capture['features'],capture['filtered'])
    head = joblib.load(prior/'matched_ebm.joblib')
    np.testing.assert_array_equal(head.predict(vector), rows.noise)
    rows['noise'] = external.predict(head,vector)
    rows.loc[rows.label.eq(external.SPECIFIC),'label'] = 'Chaetoceros_spp'
    result = {'Med': evaluate('Med', rows, values.loc[scoring].reset_index(drop=True),models)}
    for tag, folder, whoi in [('WHOI','052_whoi_confirmation',True),('RedSea','045_external_redsea',False)]:
        result[tag] = evaluate(tag,*external_rows(RUNS/folder,whoi),models)
    pilot.write_json(OUT/'metrics.json',result)


if __name__=='__main__':
    main()
