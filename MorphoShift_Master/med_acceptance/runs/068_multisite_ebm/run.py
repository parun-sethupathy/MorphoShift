"""Compare nonlinear named-concept heads using the same mixed-site labels."""

import importlib.util
import json
from pathlib import Path

from interpret.glassbox import ExplainableBoostingClassifier
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent


def load(name, folder):
    spec = importlib.util.spec_from_file_location(name, RUNS/folder/'run.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    prior = load('prior066', '066_mixed_intervention')
    local = load('local056', '056_whoi_label_budget')
    edits = load('edits046', '046_redsea_interventions')
    classes = np.asarray(local.GROUPS)
    k, fit, by_site, measured, _ = prior.inputs(local)
    labels = pd.read_csv(prior.MIXED/'fit_labels.csv')
    labels = labels.loc[labels.arm.eq('mixed')]
    sweden = RUNS/'060_smhi_four_group_transfer'
    with np.load(sweden/'features.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['ROI'], pd.read_csv(sweden/'manifest.csv').ROI)
        by_site['smhi'] = pd.DataFrame(saved['concept'],index=saved['ROI'])
    schema = json.loads((local.prior/'config.json').read_text())['schema']
    reference = joblib.load(local.prior/'matched_ebm.joblib')
    assert list(reference.feature_names_in_)==schema
    pairs = [tuple(term) for term in reference.term_features_ if len(term)==2]
    assert len(pairs)==3
    recipes = {'linear':None, 'additive':0, 'pairs':pairs}
    cohorts = {site:pd.read_csv(prior.MIXED/f'{site}_predictions.csv') for site in by_site}
    targets, trace = [], []
    for site, frame in cohorts.items():
        x = by_site[site].loc[frame.ROI].to_numpy()
        targets.append(x)
        trace.append((site, 'unedited', len(x)))
        if site in measured:
            v = measured[site].loc[frame.ROI].to_numpy()
            assert np.isfinite(v).all() and ((v>=0)&(v<=1)).all()
            edited = x.copy()
            edited[:,k] = v
            targets.append(edited)
            trace.append((site, 'edited', len(x)))
    target = np.concatenate(targets)
    predictions = {key:[] for key in recipes}
    with threadpool_limits(limits=3):
        for seed, subset in labels.groupby('seed'):
            train = fit.loc[subset.ROI].to_numpy()
            assert len(train)==500 and subset.label.value_counts().eq(100).all()
            for key, interactions in recipes.items():
                if interactions is None:
                    predicted = local.fit_predict(train,subset.label,target)
                else:
                    model = ExplainableBoostingClassifier(feature_names=schema, interactions=interactions,
                        max_bins=64, max_interaction_bins=16, outer_bags=1, validation_size=0,
                        max_rounds=300, learning_rate=.03, min_samples_leaf=4, n_jobs=2, random_state=seed)
                    model.fit(train,subset.label)
                    np.testing.assert_array_equal(model.classes_,classes)
                    assert [tuple(t) for t in model.term_features_ if len(t)==2] == ([] if interactions==0 else pairs)
                    scores = model.eval_terms(target).sum(axis=1) + model.intercept_
                    np.testing.assert_allclose(scores, model.decision_function(target), atol=1e-10, rtol=1e-10)
                    predicted = model.predict(target)
                    np.testing.assert_array_equal(predicted, classes[scores.argmax(1)])
                offset = 0
                for site, scenario, n in trace:
                    values = predicted[offset:offset+n]
                    if key=='linear' and scenario=='unedited':
                        np.testing.assert_array_equal(values,cohorts[site][f'concept_mixed_{seed}'])
                    offset += n
                predictions[key].append(predicted)
            print(f'Completed seed {seed}', flush=True)
    records = {site: frame[['ROI','label','day']].copy() for site,frame in cohorts.items()}
    for key, seq in predictions.items():
        all_preds = np.stack(seq,axis=1)
        vote = classes[(all_preds[:,:,None]==classes).sum(1).argmax(1)]
        offset = 0
        for site, scenario, n in trace:
            records[site][f'{key}_{scenario}'] = vote[offset:offset+n]
            offset += n
    results = {}
    for site, frame in records.items():
        truth, group = frame.label.to_numpy(), frame.day.to_numpy()
        evaluated = np.unique(truth)
        stats = {}
        for key in recipes:
            unedited = frame[f'{key}_unedited'].to_numpy()
            stats[key] = {'macro_f1': f1_score(truth,unedited,labels=evaluated,average='macro',zero_division=0),
                'recall':dict(zip(evaluated,recall_score(truth,unedited,labels=evaluated,average=None))),
                'vs_linear_95':local.red.paired(truth,frame.linear_unedited.to_numpy(),unedited,group,evaluated)}
            if site in measured:
                stats[key]['edit'] = edits.results(truth,unedited,frame[f'{key}_edited'].to_numpy(),group,evaluated,True)
        results[site] = {'rows':len(frame),'stats':stats}
        frame.to_csv(OUT/f'{site}_predictions.csv',index=False)
    local.pilot.write_json(OUT/'metrics.json',{'frozen_pairs':[[schema[i] for i in pair] for pair in pairs],'cohorts':results})
    print({site:{key:(round(v['macro_f1'],5),v['vs_linear_95']) for key,v in rec['stats'].items()}
           for site,rec in results.items()},flush=True)


if __name__=='__main__':
    main()
