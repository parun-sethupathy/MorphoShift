"""Test single-slot paired measured training after multisite diagnostic."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent


def load(name, folder):
    spec = importlib.util.spec_from_file_location(name, RUNS/folder/'run.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fit_predict(x, y, target, alternative):
    if alternative is None:
        weight = np.ones(len(x))
    else:
        x = np.concatenate((x, alternative))
        y = np.tile(y, 2)
        weight = np.full(len(x), .5)
    scaler = StandardScaler().fit(x, sample_weight=weight)
    model = LogisticRegression(C=1, max_iter=1000, random_state=42)
    model.fit(scaler.transform(x), y, sample_weight=weight)
    assert model.n_iter_.max()<1000
    return model.predict(scaler.transform(target))


def main():
    prior = load('prior066', '066_mixed_intervention')
    local = load('local056', '056_whoi_label_budget')
    edits = load('edits046', '046_redsea_interventions')
    classes = np.asarray(local.GROUPS)
    k, fit, by_site, measured, measured_fit = prior.inputs(local)
    selected = pd.read_csv(prior.MIXED/'fit_labels.csv')
    selected = selected.loc[selected.arm.eq('mixed')]
    results = {}
    with threadpool_limits(limits=3):
        for tag, rows in by_site.items():
            cohort = pd.read_csv(prior.MIXED/f'{tag}_predictions.csv')
            check = pd.read_csv(RUNS/'066_mixed_intervention'/f'{tag}_predictions.csv')
            values = rows.loc[cohort.ROI].to_numpy()
            true = measured[tag].loc[cohort.ROI].to_numpy()
            assert np.isfinite(true).all() and ((true>=0)&(true<=1)).all()
            edited = values.copy()
            edited[:, k] = true
            target = np.concatenate((values,edited))
            preds = {'base':[], 'paired':[], 'shuffled':[]}
            for seed, subset in selected.groupby('seed'):
                y = subset.label.to_numpy()
                x = fit.loc[subset.ROI].to_numpy()
                m = measured_fit.loc[subset.ROI].to_numpy()
                assert len(x)==500 and subset.label.value_counts().eq(100).all()
                valid = np.isfinite(m) & (m>=0) & (m<=1)
                assert valid.all()
                pairs = x.copy()
                pairs[:,k] = m
                control = x.copy()
                rng = np.random.default_rng(seed)
                for site in subset.site.unique():
                    sel = np.flatnonzero(subset.site.eq(site))
                    control[sel,k] = np.clip(x[sel,k] + rng.permutation(m[sel]-x[sel,k]),0,1)
                for arm, alt in [('base',None),('paired',pairs),('shuffled',control)]:
                    pred = fit_predict(x,y,target,alt)
                    if arm=='base':
                        np.testing.assert_array_equal(pred[:len(cohort)],cohort[f'concept_mixed_{seed}'])
                    preds[arm].append(pred)
            output = cohort[['ROI','label','day']].copy()
            np.testing.assert_array_equal(output.ROI,check.ROI)
            for arm, sequence in preds.items():
                stacked = np.stack(sequence,axis=1)
                vote = classes[(stacked[:,:,None] == classes).sum(1).argmax(1)]
                output[f'{arm}_before'], output[f'{arm}_after'] = np.split(vote,2)
            np.testing.assert_array_equal(output.base_before,check.mixed_before)
            np.testing.assert_array_equal(output.base_after,check.mixed_after)
            truth, days = output.label.to_numpy(), output.day.to_numpy()
            metrics = {arm:edits.results(truth,output[f'{arm}_before'].to_numpy(),
                    output[f'{arm}_after'].to_numpy(),days,classes,True) for arm in preds}
            metrics['paired_edited_vs_shuffled_95'] = local.red.paired(truth,output.shuffled_after.to_numpy(),
                                                      output.paired_after.to_numpy(),days,classes)
            results[tag] = {'rows':len(cohort),'metrics':metrics}
            output.to_csv(OUT/f'{tag}_predictions.csv',index=False)
    local.pilot.write_json(OUT/'metrics.json',results)
    print({tag: {arm: (round(a['macro_f1_before'],5),round(a['macro_f1_after'],5),a['fixed'],a['broken'])
                 for arm,a in group['metrics'].items() if isinstance(a,dict)} for tag,group in results.items()},flush=True)


if __name__=='__main__':
    main()
