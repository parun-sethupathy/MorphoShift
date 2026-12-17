"""Assess whether measurement-only calibration helps estimated concept fidelity."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
PREVIOUS = RUNS/'069_measured_vs_estimated'


def fit_map(x, measured):
    x, measured = x.astype(float), measured.astype(float)
    center_x, center_m = x.mean(0), measured.mean(0)
    delta = x-center_x
    var = np.square(delta).sum(0)
    assert (var>0).all()
    slope = np.maximum(0, (delta*(measured-center_m)).sum(0)/var)
    return slope, center_m-slope*center_x, measured.min(0), measured.max(0)


def apply_map(x, cols, calibration):
    slope, bias, lo, hi = calibration
    result = x.copy()
    result[:,cols] = np.clip(x[:,cols]*slope+bias, lo, hi)
    return result


def main():
    test = np.array([[1.,2.],[2.,4.],[3.,6.]])
    np.testing.assert_allclose(apply_map(test,[0,1],fit_map(test,test*2+1)),test*2+1)
    spec = importlib.util.spec_from_file_location('previous069',PREVIOUS/'run.py')
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    local, prior, fit, by_site, names, cols, direct_fit, labels, refs = previous.inputs()
    all_labels = pd.read_csv(prior.MIXED/'fit_labels.csv')
    classes = np.asarray(local.GROUPS)
    reference = direct_fit.loc[labels.ROI.unique()].to_numpy()
    iqr = np.diff(np.quantile(reference,[.25,.75],axis=0),axis=0).ravel()
    assert (iqr>0).all()
    arms = ('med','whoi','mixed')
    result = {}
    with threadpool_limits(limits=3):
        for site, ref in refs.items():
            o = pd.read_csv(PREVIOUS/f'{site}_predictions.csv',usecols=['ROI','label','day','estimate23'])
            known = ref.loc[o.ROI].to_numpy()
            target = by_site[site].loc[o.ROI].to_numpy()
            fixed = pd.read_csv(prior.MIXED/f'{site}_predictions.csv').set_index('ROI').loc[o.ROI]
            scores = {k:[] for k in ['baseline', *arms, *(f'{k}_fixed_head' for k in arms)]}
            error = {k:[] for k in ('baseline', *arms)}
            for seed, subset in labels.groupby('seed'):
                train = fit.loc[subset.ROI].to_numpy()
                baseline = local.fit_predict(train,subset.label,target)
                np.testing.assert_array_equal(baseline,fixed[f'concept_mixed_{seed}'])
                scores['baseline'].append(baseline)
                error['baseline'].append(np.abs(target[:,cols]-known).mean(0)/iqr)
                for arm in arms:
                    calibration = all_labels.loc[all_labels.seed.eq(seed)&all_labels.arm.eq(arm),'ROI']
                    assert len(calibration)==500 and calibration.is_unique
                    assert set(calibration).isdisjoint(o.ROI)
                    c = fit_map(fit.loc[calibration].to_numpy()[:,cols],direct_fit.loc[calibration].to_numpy())
                    adjusted = apply_map(target,cols,c)
                    adjusted_train = apply_map(train,cols,c)
                    np.testing.assert_array_equal(np.delete(adjusted,cols,axis=1),np.delete(target,cols,axis=1))
                    scores[arm].append(local.fit_predict(adjusted_train,subset.label,adjusted))
                    scores[f'{arm}_fixed_head'].append(local.fit_predict(train,subset.label,adjusted))
                    error[arm].append(np.abs(adjusted[:,cols]-known).mean(0)/iqr)
            for k,p in scores.items():
                a = np.stack(p,axis=1)
                o[k] = classes[(a[:,:,None]==classes).sum(1).argmax(1)]
            np.testing.assert_array_equal(o.baseline,o.estimate23)
            truth, days = o.label.to_numpy(), o.day.to_numpy()
            result[site] = {'rows':len(o),'scores':{k:f1_score(truth,o[k],labels=classes,average='macro',zero_division=0)
                for k in scores},'delta_95':{k:local.red.paired(truth,o.baseline.to_numpy(),o[k].to_numpy(),days,classes)
                for k in scores if k!='baseline'},'normalized_mae':{k:dict(zip(names,np.mean(v,axis=0))) for k,v in error.items()},
                'relative_mae_change':{k:float(np.mean(error[k])/np.mean(error['baseline'])-1) for k in arms}}
            o.to_csv(OUT/f'{site}_predictions.csv',index=False)
    local.pilot.write_json(OUT/'metrics.json',result)
    print({s:{'scores':v['scores'],'relative_mae_change':v['relative_mae_change']} for s,v in result.items()},flush=True)


if __name__=='__main__':
    main()
