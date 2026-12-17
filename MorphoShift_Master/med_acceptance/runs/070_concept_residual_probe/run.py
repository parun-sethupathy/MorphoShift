"""Probe how much class information lies in measured-versus-estimated differences."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
PREVIOUS = OUT.parent/'069_measured_vs_estimated'


def main():
    spec = importlib.util.spec_from_file_location('previous069',PREVIOUS/'run.py')
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    local, prior, fit, by_site, _, cols, direct_fit, labels, refs = previous.inputs()
    classes = np.asarray(local.GROUPS)
    result = {}
    with threadpool_limits(limits=3):
        for site, ref in refs.items():
            o = pd.read_csv(PREVIOUS/f'{site}_predictions.csv')
            fixed = pd.read_csv(prior.MIXED/f'{site}_predictions.csv').set_index('ROI').loc[o.ROI]
            assert o.label.tolist()==fixed.label.tolist()
            known = ref.loc[o.ROI].to_numpy()
            estimated = by_site[site].loc[o.ROI].to_numpy()[:,cols]
            residual = estimated-known
            joint = np.column_stack((known,residual))
            pred = {key:[] for key in ('measured','quadratic','residual','joint','shuffled')}
            for seed, subset in labels.groupby('seed'):
                train = direct_fit.loc[subset.ROI].to_numpy()
                err = fit.loc[subset.ROI].to_numpy()[:,cols]-train
                assert len(train)==500 and subset.label.value_counts().eq(100).all()
                rng = np.random.default_rng(seed)
                shuffled = err.copy()
                for block in subset.site.unique():
                    index = np.flatnonzero(subset.site.eq(block))
                    shuffled[index] = err[rng.permutation(index)]
                for arm,x,target in [('measured',train,known),('residual',err,residual),
                                     ('joint',np.column_stack((train,err)),joint),
                                     ('shuffled',np.column_stack((train,shuffled)),joint)]:
                    pred[arm].append(local.fit_predict(x,subset.label,target))
                q = make_pipeline(StandardScaler(),PolynomialFeatures(degree=2,include_bias=False),
                    StandardScaler(),LogisticRegression(C=1,class_weight='balanced',max_iter=1000,random_state=42))
                q.fit(train,subset.label)
                assert q.steps[-1][1].n_iter_.max()<1000
                pred['quadratic'].append(q.predict(known))
            for name, p in pred.items():
                grid = np.stack(p,axis=1)
                o[name] = classes[(grid[:,:,None]==classes).sum(1).argmax(1)]
            np.testing.assert_array_equal(o.measured,o.measure6)
            truth, days = o.label.to_numpy(), o.day.to_numpy()
            result[site] = {'rows':len(o),'scores': {k:f1_score(truth,o[k],labels=classes,average='macro',zero_division=0)
                            for k in pred},
                            'joint_minus_control_95':{k:local.red.paired(truth,o[k].to_numpy(),o.joint.to_numpy(),days,classes)
                                                      for k in ('measured','quadratic','shuffled')}}
            o[['ROI','label','day',*pred]].to_csv(OUT/f'{site}_predictions.csv',index=False)
    local.pilot.write_json(OUT/'metrics.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()
