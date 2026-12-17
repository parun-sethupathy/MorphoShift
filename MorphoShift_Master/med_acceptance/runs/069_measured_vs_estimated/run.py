"""Isolate estimation error for six common measurements at equal fit budgets."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent


def load(name, folder):
    spec = importlib.util.spec_from_file_location(name, RUNS/folder/'run.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def values(frame, names, logs):
    x = frame[names].to_numpy(dtype=float, copy=True)
    for j,name in enumerate(names):
        if name in logs:
            keep = x[:,j]>0
            x[~keep,j] = np.nan
            x[keep,j] = np.log1p(x[keep,j])
        else:
            x[(x[:,j]<0)|(x[:,j]>1),j] = np.nan
    return pd.DataFrame(x,columns=names,index=frame.index)


def recipes(concepts, direct, cols):
    changed = concepts.copy()
    changed[:,cols] = direct
    return {'estimate6':concepts[:,cols], 'measure6':direct, 'estimate23':concepts, 'mixed23':changed}


def inputs():
    prior = load('prior066','066_mixed_intervention')
    local = load('local056','056_whoi_label_budget')
    _, fit, by_site, _, _ = prior.inputs(local)
    pilot = local.pilot
    names = list(local.red.CONCEPTS)
    cfg = json.loads((local.prior/'config.json').read_text())
    assert pilot.digest(local.prior/'manifest.csv') == cfg['manifest_sha256']
    cols = [cfg['schema'].index(k) for k in names]
    idx, _, targets, _, _, _, _, _, _, target_names, _ = pilot.load_inputs()
    assert [target_names[i] for i in cols] == names
    med = pd.DataFrame(targets[:,cols],columns=names,index=idx.ROI)
    whoi = values(pd.read_csv(local.WHOI/'measurements.csv').set_index('ROI'),names,local.red.LOG)
    raw = pd.read_csv(RUNS/'045_external_redsea/audit_manifest.csv')
    redsea = values(raw.set_index(raw.image.str.removesuffix('.png')),names,local.red.LOG)
    direct_fit = pd.concat((med, whoi), verify_integrity=True)
    labels = pd.read_csv(prior.MIXED/'fit_labels.csv')
    labels = labels.loc[labels.arm.eq('mixed')]
    return local, prior, fit, by_site, names, cols, direct_fit, labels, {'whoi':whoi, 'redsea':redsea}


def main():
    local, prior, fit, by_site, names, cols, direct_fit, labels, references = inputs()
    classes = np.asarray(local.GROUPS)
    result = {}
    with threadpool_limits(limits=3):
        for site, direct in references.items():
            cohort = pd.read_csv(prior.MIXED/f'{site}_predictions.csv')
            full = by_site[site].loc[cohort.ROI].to_numpy()
            known = direct.loc[cohort.ROI].to_numpy()
            good = np.isfinite(known).all(axis=1)
            coverage = cohort.assign(valid=good).groupby('label').valid.mean()
            assert good.mean() >= .95 and coverage.ge(.90).all()
            o = cohort.loc[good,['ROI','label','day']].copy()
            truth, days = o.label.to_numpy(), o.day.to_numpy()
            target = recipes(full[good], known[good], cols)
            preds = {key:[] for key in target}
            for seed, subset in labels.groupby('seed'):
                x = fit.loc[subset.ROI].to_numpy()
                m = direct_fit.loc[subset.ROI].to_numpy()
                assert np.isfinite(m).all() and subset.label.value_counts().eq(100).all()
                for key, predictors in recipes(x,m,cols).items():
                    pred = local.fit_predict(predictors,subset.label,target[key])
                    if key=='estimate23':
                        np.testing.assert_array_equal(pred,cohort.loc[good,f'concept_mixed_{seed}'])
                    preds[key].append(pred)
            scores = {}
            for key, p in preds.items():
                array = np.stack(p,axis=1)
                o[key] = classes[(array[:,:,None]==classes).sum(1).argmax(1)]
                scores[key] = f1_score(truth,o[key],labels=classes,average='macro',zero_division=0)
            ref = direct_fit.loc[labels.ROI.unique()].to_numpy()
            scale = np.diff(np.quantile(ref,[.25,.75],axis=0),axis=0).ravel()
            diff = full[good][:,cols] - known[good]
            errors = {name:{'mae':float(np.abs(delta).mean()),'bias':float(delta.mean()),
                            'iqr':float(iqr),'iqr_mae':float(np.abs(delta).mean()/iqr) if iqr>0 else None}
                      for name,delta,iqr in zip(names,diff.T,scale)}
            result[site] = {'rows':len(o),'coverage':coverage.to_dict(),'scores':scores,'error':errors,
                'measure6_minus_estimate6_95':local.red.paired(truth,o.estimate6.to_numpy(),o.measure6.to_numpy(),days,classes),
                'mixed23_minus_estimate23_95':local.red.paired(truth,o.estimate23.to_numpy(),o.mixed23.to_numpy(),days,classes)}
            o.to_csv(OUT/f'{site}_predictions.csv',index=False)
    local.pilot.write_json(OUT/'metrics.json',result)
    print({site:{k:v for k,v in d.items() if k not in ('error','coverage')} for site,d in result.items()},flush=True)


if __name__=='__main__':
    main()
