"""Test an explicit, measurement-only contrast-symmetry extension to the bottleneck."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
sys.path.insert(0,str(RUNS / '025_full_direct'))
from scale import load_inputs, write_json

CANDIDATES = ('contrast_vertical_reflection_difference','contrast_horizontal_reflection_difference',
              'contrast_half_turn_difference','contrast_quarter_turn_difference')


def fit(reference,x,y,names):
    labels = pd.Series(y)
    weight = labels.map(labels.value_counts()).to_numpy(dtype=float) ** -1
    model = clone(reference).set_params(feature_names=names).fit(x,y,sample_weight=weight/weight.mean())
    if model.interactions != 0 or list(model.feature_names_in_) != names:
        raise ValueError('Classifier interface changed')
    return model


def score(y,p,classes):
    return float(f1_score(y,p,labels=classes,average='macro',zero_division=0))


def main():
    idx,x,y,train,dev,_,_,_,head,names,classes = load_inputs()
    with np.load(RUNS / '026_concept_capacity/symmetry_cues.npz',allow_pickle=False) as artifact:
        if artifact['ROI'].tolist() != idx.ROI.tolist():
            raise ValueError('Symmetry cues out of order')
        cues = artifact['cues']
    if not np.isfinite(cues).all():
        raise ValueError('Nonfinite symmetry values')
    matrix = np.column_stack((y,cues))
    correlations = pd.DataFrame(matrix[train],columns=names+list(CANDIDATES)).corr(method='spearman').abs()
    kept, report = [], {}
    for i,name in enumerate(CANDIDATES):
        q = np.quantile(cues[train,i],[.25,.75])
        with_old = correlations.loc[name,names+[CANDIDATES[k] for k in kept]]
        finite = not with_old.isna().any()
        maximum = float(with_old.max()) if finite else None
        keep = bool(finite and maximum < .90 and q[1] > q[0])
        report[name] = {'source_iqr':float(q[1]-q[0]),'maximum_absolute_spearman':maximum,'retain':keep}
        if keep:
            kept.append(i)
    names_full = names + [CANDIDATES[k] for k in kept]
    write_json(OUT / 'frozen_concepts.json',{'concepts':names_full,'audit':report,
               'maximum_correlation':.90,'source_labels_used_for_concept_choice':False})
    print('retained',names_full[19:],flush=True)
    if not kept:
        return
    expanded = np.column_stack((y,cues[:,kept]))
    labels = idx['class'].to_numpy()
    day = idx.day_group.to_numpy()
    positions = np.flatnonzero(train)
    split = StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42)
    folds = []
    for k,(a,b) in enumerate(split.split(x[train],labels[train],day[train])):
        a,b = positions[a],positions[b]
        old = pd.read_csv(RUNS / f'030_head_tradeoff/source_fold{k}.csv')
        if old.ROI.tolist() != idx.loc[b,'ROI'].tolist() or set(day[a]) & set(day[b]):
            raise ValueError('Prior fold baseline is incompatible')
        model = fit(head,expanded[a],labels[a],names_full)
        old['expanded_measured'] = model.predict(expanded[b])
        old.to_csv(OUT / f'source_fold{k}.csv',index=False)
        folds.append(old)
        print('fold',k,score(labels[b],old.base_measured,classes),score(labels[b],old.expanded_measured,classes),flush=True)
    pooled = pd.concat(folds)
    base = score(pooled['class'],pooled.base_measured,classes)
    improved = score(pooled['class'],pooled.expanded_measured,classes)
    wins = sum(score(t['class'],t.expanded_measured,classes) > score(t['class'],t.base_measured,classes) for t in folds)
    qualify = improved >= base+.005 and wins>=2
    write_json(OUT / 'source_selection.json',{'base_macro_f1':base,'expanded_macro_f1':improved,'fold_wins':wins,
               'qualified':bool(qualify),'criteria':'at least .005 pooled gain and two winning folds'})
    print('source pooled',base,improved,'qualify',qualify,flush=True)
    if not qualify:
        return
    model = fit(head,expanded[train],labels[train],names_full)
    with np.load(RUNS / '029_concept_ensemble/development_concepts.npz',allow_pickle=False) as artifact:
        if artifact['ROI'].tolist() != idx.loc[dev,'ROI'].tolist():
            raise ValueError('Development concept order changed')
        inputs = artifact['predicted']
    rows = idx.loc[dev,['ROI','day_group','class']].copy()
    rows['base'] = head.predict(inputs)
    rows['base_measured'] = head.predict(y[dev])
    rows['expanded'] = model.predict(np.column_stack((inputs,cues[dev][:,kept])))
    rows['expanded_measured'] = model.predict(expanded[dev])
    result = {}
    for k in ('base','expanded'):
        correct, measured = rows[k].eq(rows['class']),rows[f'{k}_measured'].eq(rows['class'])
        result[k] = {'macro_f1':score(rows['class'],rows[k],classes),
                     'measured_macro_f1':score(rows['class'],rows[f'{k}_measured'],classes),
                     'replacement_net':int(measured.sum()-correct.sum())}
    rows.to_csv(OUT / 'development_predictions.csv',index=False)
    write_json(OUT / 'development_metrics.json',{'scores':result,'reserved_test_evaluated':False,
               'da_flowcam_evaluated':False,'promote':result['expanded']['macro_f1'] >= result['base']['macro_f1']+.005 and
               result['expanded']['replacement_net'] >= max(0,result['base']['replacement_net'])})
    joblib.dump(model,OUT / 'expanded_ebm.joblib')
    print('development',result,flush=True)


if __name__ == '__main__':
    main()
