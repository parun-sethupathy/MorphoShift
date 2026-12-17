"""Select a clean additive head using station-day out-of-fold concept predictions."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
ENSEMBLE = RUNS / '029_concept_ensemble'
CAPACITY = RUNS / '026_concept_capacity'
sys.path.insert(0, str(RUNS / '025_full_direct'))
from scale import load_inputs, SEEDS, classify, fit_projection, project, metrics, write_json
from extract import digest

OPTIONS = {'base': (400,1.), 'rounds600': (600,1.), 'weight075': (400,.75)}


def fit(head, measured, labels, name):
    rounds, power = OPTIONS[name]
    y = pd.Series(labels)
    w = y.map(y.value_counts()).to_numpy(dtype=float) ** -power
    return clone(head).set_params(max_rounds=rounds).fit(measured,labels,sample_weight=w/w.mean())


def scores(truth, pred, measured, classes):
    good, oracle = truth == pred, truth == measured
    repaired = int((~good & oracle).sum())
    broken = int((good & ~oracle).sum())
    return {'predicted_macro_f1':metrics(truth,pred,classes)['macro_f1'],
            'measured_macro_f1':metrics(truth,measured,classes)['macro_f1'],
            'corrected':repaired, 'broken':broken,'replacement_net':repaired-broken}


def oof_concepts(a, b, x, y, cues, focus, device):
    predictions, specialties = [], []
    if focus:
        s = np.column_stack((x,(cues-cues[a].mean(axis=0))/np.maximum(cues[a].std(axis=0),1e-8)))
    for seed in SEEDS:
        model = fit_projection(x[a],y[a,:16],seed,'wide',device,40)
        predictions.append(project(model,x[b],device))
        if focus:
            model = fit_projection(s[a],y[a][:,focus],seed,'wide',device,40)
            specialties.append(project(model,s[b],device))
    prediction = np.mean(predictions,axis=0)
    if focus:
        prediction[:,focus] = np.mean(specialties,axis=0)
    return np.column_stack((prediction,y[b,16:]))


def main():
    idx,x,y,train,dev,_,_,_,head,names,classes = load_inputs()
    labels = idx['class'].to_numpy()
    ensemble_cfg = json.loads((ENSEMBLE / 'frozen_selection.json').read_text())
    if not ensemble_cfg['ensemble_qualified'] or not (ENSEMBLE / 'development_concepts.npz').exists():
        raise ValueError('Ensemble source qualification and artifact required')
    focus = [names.index(n) for n in ensemble_cfg['enabled_specialists']]
    with np.load(CAPACITY / 'symmetry_cues.npz',allow_pickle=False) as stored:
        if stored['ROI'].tolist() != idx.ROI.tolist():
            raise ValueError('Symmetry cue order changed')
        cues = stored['cues']
    write_json(OUT / 'config.json', {'split_roles':'training station-days only for selection','options':OPTIONS,
               'folds':3,'seed':42,'ensemble_config_sha256':digest(ENSEMBLE / 'frozen_selection.json'),
               'criteria':{'predicted_f1_gain':.005,'max_measured_f1_loss':.003,'net_replacements_nonnegative':True,
                           'min_folds_improved':2}})
    source = np.flatnonzero(train)
    group = idx.day_group.to_numpy()
    split = StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    frames, results = [], {}
    for k,(i,j) in enumerate(split.split(x[source],labels[source],group[source])):
        a,b = source[i],source[j]
        if set(group[a]) & set(group[b]) or set(labels[b]) != set(classes) or set(labels[a]) != set(classes):
            raise ValueError('Fold group overlap or missing classes')
        filename = OUT / f'source_fold{k}.csv'
        if filename.exists():
            rows = pd.read_csv(filename)
            if rows.ROI.tolist() != idx.loc[b,'ROI'].tolist():
                raise ValueError('Saved fold order changed')
        else:
            vector = oof_concepts(a,b,x,y,cues,focus,device)
            rows = idx.loc[b,['ROI','day_group','class']].copy()
            for name in OPTIONS:
                candidate = fit(head,y[a],labels[a],name)
                rows[name] = classify(candidate,vector)
                rows[f'{name}_measured'] = classify(candidate,y[b])
                print('fold',k,name,scores(labels[b],rows[name],rows[f'{name}_measured'],classes),flush=True)
            rows.to_csv(filename,index=False)
        frames.append(rows)
        results[k] = {name:scores(rows['class'],rows[name],rows[f'{name}_measured'],classes) for name in OPTIONS}
    oof = pd.concat(frames,ignore_index=True)
    if len(oof) != oof.ROI.nunique() or set(oof.ROI) != set(idx.loc[train,'ROI']):
        raise ValueError('Incomplete out-of-fold ROI coverage')
    pooled = {name:scores(oof['class'],oof[name],oof[f'{name}_measured'],classes) for name in OPTIONS}
    base = pooled['base']
    eligible = [name for name,v in pooled.items() if v['predicted_macro_f1'] >= base['predicted_macro_f1']+.005
                and v['measured_macro_f1'] >= base['measured_macro_f1']-.003
                and v['replacement_net'] >= max(0,base['replacement_net'])
                and sum(f[name]['predicted_macro_f1'] > f['base']['predicted_macro_f1'] for f in results.values())>=2]
    winner = max(eligible,key=lambda name:pooled[name]['predicted_macro_f1']) if eligible else None
    write_json(OUT / 'frozen_selection.json', {'winner':winner,'pooled_source':pooled,'folds':results})
    print('selection',winner,pooled,flush=True)
    if winner is None:
        return
    candidate = fit(head,y[train],labels[train],winner)
    with np.load(ENSEMBLE / 'development_concepts.npz',allow_pickle=False) as saved:
        if saved['ROI'].tolist() != idx.loc[dev,'ROI'].tolist():
            raise ValueError('Development concept order changed')
        vector = saved['predicted']
    rows = idx.loc[dev,['ROI','day_group','class']].copy()
    for name, chosen in (('base',head),('selected',candidate)):
        rows[name] = classify(chosen,vector)
        rows[f'{name}_measured'] = classify(chosen,y[dev])
    comparison = {name:scores(labels[dev],rows[name],rows[f'{name}_measured'],classes) for name in ('base','selected')}
    rows.to_csv(OUT / 'development_predictions.csv',index=False)
    write_json(OUT / 'development_metrics.json', {'winner':winner,'comparison':comparison,
               'reserved_test_evaluated':False,'da_flowcam_evaluated':False})
    joblib.dump(candidate,OUT / 'selected_ebm.joblib')
    print('development',comparison,flush=True)


if __name__ == '__main__':
    main()
