"""Test a concept-only EBM trained with label-independent measurement noise."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
PRIOR = RUNS / '026_concept_capacity'
sys.path.insert(0, str(RUNS / '025_full_direct'))
from scale import load_inputs, SEEDS, classify, fit_projection, project, metrics, paired_interval, write_json


def residuals(x, measured, groups, device):
    bank = np.empty_like(measured)
    for a,b in GroupKFold(n_splits=3).split(x, groups=groups):
        if set(groups[a]) & set(groups[b]):
            raise ValueError('Residual fitting leaked a station-day')
        model = fit_projection(x[a], measured[a], 42, 'wide', device, 40)
        bank[b] = project(model,x[b],device) - measured[b]
    return bank - np.median(bank,axis=0)


def fit_head(reference, measured, labels, bank, amplitude):
    x, y = measured, labels
    if amplitude:
        rng = np.random.default_rng(42)
        sampled = bank[rng.integers(len(bank),size=len(x))]
        noisy = measured.copy()
        noisy[:,:16] = np.clip(noisy[:,:16] + amplitude * sampled,
                               measured[:,:16].min(axis=0),measured[:,:16].max(axis=0))
        x, y = np.vstack((measured,noisy)), np.concatenate((labels,labels))
    counts = pd.Series(y).value_counts()
    weights = pd.Series(y).map(counts).to_numpy(dtype=float) ** -1
    return clone(reference).fit(x,y,sample_weight=weights/weights.mean())


def scoring(head, vector, measured, truth, classes):
    pred, replacement = classify(head,vector), classify(head,measured)
    correct, oracle_correct = pred == truth, replacement == truth
    repaired = int((~correct & oracle_correct).sum())
    broken = int((correct & ~oracle_correct).sum())
    return {**metrics(truth,pred,classes), 'measured_macro_f1':metrics(truth,replacement,classes)['macro_f1'],
            'corrected':repaired, 'broken':broken,'replacement_net':repaired-broken}, pred


def summarize(seeds):
    return {k:float(np.mean([v[k] for v in seeds.values()]))
            for k in ('macro_f1','accuracy','measured_macro_f1','corrected','broken','replacement_net')}


def main():
    index,x,y,train,dev,val,inner,_,reference,_,classes = load_inputs()
    if json.loads((PRIOR / 'frozen_selection.json').read_text())['winner'] != 'wider':
        raise ValueError('Requires the frozen wider concept head')
    labels = index['class'].to_numpy()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    bank = residuals(x[inner],y[inner,:16],index.loc[inner,'day_group'].to_numpy(),device)
    np.save(OUT / 'source_residual_bank.npy',bank,allow_pickle=False)
    forecasts = {}
    for seed in SEEDS:
        fitted = fit_projection(x[inner],y[inner,:16],seed,'wide',device,40)
        forecasts[seed] = np.column_stack((project(fitted,x[val],device),y[val,16:]))
    options = {'clean':0.,'noise_half':.5,'noise_full':1.}
    results = {}
    for name, amplitude in options.items():
        head = fit_head(reference,y[inner],labels[inner],bank,amplitude)
        per_seed = {seed:scoring(head,v,y[val],labels[val],classes)[0] for seed,v in forecasts.items()}
        results[name] = {'mean':summarize(per_seed),'seeds':per_seed}
        write_json(OUT / 'source_validation_partial.json',results)
        print(name,results[name]['mean'],flush=True)
    base = results['clean']['mean']
    eligible = []
    for name in ('noise_half','noise_full'):
        scores = results[name]['mean']
        if (scores['macro_f1'] >= base['macro_f1'] + .005 and
                scores['measured_macro_f1'] >= base['measured_macro_f1'] - .005 and
                scores['replacement_net'] >= max(0,base['replacement_net'])):
            eligible.append(name)
    winner = max(eligible,key=lambda k:results[k]['mean']['macro_f1']) if eligible else None
    write_json(OUT / 'frozen_selection.json', {'winner':winner, 'source_validation':results,
               'selection_rules': {'min_predicted_macro_f1_gain':.005, 'max_measured_macro_f1_loss':.005,
                                   'replacement_net_at_least_clean_and_nonnegative':True},
               'residual_fit':'three grouped folds within inner training; centered and sampled independently of labels'})
    print('selection',winner,flush=True)
    if winner is None:
        return
    head = fit_head(reference,y[train],labels[train],bank,options[winner])
    joblib.dump(head,OUT / 'robust_ebm.joblib')
    scores, old, rows = {}, {}, []
    for seed in SEEDS:
        with np.load(PRIOR / f'concepts_seed{seed}.npz',allow_pickle=False) as artifact:
            if artifact['ROI'].tolist() != index.loc[dev,'ROI'].tolist():
                raise ValueError('Development concept order differs')
            vector = artifact['predicted']
        scores[seed], pred = scoring(head,vector,y[dev],labels[dev],classes)
        old[seed], prior_pred = scoring(reference,vector,y[dev],labels[dev],classes)
        rows.append(index.loc[dev,['ROI','day_group','class']].assign(seed=seed, selected=pred, baseline=prior_pred))
    table = pd.concat(rows)
    table.to_csv(OUT / 'development_predictions.csv',index=False)
    write_json(OUT / 'development_metrics.json', {'winner':winner,'selected':summarize(scores),'baseline':summarize(old),
               'selected_seeds':scores,'paired_gain_95':paired_interval(table,'selected','baseline',classes),
               'reserved_test_evaluated':False,'da_flowcam_evaluated':False})
    print('development',summarize(scores),flush=True)


if __name__ == '__main__':
    main()
