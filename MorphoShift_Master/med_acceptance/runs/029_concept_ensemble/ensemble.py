"""Try averaging concept estimates and focused predictors without averaging class logits."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
PRIOR = RUNS / '026_concept_capacity'
sys.path.insert(0,str(RUNS / '025_full_direct'))
from scale import load_inputs, SEEDS, classify, fit_projection, project, metrics, paired_interval, write_json


def main():
    idx,x,y,train,dev,val,inner,_,head,names,classes = load_inputs()
    focus = [names.index('half_turn_asymmetry_over_span'),names.index('Eccentricity')]
    with np.load(PRIOR / 'symmetry_cues.npz',allow_pickle=False) as saved:
        if saved['ROI'].tolist() != idx.ROI.tolist():
            raise ValueError('Symmetry cue ROI mismatch')
        cues = saved['cues']
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def specialist_features(mask):
        return np.column_stack((x,(cues-cues[mask].mean(axis=0))/np.maximum(cues[mask].std(axis=0),1e-8)))

    s = specialist_features(inner)
    iqr = np.quantile(y[inner,:16],.75,axis=0)-np.quantile(y[inner,:16],.25,axis=0)
    broad, narrow = [], []
    for seed in SEEDS:
        general = fit_projection(x[inner],y[inner,:16],seed,'wide',device,40)
        expert = fit_projection(s[inner],y[inner][:,focus],seed,'wide',device,40)
        broad.append(project(general,x[val],device))
        narrow.append(project(expert,s[val],device))
    broad, narrow = np.stack(broad), np.stack(narrow)
    base = y[val,:16]
    all_errors = (np.abs(broad-base)/iqr).mean(axis=(1,2))
    average = broad.mean(axis=0)
    average_errors = (np.abs(average-base)/iqr).mean(axis=0)
    ensemble_ok = average_errors.mean() <= min(.97*all_errors.mean(), all_errors.min())
    narrow_error = np.abs(narrow-base[:,focus]).mean(axis=1)
    broad_error = np.abs(broad[:,:,focus]-base[:,focus]).mean(axis=1)
    focus_err = (np.abs(narrow.mean(axis=0)-base[:,focus])/iqr[focus]).mean(axis=0)
    enabled = (focus_err <= .95*average_errors[focus]) & ((narrow_error < broad_error).sum(axis=0)>=2)
    use = [focus[i] for i in np.flatnonzero(enabled)]
    frozen = {'ensemble_qualified':bool(ensemble_ok), 'enabled_specialists':[names[k] for k in use],
              'single_seed_source_nmae':all_errors.tolist(), 'ensemble_source_nmae':float(average_errors.mean()),
              'specialist_source_nmae':{names[k]:float(focus_err[j]) for j,k in enumerate(focus)},
              'ensemble_per_focus_source_nmae':{names[k]:float(average_errors[k]) for k in focus},
              'focus_reason':'exploratory development replacement audit; selection on source only',
              'choice_thresholds':{'ensemble_relative':.03,'specialist_relative':.05,'seed_wins':2}}
    write_json(OUT / 'frozen_selection.json',frozen)
    print('source selection',frozen,flush=True)
    if not ensemble_ok:
        return

    vectors = []
    for seed in SEEDS:
        with np.load(PRIOR / f'concepts_seed{seed}.npz',allow_pickle=False) as saved:
            if saved['ROI'].tolist() != idx.loc[dev,'ROI'].tolist():
                raise ValueError('Development order changed')
            vectors.append(saved['predicted'])
    vector = np.mean(vectors,axis=0)
    if use:
        s = specialist_features(train)
        preds = []
        for seed in SEEDS:
            expert = fit_projection(s[train],y[train][:,use],seed,'wide',device,40)
            state = {**expert,'network':{k:v.cpu() for k,v in expert['network'].state_dict().items()},
                     'cue_mean':cues[train].mean(axis=0),'cue_std':cues[train].std(axis=0),'names':[names[k] for k in use]}
            torch.save(state,OUT / f'specialist_seed{seed}.pt')
            preds.append(project(expert,s[dev],device))
        vector[:,use] = np.mean(preds,axis=0)
    labels = idx.loc[dev,'class'].to_numpy()
    pred = classify(head,vector)
    oracle = classify(head,y[dev])
    base = pd.read_csv(PRIOR / 'development_predictions.csv')
    output = idx.loc[dev,['ROI','day_group','class']].assign(prediction=pred)
    table = []
    for seed in SEEDS:
        base_rows = base.loc[base.seed.eq(seed),['ROI','selected']].rename(columns={'selected':'single_seed'})
        table.append(output.assign(seed=seed).merge(base_rows,on='ROI',validate='one_to_one'))
    output.to_csv(OUT / 'development_predictions.csv',index=False)
    np.savez(OUT / 'development_concepts.npz', ROI=output.ROI.to_numpy(dtype='U'), predicted=vector)
    measured_ok = oracle == labels
    predicted_ok = pred == labels
    result = {**metrics(labels,pred,classes), 'replaced_corrected':int((~predicted_ok & measured_ok).sum()),
              'replaced_broken':int((predicted_ok & ~measured_ok).sum()),
              'paired_gain_95':paired_interval(pd.concat(table),'prediction','single_seed',classes),
              'reserved_test_evaluated':False,'da_flowcam_evaluated':False}
    write_json(OUT / 'development_metrics.json',result)
    print('development',result['macro_f1'],result['replaced_corrected'],result['replaced_broken'],flush=True)


if __name__ == '__main__':
    main()
