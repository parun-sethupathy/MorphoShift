"""Test whether coarser named values make measured corrections more reliable."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
sys.path.insert(0,str(RUNS/'030_head_tradeoff'))
from compare import load_inputs, oof_concepts, fit, scores, classify, write_json


def edges(values, count):
    return [np.unique(np.quantile(values[:,k],np.arange(1,count)/count)) for k in range(16)]


def discretize(values, cutpoints):
    if cutpoints is None:
        return values
    result = values.copy()
    for k,cut in enumerate(cutpoints):
        result[:,k] = np.searchsorted(cut,result[:,k],side='right')
    return result


def examine(reference, measured, labels, forecast, holdout, truth, classes, count):
    cutpoints = edges(measured,count) if count else None
    model = fit(reference,discretize(measured,cutpoints),labels,'base')
    predicted = classify(model,discretize(forecast,cutpoints))
    oracle = classify(model,discretize(holdout,cutpoints))
    return scores(truth,predicted,oracle,classes),model,cutpoints


def main():
    idx,x,y,train,dev,val,inner,_,reference,names,classes = load_inputs()
    labels = idx['class'].to_numpy()
    cfg = json.loads((RUNS/'029_concept_ensemble/frozen_selection.json').read_text())
    focus = [names.index(k) for k in cfg['enabled_specialists']]
    with np.load(RUNS/'026_concept_capacity/symmetry_cues.npz',allow_pickle=False) as saved:
        if saved['ROI'].tolist() != idx.ROI.tolist():
            raise ValueError('Cue ROI order differs')
        cues = saved['cues']
    a,b = np.flatnonzero(inner),np.flatnonzero(val)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    forecast = oof_concepts(a,b,x,y,cues,focus,device)
    results = {}
    for count in (0,8,16):
        result,_,_ = examine(reference,y[a],labels[a],forecast,y[b],labels[b],classes,count)
        results[count] = result
        print('bins',count,result,flush=True)
        write_json(OUT/'source_partial.json',results)
    base = results[0]
    eligible = [k for k,v in results.items() if k and v['predicted_macro_f1']>=base['predicted_macro_f1']-.005
                and v['measured_macro_f1']>=base['measured_macro_f1']-.005
                and v['replacement_net']>=max(0,base['replacement_net']+10)]
    winner = max(eligible,key=lambda k:results[k]['replacement_net']) if eligible else None
    write_json(OUT/'frozen_selection.json',{'bins':winner,'source_validation':results,
               'criteria':'predicted and measured macro-F1 drops <=.005, replacement net nonnegative and at least 10 better',
               'binned_concepts':names[:16],'direct_concepts_unchanged':names[16:]})
    print('selection',winner,flush=True)
    if winner is None:
        return
    with np.load(RUNS/'029_concept_ensemble/development_concepts.npz',allow_pickle=False) as saved:
        if saved['ROI'].tolist() != idx.loc[dev,'ROI'].tolist():
            raise ValueError('Development order differs')
        forecast = saved['predicted']
    baseline = scores(labels[dev],classify(reference,forecast),classify(reference,y[dev]),classes)
    revised,model,cutpoints = examine(reference,y[train],labels[train],forecast,y[dev],labels[dev],classes,winner)
    joblib.dump(model,OUT/'binned_ebm.joblib')
    write_json(OUT/'development_metrics.json',{'bins':winner,'baseline':baseline,'candidate':revised,
               'cutpoints':dict(zip(names[:16],[c.tolist() for c in cutpoints])),
               'reserved_test_evaluated':False,'da_flowcam_evaluated':False})
    print('development',baseline,revised,flush=True)


if __name__ == '__main__':
    main()
