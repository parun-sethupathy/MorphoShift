"""Check if a narrowly scoped numeric concept correction helps more consistently."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
sys.path.insert(0,str(RUNS / '030_head_tradeoff'))
from compare import load_inputs, oof_concepts, fit, scores, classify, write_json


def edit(vector, measured, column, iqr):
    apply = np.abs(vector[:,column] - measured[:,column]) >= .5 * iqr
    result = vector.copy()
    result[apply,column] = measured[apply,column]
    return result, apply


def main():
    idx,x,y,train,dev,val,inner,_,reference,names,classes = load_inputs()
    labels = idx['class'].to_numpy()
    config = json.loads((RUNS / '029_concept_ensemble/frozen_selection.json').read_text())
    focus = [names.index(n) for n in config['enabled_specialists']]
    with np.load(RUNS / '026_concept_capacity/symmetry_cues.npz',allow_pickle=False) as stored:
        if stored['ROI'].tolist() != idx.ROI.tolist():
            raise ValueError('Symmetry cue order changed')
        cues = stored['cues']
    a,b = np.flatnonzero(inner),np.flatnonzero(val)
    iqr = np.quantile(y[a,:16],.75,axis=0)-np.quantile(y[a,:16],.25,axis=0)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    vector = oof_concepts(a,b,x,y,cues,focus,device)
    head = fit(reference,y[a],labels[a],'base')
    pred = classify(head,vector)
    group_parts = list(GroupKFold(n_splits=3).split(vector,groups=idx.loc[val,'day_group']))
    options = {}
    for k,name in enumerate(names[:16]):
        adjusted, applied = edit(vector,y[b],k,iqr[k])
        after = classify(head,adjusted)
        stats = scores(labels[b],pred,after,classes)
        stats['macro_f1_gain'] = stats['measured_macro_f1'] - stats['predicted_macro_f1']
        stats['count_edited'] = int(applied.sum())
        stats['positive_group_partitions'] = sum(int((after[j] == labels[b][j]).sum() > (pred[j] == labels[b][j]).sum())
                                               for _,j in group_parts)
        options[name] = stats
    eligible = [k for k,v in options.items() if v['macro_f1_gain'] >= .003 and v['replacement_net'] >= 15
                and v['positive_group_partitions'] >= 2]
    winner = max(eligible,key=lambda k:options[k]['macro_f1_gain']) if eligible else None
    write_json(OUT / 'frozen_selection.json', {'winner':winner,'options':options,'threshold':'0.5 inner training IQR',
               'qualification':'source gain >=0.003 F1, net >=15, positive in 2 of 3 station-day partitions'})
    print('source-selected edit',winner,options.get(winner),flush=True)
    if winner is None:
        return
    with np.load(RUNS / '029_concept_ensemble/development_concepts.npz',allow_pickle=False) as saved:
        if saved['ROI'].tolist() != idx.loc[dev,'ROI'].tolist():
            raise ValueError('Development concept order changed')
        vector = saved['predicted']
    k = names.index(winner)
    adjusted, applied = edit(vector,y[dev],k,iqr[k])
    before, after = classify(reference,vector), classify(reference,adjusted)
    result = scores(labels[dev],before,after,classes)
    result.update(concept=winner,count_edited=int(applied.sum()),reserved_test_evaluated=False,da_flowcam_evaluated=False)
    idx.loc[dev,['ROI','day_group','class']].assign(before=before,after=after,edit_applied=applied).to_csv(
        OUT / 'development_predictions.csv',index=False)
    write_json(OUT / 'development_metrics.json',result)
    print('development',result,flush=True)


if __name__ == '__main__':
    main()
