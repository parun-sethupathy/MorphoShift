"""Use concept disagreement to decide when to request one measured correction."""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
sys.path.insert(0,str(RUNS/'031_capture_stress'))
from stress import SEEDS, load_inputs, project, restore, classify, write_json
sys.path.insert(0,str(RUNS/'030_head_tradeoff'))
from compare import fit, scores
from grid_models import fit_projection


def policy(head, vector, measured, uncertainty, labels, coverage):
    pred = classify(head,vector)
    correct = pred == labels
    useful = []
    for k in range(16):
        proposal = vector.copy()
        proposal[:,k] = measured[:,k]
        new = classify(head,proposal) == labels
        if int(new.sum()) - int(correct.sum()) >= 8 and np.sum(new != correct)>=15:
            useful.append(k)
    threshold = float(np.quantile(uncertainty[:,useful].max(axis=1),1-coverage)) if useful else None
    return useful,threshold


def apply(vector, measured, uncertainty, rule):
    indices, threshold = rule
    result = vector.copy()
    if not indices:
        return result,0
    columns = np.asarray(indices)[uncertainty[:,indices].argmax(axis=1)]
    selected = np.flatnonzero(uncertainty[np.arange(len(vector)),columns]>=threshold)
    result[selected,columns[selected]] = measured[selected,columns[selected]]
    return result,len(selected)


def main():
    idx,x,y,train,dev,val,inner,_,reference,names,classes = load_inputs()
    labels = idx['class'].to_numpy()
    cfg = json.loads((RUNS/'029_concept_ensemble/frozen_selection.json').read_text())
    focus = [names.index(k) for k in cfg['enabled_specialists']]
    with np.load(RUNS/'026_concept_capacity/symmetry_cues.npz',allow_pickle=False) as cache:
        if cache['ROI'].tolist() != idx.ROI.tolist():
            raise ValueError('Cue ROI order differs')
        cues = cache['cues']
    iqr = np.quantile(y[inner,:16],.75,axis=0)-np.quantile(y[inner,:16],.25,axis=0)
    cue_mean,cue_sd = cues[inner].mean(axis=0),cues[inner].std(axis=0)
    with_cues = np.column_stack((x,(cues-cue_mean)/cue_sd))
    projected = []
    for seed in SEEDS:
        base = fit_projection(x[inner],y[inner,:16],seed,'wide','cuda',40)
        p = project(base,x[val],'cuda')
        if focus:
            specialist = fit_projection(with_cues[inner],y[inner][:,focus],seed,'wide','cuda',40)
            p[:,focus] = project(specialist,with_cues[val],'cuda')
        projected.append(p)
    uncertainty = np.std(projected,axis=0)/iqr
    vector = np.column_stack((np.mean(projected,axis=0),y[val,16:]))
    truth = labels[val]
    measured = y[val]
    head = fit(reference,y[inner],labels[inner],'base')
    pred = classify(head,vector)
    splits = list(GroupKFold(n_splits=3).split(vector,groups=idx.loc[val,'day_group']))
    results = {}
    for coverage in (.10,.25):
        edited = np.empty_like(pred)
        n = positive = 0
        for a,b in splits:
            rule = policy(head,vector[a],measured[a],uncertainty[a],truth[a],coverage)
            revised,count = apply(vector[b],measured[b],uncertainty[b],rule)
            edited[b] = classify(head,revised)
            positive += int(np.sum(edited[b]==truth[b]) > np.sum(pred[b]==truth[b]))
            n += count
        result = scores(truth,pred,edited,classes)
        result.update(edit_requests=n,positive_folds=positive,
                      f1_gain=result['measured_macro_f1']-result['predicted_macro_f1'])
        results[coverage] = result
        print('coverage',coverage,result,flush=True)
    eligible = [k for k,r in results.items() if r['replacement_net']>=15 and r['f1_gain']>=.002 and r['positive_folds']>=2]
    winner = max(eligible,key=lambda k:results[k]['f1_gain']) if eligible else None
    rule = policy(head,vector,measured,uncertainty,truth,winner) if winner else ([],None)
    write_json(OUT/'frozen_selection.json',{'coverage':winner,'source_oof':results,'allowed_concepts':[names[k] for k in rule[0]],
               'disagreement_threshold':rule[1], 'criteria':'net at least 15, F1 gain at least .002, 2 positive folds'})
    if not winner:
        return
    predictions = []
    for seed in SEEDS:
        with np.load(RUNS/f'026_concept_capacity/concepts_seed{seed}.npz',allow_pickle=False) as saved:
            if saved['ROI'].tolist() != idx.loc[dev,'ROI'].tolist():
                raise ValueError('Development ROI order differs')
            p = saved['predicted'][:,:16]
        if focus:
            expert = restore(RUNS/f'029_concept_ensemble/specialist_seed{seed}.pt',390,len(focus))
            s = np.column_stack((x[dev],(cues[dev]-expert['cue_mean'])/expert['cue_std']))
            p[:,focus] = project(expert,s,'cuda')
        predictions.append(p)
    with np.load(RUNS/'029_concept_ensemble/development_concepts.npz',allow_pickle=False) as saved:
        if saved['ROI'].tolist() != idx.loc[dev,'ROI'].tolist():
            raise ValueError('Ensemble order differs')
        vector = saved['predicted']
    np.testing.assert_allclose(np.mean(predictions,axis=0),vector[:,:16],atol=1e-5,rtol=1e-5)
    revised,n = apply(vector,y[dev],np.std(predictions,axis=0)/iqr,rule)
    before,after = classify(reference,vector),classify(reference,revised)
    result = scores(labels[dev],before,after,classes)
    write_json(OUT/'development_metrics.json',{**result,'edit_requests':n,'reserved_test_evaluated':False,
               'da_flowcam_evaluated':False,'evaluation':'simulated measured corrections'})
    print('development',result,'requests',n,flush=True)


if __name__ == '__main__':
    main()
