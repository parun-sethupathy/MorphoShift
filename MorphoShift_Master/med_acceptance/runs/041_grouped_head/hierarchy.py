"""Test a measured-only concept head for the two Chaetoceros labels."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

OUT=Path(__file__).resolve().parent
RUNS=OUT.parent
sys.path.insert(0,str(RUNS/'030_head_tradeoff'))
from compare import load_inputs, oof_concepts, fit, scores, classify, write_json

PAIR=('Chaetoceros_spp','Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus')
GROUP='Chaetoceros_combined_for_head'


def fit_hierarchy(reference, measured, labels):
    pair = np.isin(labels,PAIR)
    if set(labels[pair]) != set(PAIR):
        raise ValueError('Missing a Chaetoceros category')
    coarse = np.where(pair,GROUP,labels)
    return (fit(reference,measured,coarse,'base'),fit(reference,measured[pair],labels[pair],'base'))


def predict(models, vector, classes):
    outer, inner = models
    p, sub = outer.predict_proba(vector),inner.predict_proba(vector)
    root = {name:i for i,name in enumerate(outer.classes_)}
    leaves = {name:i for i,name in enumerate(inner.classes_)}
    result = np.stack([p[:,root[GROUP]] * sub[:,leaves[k]] if k in PAIR else p[:,root[k]] for k in classes],axis=1)
    np.testing.assert_allclose(result.sum(axis=1),1.,atol=1e-8)
    return np.asarray(classes)[result.argmax(axis=1)]


def main():
    idx,x,y,train,dev,val,inner,_,reference,names,classes = load_inputs()
    label = idx['class'].to_numpy()
    cfg = json.loads((RUNS/'029_concept_ensemble/frozen_selection.json').read_text())
    focus = [names.index(k) for k in cfg['enabled_specialists']]
    with np.load(RUNS/'026_concept_capacity/symmetry_cues.npz',allow_pickle=False) as stored:
        if stored['ROI'].tolist() != idx.ROI.tolist():
            raise ValueError('Cue ROI order differs')
        cues = stored['cues']
    a,b = np.flatnonzero(inner),np.flatnonzero(val)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    forecast = oof_concepts(a,b,x,y,cues,focus,device)
    flat = fit(reference,y[a],label[a],'base')
    tree = fit_hierarchy(reference,y[a],label[a])

    def evaluate(ordinary, hierarchical, vector, measured, truth):
        p1,p2 = classify(ordinary,vector),predict(hierarchical,vector,classes)
        c1,c2 = classify(ordinary,measured),predict(hierarchical,measured,classes)
        summary = {}
        for key,p,c in (('flat',p1,c1),('grouped',p2,c2)):
            entry = scores(truth,p,c,classes)
            entry['specific_chaetoceros_recall'] = float((p[truth==PAIR[1]]==PAIR[1]).mean())
            summary[key] = entry
        return summary,p1,p2

    result,_,_ = evaluate(flat,tree,forecast,y[b],label[b])
    old,new = result['flat'],result['grouped']
    passed = (new['predicted_macro_f1']>=old['predicted_macro_f1']+.005 and
              new['specific_chaetoceros_recall']>=old['specific_chaetoceros_recall']+.03 and
              new['replacement_net']>=old['replacement_net'])
    write_json(OUT/'frozen_selection.json',{'source_validation':result,'qualified':bool(passed),'labels':PAIR,
               'criteria':'macro-F1 gain >=.005, subgroup recall gain >=.03, replacement net no worse',
               'rationale':'specific subgroup was weakest in exploratory development; selection uses held-out source days'})
    print('source',result,'qualified',passed,flush=True)
    if not passed:
        return
    tree = fit_hierarchy(reference,y[train],label[train])
    with np.load(RUNS/'029_concept_ensemble/development_concepts.npz',allow_pickle=False) as saved:
        if saved['ROI'].tolist() != idx.loc[dev,'ROI'].tolist():
            raise ValueError('Development ROI order differs')
        forecast = saved['predicted']
    result,p1,p2 = evaluate(reference,tree,forecast,y[dev],label[dev])
    idx.loc[dev,['ROI','class','day_group']].assign(flat=p1,grouped=p2).to_csv(OUT/'development_predictions.csv',index=False)
    write_json(OUT/'development_metrics.json',{'results':result,'reserved_test_evaluated':False,'da_flowcam_evaluated':False})
    joblib.dump(tree,OUT/'grouped_ebm.joblib')
    print('development',result,flush=True)


if __name__=='__main__':
    main()
