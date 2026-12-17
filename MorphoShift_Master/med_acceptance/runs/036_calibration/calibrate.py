"""Fit a scalar confidence calibration on held-out source station-days."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.model_selection import GroupKFold
import torch

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
sys.path.insert(0,str(RUNS / '030_head_tradeoff'))
from compare import load_inputs, oof_concepts, fit, write_json


def diagnostics(logits, labels, temperature):
    scaled = logits / temperature
    nll = float(np.mean(logsumexp(scaled,axis=1)-scaled[np.arange(len(labels)),labels]))
    prob = softmax(scaled,axis=1)
    conf = prob.max(axis=1)
    correct = prob.argmax(axis=1) == labels
    bins = np.minimum((conf*15).astype(int),14)
    ece = sum(float(np.mean(bins==k))*abs(float(conf[bins==k].mean())-float(correct[bins==k].mean()))
              for k in np.unique(bins))
    truth = np.eye(prob.shape[1])[labels]
    return {'nll':nll,'ece_15_equal_width':ece,'multiclass_brier':float(np.mean(np.sum((prob-truth)**2,axis=1)))}


def fit_temperature(logits,labels):
    def loss(t):
        z = logits/t
        return float(np.mean(logsumexp(z,axis=1)-z[np.arange(len(labels)),labels]))
    result = minimize_scalar(loss,bounds=(.25,4.),method='bounded')
    if not result.success:
        raise RuntimeError('Temperature optimization did not converge')
    return float(result.x)


def main():
    idx,x,y,train,dev,val,inner,_,reference,names,classes = load_inputs()
    labels = idx['class'].to_numpy()
    cfg = json.loads((RUNS/'029_concept_ensemble/frozen_selection.json').read_text())
    focus = [names.index(k) for k in cfg['enabled_specialists']]
    with np.load(RUNS/'026_concept_capacity/symmetry_cues.npz',allow_pickle=False) as saved:
        if saved['ROI'].tolist() != idx.ROI.tolist():
            raise ValueError('Cues out of order')
        cues = saved['cues']
    a,b = np.flatnonzero(inner),np.flatnonzero(val)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    vector = oof_concepts(a,b,x,y,cues,focus,device)
    head = fit(reference,y[a],labels[a],'base')
    logits = head.decision_function(vector)
    id_for = {label:k for k,label in enumerate(head.classes_)}
    yy = np.array([id_for[label] for label in labels[b]])
    cross = np.empty_like(logits)
    temperatures = []
    for cal,eval_ in GroupKFold(n_splits=3).split(vector,groups=idx.loc[val,'day_group']):
        t = fit_temperature(logits[cal],yy[cal])
        cross[eval_] = logits[eval_] / t
        temperatures.append(t)
    baseline = diagnostics(logits,yy,1.)
    calibrated = diagnostics(cross,yy,1.)
    qualifies = calibrated['nll'] <= baseline['nll']-.01 and calibrated['ece_15_equal_width'] <= baseline['ece_15_equal_width']
    temperature = fit_temperature(logits,yy) if qualifies else None
    write_json(OUT/'frozen_selection.json',{'temperature':temperature,'source_raw':baseline,'source_calibrated':calibrated,
               'fold_temperatures':temperatures,'source_folds':3,'calibration_rule':'NLL improves >=.01 and ECE does not increase'})
    print('source',baseline,calibrated,'temperature',temperature,flush=True)
    if temperature is None:
        return
    with np.load(RUNS/'029_concept_ensemble/development_concepts.npz',allow_pickle=False) as saved:
        if saved['ROI'].tolist() != idx.loc[dev,'ROI'].tolist():
            raise ValueError('Development concepts out of order')
        inputs = saved['predicted']
    logits = reference.decision_function(inputs)
    id_for = {label:k for k,label in enumerate(reference.classes_)}
    target = np.array([id_for[label] for label in labels[dev]])
    raw, calibrated = diagnostics(logits,target,1.),diagnostics(logits,target,temperature)
    assert np.array_equal(logits.argmax(axis=1),(logits/temperature).argmax(axis=1))
    write_json(OUT/'development_metrics.json',{'temperature':temperature,'raw':raw,'calibrated':calibrated,
               'class_decisions_changed':0,'promote':calibrated['nll']<raw['nll'] and calibrated['ece_15_equal_width']<=raw['ece_15_equal_width'],
               'reserved_test_evaluated':False,'da_flowcam_evaluated':False})
    print('development',raw,calibrated,flush=True)


if __name__ == '__main__':
    main()
