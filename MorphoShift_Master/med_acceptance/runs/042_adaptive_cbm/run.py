"""Compare concept-only adaptive mechanisms on source days before one development check."""

import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import torch

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
sys.path.insert(0, str(RUNS / '030_head_tradeoff'))
from compare import load_inputs, oof_concepts, fit, metrics, write_json, digest

ORDER = ('static','add23','gate','cascade','interaction23')
EXTENDED = ('contrast_vertical_reflection_difference','contrast_horizontal_reflection_difference',
            'contrast_half_turn_difference','contrast_quarter_turn_difference')


def learner(x,y,iterations=55,leaves=7):
    return HistGradientBoostingRegressor(loss='absolute_error', max_iter=iterations,max_leaf_nodes=leaves,
        min_samples_leaf=64,l2_regularization=1.,learning_rate=.08,early_stopping=False,random_state=42).fit(x,y)


def geometry(features, target, train, eval_):
    models = [learner(features[train],target[train,k],iterations=100,leaves=15) for k in range(16)]
    return np.column_stack([m.predict(features[eval_]) for m in models]),models


def gate_features(base,other,cues,k):
    return np.column_stack((base[:,k],other[:,k],np.abs(base[:,k]-other[:,k]),base[:,16:],cues))


def fit_layers(base,other,cues,target,iqr):
    mix = np.array([0.,.25,.5,.75,1.])
    b,g = base[:,:16],other
    options = b[...,None]+(g-b)[...,None]*mix
    static = mix[np.abs(options-target[:,:16,None]).mean(axis=0).argmin(axis=1)]
    residual = (target[:,:16]-b)/iqr
    gain = (np.abs(b-target[:,:16])-np.abs(g-target[:,:16]))/iqr
    combined = np.column_stack((base,cues))
    gate = [learner(gate_features(base,other,cues,k),gain[:,k]) for k in range(16)]
    cascade = [learner(combined,residual[:,k]) for k in range(16)]
    return static,gate,cascade


def transform(base,other,cues,layers,iqr,limits):
    fixed,gate,cascade = layers
    b = base[:,:16]
    expected = np.column_stack([m.predict(gate_features(base,other,cues,k)) for k,m in enumerate(gate)])
    # The static mixture is the starting point. Only a predicted error advantage moves it.
    weights = np.clip(fixed + np.clip(expected,-.2,.2)/.4,0.,1.)
    adjustment = np.clip(np.column_stack([m.predict(np.column_stack((base,cues))) for m in cascade]),-.5,.5)*iqr
    def with_direct(v):
        return np.column_stack((np.clip(v,*limits),base[:,16:]))
    return {'static':with_direct(b+(other-b)*fixed),'gate':with_direct(b+(other-b)*weights),
            'cascade':with_direct(b+adjustment)},weights


def fit_extended(reference, measured, labels, names, interactions):
    weights = pd.Series(labels)
    weights = weights.map(weights.value_counts()).to_numpy(dtype=float)**-1
    model = clone(reference).set_params(feature_names=names, interactions=interactions)
    model.fit(measured,labels,sample_weight=weights/weights.mean())
    if len(model.term_features_) != len(names)+interactions:
        raise ValueError('Unexpected number of interaction terms')
    return model


def predict(model, values, names):
    if values.ndim!=2 or values.shape[1]!=len(names) or list(model.feature_names_in_)!=list(names) or not np.isfinite(values).all():
        raise ValueError('Invalid named-concept interface')
    return model.predict(values)


def evaluated(model, v, gold, truth, classes, names, iqr):
    pred = predict(model,v,names)
    replacement = v.copy()
    replacement[:,:16]=gold[:,:16]
    measured = predict(model,replacement,names)
    ok, after = pred==truth, measured==truth
    repaired,broken = int((~ok & after).sum()),int((ok & ~after).sum())
    return {**metrics(truth,pred,classes), 'measured_macro_f1':metrics(truth,measured,classes)['macro_f1'],
            'corrected':repaired,'broken':broken,'replacement_net':repaired-broken,'break_rate':broken/max(1,ok.sum()),
            'global_nmae':float((np.abs(v[:,:16]-gold[:,:16])/iqr).mean())},pred,measured


def guard(result, baseline):
    return (result['measured_macro_f1']>=baseline['measured_macro_f1']-.003 and
            result['break_rate']<=baseline['break_rate']+.005)


def interval(y,before,after,groups,classes):
    masks = [groups==g for g in sorted(set(groups))]
    n,k=len(masks),len(classes)
    weights=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=2000)
    def draws(pred):
        blocks=np.stack([confusion_matrix(y[m],pred[m],labels=classes).ravel() for m in masks])
        cm=(weights@blocks).reshape(-1,k,k)
        den=cm.sum(axis=1)+cm.sum(axis=2)
        return np.divide(2*np.diagonal(cm,axis1=1,axis2=2),den,out=np.zeros_like(den,dtype=float),where=den>0).mean(axis=1)
    return np.quantile(draws(after)-draws(before),[.025,.975]).tolist()


def main():
    if shutil.disk_usage(OUT).free<10*2**30:
        raise RuntimeError('Below 10 GiB free')
    idx,x,y,train,dev,val,inner,_,head,names,classes=load_inputs()
    source=RUNS/'029_concept_ensemble'
    baseline_config=json.loads((source/'frozen_selection.json').read_text())
    focus=[names.index(k) for k in baseline_config['enabled_specialists']]
    with np.load(RUNS/'026_concept_capacity/symmetry_cues.npz',allow_pickle=False) as saved:
        if saved['ROI'].tolist()!=idx.ROI.tolist():
            raise ValueError('Contrast cue order changed')
        cues=saved['cues']
    a,b=np.flatnonzero(inner),np.flatnonzero(val)
    labels=idx['class'].to_numpy()
    groups=idx.day_group.to_numpy()
    if set(groups[a]) & set(groups[b]) or (len(a),len(b))!=(19595,7790):
        raise ValueError('Unexpected source groups')
    iqr=np.quantile(y[a,:16],.75,axis=0)-np.quantile(y[a,:16],.25,axis=0)
    if np.any(iqr<=0):
        raise ValueError('Zero source IQR')
    limits=(y[a,:16].min(axis=0),y[a,:16].max(axis=0))
    names23=list(names)+list(EXTENDED)
    measured23=np.column_stack((y,cues))
    gfeat=np.column_stack((x[:,-2:],y[:,16:],cues))
    write_json(OUT/'config.json',{'baseline_vector_sha256':digest(source/'development_concepts.npz'),
               'baseline_manifest_sha256':digest(RUNS/'034_inference/model_manifest.json'),
               'code_sha256':digest(Path(__file__)),'plan_sha256':digest(OUT/'DESIGN.md'),
               'inner_rows':len(a),'source_screen_rows':len(b),'screen_groups':sorted(set(groups[b])),
               'schema':names23,'sealed_test_scored':False})
    device='cuda' if torch.cuda.is_available() else 'cpu'
    base=oof_concepts(a,b,x,y,cues,focus,device)
    print('Source baseline concept forecasts ready',flush=True)
    other,_=geometry(gfeat,y,a,b)
    variants={k:np.empty_like(base) for k in ('static','gate','cascade')}
    covered=np.zeros(len(b),dtype=int)
    dynamic_weights=np.empty_like(other)
    for tr,va in GroupKFold(n_splits=3).split(base,groups=groups[b]):
        if set(groups[b][tr]) & set(groups[b][va]):
            raise ValueError('Gate fit/scoring groups overlap')
        layers=fit_layers(base[tr],other[tr],cues[b][tr],y[b][tr],iqr)
        out,weights=transform(base[va],other[va],cues[b][va],layers,iqr,limits)
        for k,v in out.items():
            variants[k][va]=v
        dynamic_weights[va]=weights
        covered[va]+=1
    if not np.all(covered==1) or np.any((dynamic_weights<0)|(dynamic_weights>1)):
        raise ValueError('Invalid cross-fitting coverage or gate weights')
    if any(not np.array_equal(v[:,16:],base[:,16:]) for v in variants.values()):
        raise ValueError('A layer changed directly calculated concepts')
    base_head=fit(head,y[a],labels[a],'base')
    controls={'baseline':(base_head,base,names,y[b])}
    controls.update({k:(base_head,v,names,y[b]) for k,v in variants.items()})
    for name,count in (('add23',0),('interaction23',3)):
        h=fit_extended(head,measured23[a],labels[a],names23,count)
        controls[name]=(h,np.column_stack((base,cues[b])),names23,measured23[b])
        print('Fitted source',name,flush=True)
    results={}
    table=idx.loc[b,['ROI','class','day_group']].copy()
    for k,(model,v,schema,gold) in controls.items():
        results[k],table[k],table[f'{k}_measured']=evaluated(model,v,gold,labels[b],classes,schema,iqr)
        print('source',k,results[k]['macro_f1'],results[k]['accuracy'],results[k]['break_rate'],flush=True)
    table.to_csv(OUT/'source_predictions.csv',index=False)
    ref=results['baseline']
    eligible=[]
    for k in ORDER:
        v=results[k]
        control={'gate':'static','interaction23':'add23'}.get(k)
        if (v['macro_f1']>=ref['macro_f1']+.003 and v['accuracy']>=ref['accuracy']-.002 and guard(v,ref) and
                (control is None or v['macro_f1']>=results[control]['macro_f1']+.001)):
            eligible.append(k)
    winner=max(eligible,key=lambda k:results[k]['macro_f1']) if eligible else None
    write_json(OUT/'frozen_selection.json',{'winner':winner,'eligible':eligible,'source_results':results,
               'gate_mean_weight':dict(zip(names[:16],dynamic_weights.mean(axis=0).tolist())),
               'gate_share_weight_above_half':float((dynamic_weights>.5).mean())})
    print('Source selection',winner,flush=True)
    if winner is None:
        return
    with np.load(source/'development_concepts.npz',allow_pickle=False) as saved:
        if saved['ROI'].tolist()!=idx.loc[dev,'ROI'].tolist():
            raise ValueError('Development baseline ROI order changed')
        baseline=saved['predicted']
    ref,p0,r0=evaluated(head,baseline,y[dev],labels[dev],classes,names,iqr)
    stored=json.loads((source/'development_metrics.json').read_text())
    replay=pd.read_csv(source/'development_predictions.csv',usecols=['ROI','class','day_group','prediction'])
    paired=idx.loc[dev,['ROI','class','day_group']].merge(replay,on=['ROI','class','day_group'],how='left',validate='one_to_one')
    if len(replay)!=len(paired) or not np.array_equal(paired.prediction.to_numpy(),p0):
        raise ValueError('Frozen development baseline predictions did not reproduce')
    if any(abs(ref[k]-stored[k])>1e-12 for k in ('macro_f1','accuracy')):
        raise ValueError('Frozen development baseline did not reproduce')
    d=np.flatnonzero(dev)
    if winner in ('add23','interaction23'):
        model=fit_extended(head,measured23[train],labels[train],names23,3 if winner=='interaction23' else 0)
        v=np.column_stack((baseline,cues[dev]))
        check=model.eval_terms(v[:8]).sum(axis=1)+np.asarray(model.intercept_)
        np.testing.assert_allclose(check,model.decision_function(v[:8]),atol=1e-8)
        schema,gold=names23,measured23[dev]
        joblib.dump(model,OUT/'selected_ebm.joblib')
    else:
        other_dev,experts=geometry(gfeat,y,np.flatnonzero(train),d)
        layers=fit_layers(base,other,cues[b],y[b],iqr)
        full_limits=(y[train,:16].min(axis=0),y[train,:16].max(axis=0))
        out,weights=transform(baseline,other_dev,cues[dev],layers,iqr,full_limits)
        model,v,schema,gold=head,out[winner],names,y[dev]
        joblib.dump({'experts':experts,'layers':layers,'iqr':iqr,'limits':full_limits},OUT/'selected_concept_layers.joblib')
        if winner=='gate':
            np.savez(OUT/'gate_trace.npz',ROI=idx.loc[dev,'ROI'].to_numpy(dtype='U'),weights=weights)
    result,p1,r1=evaluated(model,v,gold,labels[dev],classes,schema,iqr)
    promoted=bool(result['macro_f1']>ref['macro_f1'] and result['accuracy']>ref['accuracy'] and guard(result,ref))
    idx.loc[dev,['ROI','class','day_group']].assign(baseline=p0,selected=p1,baseline_measured=r0,selected_measured=r1).to_csv(
        OUT/'development_predictions.csv',index=False)
    np.savez(OUT/'selected_concepts.npz',ROI=idx.loc[dev,'ROI'].to_numpy(dtype='U'),predicted=v,concept_names=schema)
    write_json(OUT/'development_metrics.json',{'winner':winner,'baseline':ref,'selected':result,'promoted':promoted,
               'paired_f1_gain_interval_95':interval(labels[dev],p0,p1,groups[dev],classes),
               'reserved_test_evaluated':False,'da_flowcam_evaluated':False})
    print('Development',winner,result['macro_f1'],result['accuracy'],'promoted',promoted,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):
        main()
