"""Frozen concept calibration on earlier unlabeled station-days, then later scoring."""

import hashlib
import importlib.util
import json
import shutil
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageFilter
import torch

OUT=Path(__file__).resolve().parent
RUNS=OUT.parent
sys.path.insert(0,str(RUNS/'042_adaptive_cbm'))
from run import interval
from compare import load_inputs,oof_concepts,metrics,write_json
from extract import SOURCE,digest

sys.path.insert(0,str(RUNS/'034_inference'))
spec=importlib.util.spec_from_file_location('lead_inference',RUNS/'034_inference/predict.py')
lead=importlib.util.module_from_spec(spec)
spec.loader.exec_module(lead)
from stress import symmetry
from filter import FILTERS,noise_estimate

MODES=('clean','noise03','contrast_blur')
ADAPT=('marginal','conditional','paired_anchor')


def perturb(image,roi,mode):
    if mode=='clean':
        return image
    pixels=np.asarray(image,dtype=np.float32)/255
    if mode=='noise03':
        seed=int.from_bytes(hashlib.sha256(f'{roi}:shift043'.encode()).digest()[:8],'little')
        pixels+=np.random.default_rng(seed).normal(0,.03,pixels.shape)
    else:
        edge=np.concatenate((pixels[0],pixels[-1],pixels[:,0],pixels[:,-1]))
        center=np.median(edge)
        pixels=center+.75*(pixels-center)
    transformed=Image.fromarray(np.rint(np.clip(pixels,0,1)*255).astype(np.uint8))
    return transformed.filter(ImageFilter.GaussianBlur(.7)) if mode=='contrast_blur' else transformed


def freeze_offsets(source,cal,clean,head,iqr):
    """The only target inputs are the calibration concepts and optional clean anchors."""
    marginal=np.asarray(source['median'])-np.median(cal[:,:16],axis=0)
    prob=head.predict_proba(cal)
    hard=prob.argmax(axis=1)
    confident=prob.max(axis=1)>=.70
    residuals,counts=[],{}
    for k,info in source['conditional'].items():
        selected=confident & (hard==int(k))
        count=int(selected.sum())
        counts[k]=count
        if count>=20:
            residuals.append(np.asarray(info['median'])-np.median(cal[selected,:16],axis=0))
    conditional=np.median(residuals,axis=0) if len(residuals)>=3 else np.zeros(16)
    paired=np.median(clean[:,:16]-cal[:,:16],axis=0)
    raw=dict(zip(ADAPT,(marginal,conditional,paired)))
    return {k:np.clip(.5*v,-.5*iqr,.5*iqr).tolist() for k,v in raw.items()},counts,len(residuals)


def apply(vector,offset,lower,upper):
    adjusted=vector.copy()
    offset=np.asarray(offset)
    active=np.flatnonzero(offset)
    adjusted[:,active]=np.clip(vector[:,active]+offset[active],lower[active],upper[active])
    if not np.array_equal(adjusted[:,16:],vector[:,16:]):
        raise ValueError('Adapter touched directly calculated values')
    return adjusted


def reference_stats(head,idx,x,y,cues,inner,val,names):
    a,b=np.flatnonzero(inner),np.flatnonzero(val)
    focus=[names.index(k) for k in json.loads((RUNS/'029_concept_ensemble/frozen_selection.json').read_text())['enabled_specialists']]
    vector=np.column_stack((oof_concepts(a,b,x,y,cues,focus,'cuda' if torch.cuda.is_available() else 'cpu'),cues[b]))
    p=head.predict_proba(vector)
    hard=p.argmax(axis=1)
    selected=p.max(axis=1)>=.70
    conditional={}
    for k in range(p.shape[1]):
        rows=selected & (hard==k)
        if rows.sum()>=20:
            conditional[k]={'n':int(rows.sum()),'median':np.median(vector[rows,:16],axis=0).tolist(),
                            'label':str(head.classes_[k])}
    return {'median':np.median(vector[:,:16],axis=0).tolist(),'conditional':conditional,'rows':len(b),
            'held_out_source_days':sorted(idx.loc[b,'day_group'].unique())}


def encode(rows,mode,pipeline,clean,threshold,filter_kind,stage):
    cache=OUT/f'{mode}_{stage}_unlabeled.npz'
    if cache.exists():
        with np.load(cache,allow_pickle=False) as data:
            if data['ROI'].tolist()!=rows.ROI.tolist():
                raise ValueError('Cached ROI order changed')
            return data['raw'],data['filtered'],data['flagged']
    raw,filtered,flags=[],[],[]
    with zipfile.ZipFile(SOURCE) as archive:
        for start in range(0,len(rows),8):
            images=[]
            for row in rows.iloc[start:start+8].itertuples(index=False):
                with archive.open(row.archive_path) as handle, Image.open(handle) as image:
                    images.append(perturb(image.convert('L'),row.ROI,mode))
            vector=clean[start:start+len(images)].copy() if mode=='clean' else np.column_stack((
                lead.live(images,*pipeline),np.stack([symmetry(im) for im in images])))
            using=vector.copy()
            for k,im in enumerate(images):
                flag=noise_estimate(im)>threshold
                flags.append(flag)
                if flag:
                    using[k,16:19]=lead.measure(im.filter(FILTERS[filter_kind])).image_values
            raw.append(vector)
            filtered.append(using)
            if (start+8)%1024==0:
                print(mode,stage,start+8,'/',len(rows),flush=True)
    raw,filtered,flags=np.concatenate(raw),np.concatenate(filtered),np.asarray(flags)
    if raw.shape!=(len(rows),23) or not (np.isfinite(raw).all() and np.isfinite(filtered).all()):
        raise ValueError('Nonfinite or missing capture concepts')
    np.savez(cache,ROI=rows.ROI.to_numpy(dtype='U'),raw=raw,filtered=filtered,flagged=flags)
    return raw,filtered,flags


def main():
    if shutil.disk_usage(OUT).free<10*2**30:
        raise RuntimeError('Below 10 GiB free')
    idx,x,y,train,dev,val,inner,_,_,names,classes=load_inputs()
    candidate=RUNS/'042_adaptive_cbm'
    head_path=candidate/'selected_ebm.joblib'
    head=joblib.load(head_path)
    old_head,old_names,*pipeline=lead.load_model()
    with np.load(candidate/'selected_concepts.npz',allow_pickle=False) as saved:
        if saved['ROI'].tolist()!=idx.loc[dev,'ROI'].tolist() or list(head.feature_names_in_)!=saved['concept_names'].tolist() or old_names!=names:
            raise ValueError('Frozen concepts or order changed')
        clean=saved['predicted']
    with np.load(RUNS/'026_concept_capacity/symmetry_cues.npz',allow_pickle=False) as saved:
        if saved['ROI'].tolist()!=idx.ROI.tolist():
            raise ValueError('Source cue order changed')
        cues=saved['cues']
    rows=idx.loc[dev].reset_index().rename(columns={'index':'original_index'})
    days=sorted(rows.day_group.unique(),key=lambda g:(g.rsplit('|',1)[1],g))
    cal=rows.day_group.isin(days[:4]).to_numpy()
    score=~cal
    if (int(cal.sum()),int(score.sum()))!=(3188,6410) or set(rows.loc[score,'class'])!=set(classes) or rows.ROI.duplicated().any():
        raise ValueError('Unexpected calibration or scoring coverage')
    rows[['ROI','day_group']].assign(role=np.where(cal,'calibration','scoring')).to_csv(OUT/'manifest.csv',index=False)
    spec=json.loads((RUNS/'033_noise_filter/frozen_selection.json').read_text())
    iqr=np.quantile(y[train,:16],.75,axis=0)-np.quantile(y[train,:16],.25,axis=0)
    if np.any(iqr<=0):
        raise ValueError('Invalid source training scale')
    lo,hi=y[train,:16].min(axis=0),y[train,:16].max(axis=0)
    config={'candidate_sha256':digest(head_path),'clean_cache_sha256':digest(candidate/'selected_concepts.npz'),
            'manifest_sha256':digest(OUT/'manifest.csv'),'code_sha256':digest(Path(__file__)),
            'source_split_sha256':digest(RUNS/'007_day_group_baseline/split_manifest.csv'),
            'image_archive_md5':digest(SOURCE,'md5'),'calibration_days':days[:4],'scoring_days':days[4:],
            'modes':MODES,'filter':spec['winner'],'filter_threshold':spec['threshold'],'reserved_test_evaluated':False,
            'da_flowcam_evaluated':False}
    if config['image_archive_md5']!='545596d0ec137e70b44cdddf5d28bec5':
        raise ValueError('Image archive hash changed')
    path=OUT/'config.json'
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(config)):
        raise ValueError('Resumed experiment inputs changed')
    write_json(path,config)
    path=OUT/'source_stats.json'
    if path.exists():
        source=json.loads(path.read_text())
    else:
        source=reference_stats(head,idx,x,y,cues,inner,val,names)
        write_json(path,source)
    capture=rows[['ROI','archive_path']]
    target_rows=rows.loc[score,'original_index'].to_numpy()
    gold=y[target_rows,:16]
    truth=rows.loc[score,'class'].to_numpy()
    groups=rows.loc[score,'day_group'].to_numpy()
    result={}
    for mode in MODES:
        _,c,cal_flags=encode(capture.loc[cal],mode,pipeline,clean[cal],spec['threshold'],spec['winner'],'calibration')
        offsets,counts,usable=freeze_offsets(source,c,clean[cal],head,iqr)
        write_json(OUT/f'{mode}_frozen_offsets.json',{'offsets':offsets,'confident_target_counts':counts,
                   'eligible_pseudo_classes':usable,'calibration_filter_rate':float(cal_flags.mean()),
                   'calibration_rows':len(c),'scoring_rows_used_for_adaptation':0})
        raw,filt,flags=encode(capture.loc[score],mode,pipeline,clean[score],spec['threshold'],spec['winner'],'scoring')
        variants={'frozen19':raw,'frozen23':raw,'filter23':filt}
        variants.update({name:apply(filt,delta,lo,hi) for name,delta in offsets.items()})
        predictions=rows.loc[score,['ROI','day_group','class']].copy()
        scores={}
        filter_pred=head.predict(filt)
        for name,vector in variants.items():
            pred=old_head.predict(vector[:,:19]) if name=='frozen19' else head.predict(vector)
            predictions[name]=pred
            scores[name]={**metrics(truth,pred,classes),
                          'global_nmae':float((np.abs(vector[:,:16]-gold)/iqr).mean()),
                          'paired_f1_delta_vs_filter95':interval(truth,filter_pred,pred,groups,classes)}
        result[mode]={'scores':scores,'eligible_pseudo_classes':usable,'filter_rate':float(flags.mean()),
                      'offset_mean_abs_iqr':{name:float(np.mean(np.abs(v)/iqr)) for name,v in offsets.items()}}
        predictions.to_csv(OUT/f'{mode}_scoring_predictions.csv',index=False)
        write_json(OUT/'metrics_partial.json',result)
        print('scored',mode,{k:round(v['macro_f1'],4) for k,v in scores.items()},flush=True)
    def improves(name):
        for mode in MODES[1:]:
            m=result[mode]['scores']
            if m[name]['macro_f1']<m['filter23']['macro_f1']+.005 or m[name]['global_nmae']>=m['filter23']['global_nmae']:
                return False
        m=result['clean']['scores']
        return bool(m[name]['macro_f1']>=m['filter23']['macro_f1']-.005)
    write_json(OUT/'metrics.json',{'modes':result,'general_adaptation_pass':{name:improves(name) for name in ADAPT[:2]},
               'calibration_rows':int(cal.sum()),'scoring_rows':int(score.sum()),
               'reserved_test_evaluated':False,'da_flowcam_evaluated':False})


if __name__=='__main__':
    main()
