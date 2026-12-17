"""Fit matching clean and noise-trained concept predictors on disjoint source days."""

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
from torchvision.models import Swin_T_Weights

OUT=Path(__file__).resolve().parent
RUNS=OUT.parent
spec=importlib.util.spec_from_file_location('prior_shift',RUNS/'043_shift_adaptation/run.py')
shift=importlib.util.module_from_spec(spec)
spec.loader.exec_module(shift)
from run import fit_extended, interval
from compare import load_inputs, fit_projection, project, metrics, write_json
from extract import encoder,SOURCE,digest
from stress import prepare,measure,symmetry
from filter import noise_estimate

MODES=('clean','noise03','contrast_blur')
SEEDS=(42,43,44)


def corrupted(image,roi,mode):
    if mode in ('clean','contrast_blur'):
        return shift.perturb(image,roi,mode)
    seed=int.from_bytes(hashlib.sha256(f'{roi}:pilot044:{mode}'.encode()).digest()[:8],'little')
    rng=np.random.default_rng(seed)
    sd=rng.uniform(.01,.05) if mode=='training_noise' else .03
    pixels=np.asarray(image,dtype=np.float32)/255+rng.normal(0,sd,(image.height,image.width))
    return Image.fromarray(np.rint(np.clip(pixels,0,1)*255).astype(np.uint8))


@torch.inference_mode()
def encode(images,net,transform):
    batch=torch.stack([prepare(image,transform) for image in images]).cuda()
    with torch.autocast('cuda',dtype=torch.float16):
        grid=net(batch)
    sw=grid.float().mean((1,2)).cpu().numpy().astype(np.float16)
    dims=np.log1p([im.size for im in images]).astype(np.float16)
    return np.column_stack((sw,dims)).astype(np.float32)


def capture(rows,x,known,net,transform,threshold,mode,stage):
    file=OUT/f'{mode}_{stage}.npz'
    if file.exists():
        with np.load(file,allow_pickle=False) as saved:
            if saved['ROI'].tolist()!=rows.ROI.tolist():
                raise ValueError('Cached ROI order changed')
            return tuple(saved[k] for k in ('features','raw','filtered','flags'))
    features,raw,filtered,flags=[],[],[],[]
    blur=ImageFilter.GaussianBlur(.6)
    with zipfile.ZipFile(SOURCE) as archive:
        for start in range(0,len(rows),8):
            sample=rows.iloc[start:start+8]
            images=[]
            for row in sample.itertuples(index=False):
                with archive.open(row.archive_path) as handle, Image.open(handle) as image:
                    images.append(corrupted(image.convert('L'),row.ROI,mode))
            features.append(x[sample.index] if mode=='clean' else encode(images,net,transform))
            if stage!='augmentation':
                direct=known[sample.index].copy() if mode=='clean' else np.stack([
                    np.r_[measure(im).image_values,symmetry(im)] for im in images])
                updated=direct.copy()
                for k,im in enumerate(images):
                    use=noise_estimate(im)>threshold
                    flags.append(use)
                    if use:
                        updated[k,:3]=measure(im.filter(blur)).image_values
                raw.append(direct)
                filtered.append(updated)
            if (start+8)%1024==0:
                print(mode,stage,start+8,'/',len(rows),flush=True)
    arrays=(np.concatenate(features),np.concatenate(raw) if raw else np.empty((0,7)),
            np.concatenate(filtered) if filtered else np.empty((0,7)),np.asarray(flags,dtype=bool))
    if not all(np.isfinite(v).all() for v in arrays):
        raise ValueError('Nonfinite capture values')
    np.savez(file,ROI=rows.ROI.to_numpy(dtype='U'),**dict(zip(('features','raw','filtered','flags'),arrays)))
    return arrays


def forecast(models,features,direct):
    return np.column_stack((np.mean([project(model,features,'cuda') for model in models],axis=0),direct))


def reference_stats(head,v):
    p=head.predict_proba(v)
    conditional={}
    for k in range(p.shape[1]):
        keep=(p.argmax(1)==k)&(p.max(1)>=.7)
        if keep.sum()>=20:
            conditional[k]={'median':np.median(v[keep,:16],axis=0).tolist(),'n':int(keep.sum())}
    return {'median':np.median(v[:,:16],axis=0).tolist(),'conditional':conditional,'rows':len(v)}


def save_projection(model,path):
    torch.save({**model,'network':{k:v.cpu() for k,v in model['network'].state_dict().items()}},path)


def main():
    if shutil.disk_usage(OUT).free<10*2**30 or not torch.cuda.is_available():
        raise RuntimeError('Requires 10 GiB free and local CUDA')
    idx,x,y,train,_,score,inner,_,reference,names,classes=load_inputs()
    days=np.array(sorted(idx.loc[inner,'day_group'].unique()))
    np.random.default_rng(44).shuffle(days)
    ref=inner & idx.day_group.isin(days[:4]).to_numpy()
    calib=inner & idx.day_group.isin(days[4:8]).to_numpy()
    fit_mask=inner & ~ref & ~calib
    roles={'fit':fit_mask,'reference':ref,'calibration':calib,'scoring':score}
    if not np.array_equal(sum(roles.values()),train.astype(int)):
        raise ValueError('Source roles overlap or are incomplete')
    labels=idx['class'].to_numpy()
    if any(set(labels[m])!=set(classes) for m in (fit_mask,score)):
        raise ValueError('Fitting or scoring class coverage is incomplete')
    idx.loc[train,['ROI','day_group']].assign(role=np.select(list(roles.values()),list(roles),default='')[train]).to_csv(
        OUT/'manifest.csv',index=False)
    capture_cols=['ROI','archive_path']
    cal=idx.loc[calib,capture_cols].sample(n=768,random_state=44).sort_index()
    aug=idx.loc[fit_mask,capture_cols].sample(n=5000,random_state=44).sort_index()
    detector=idx.loc[fit_mask,capture_cols].sample(n=512,random_state=45)
    if digest(SOURCE,'md5')!='545596d0ec137e70b44cdddf5d28bec5':
        raise ValueError('Image archive hash changed')
    with zipfile.ZipFile(SOURCE) as archive:
        levels=[]
        for path in detector.archive_path:
            with archive.open(path) as handle,Image.open(handle) as image:
                levels.append(noise_estimate(image.convert('L')))
    threshold=float(np.quantile(levels,.95))
    with np.load(RUNS/'026_concept_capacity/symmetry_cues.npz',allow_pickle=False) as saved:
        if saved['ROI'].tolist()!=idx.ROI.tolist():
            raise ValueError('Symmetry cache order changed')
        cues=saved['cues']
    known=np.column_stack((y[:,16:],cues))
    target=np.column_stack((y,cues))
    schema=json.loads((RUNS/'042_adaptive_cbm/config.json').read_text())['schema']
    config={'code_sha256':digest(Path(__file__)),'manifest_sha256':digest(OUT/'manifest.csv'),'role_counts':{k:int(v.sum()) for k,v in roles.items()},
            'augmentation_roi':aug.ROI.tolist(),'threshold_roi':detector.ROI.tolist(),'calibration_roi':cal.ROI.tolist(),
            'noise_threshold':threshold,'batch_trigger_fraction':.8,'schema':schema,'development_scored':False,
            'reserved_test_evaluated':False,'da_flowcam_evaluated':False}
    path=OUT/'config.json'
    if path.exists() and json.loads(path.read_text())!=config:
        raise ValueError('Cached experiment configuration changed')
    write_json(path,config)
    net=encoder().features[:6].eval()
    transform=Swin_T_Weights.IMAGENET1K_V1.transforms()
    noisy,*_=capture(aug,x,known,net,transform,threshold,'training_noise','augmentation')
    yy=np.concatenate((y[fit_mask,:16],y[aug.index,:16]))
    base,robust=[],[]
    for name,extra,models in (('clean',x[aug.index],base),('noise',noisy,robust)):
        features=np.concatenate((x[fit_mask],extra))
        for seed in SEEDS:
            model=fit_projection(features,yy,seed,'wide','cuda',40)
            save_projection(model,OUT/f'{name}_seed{seed}.pt')
            models.append(model)
        print('Fitted',name,'on',len(features),'examples',flush=True)
    head=fit_extended(reference,target[fit_mask],labels[fit_mask],schema,3)
    joblib.dump(head,OUT/'matched_ebm.joblib')
    source=reference_stats(head,forecast(base,x[ref],known[ref]))
    write_json(OUT/'reference_stats.json',source)
    iqr=np.quantile(y[fit_mask,:16],.75,axis=0)-np.quantile(y[fit_mask,:16],.25,axis=0)
    if np.any(iqr<=0):
        raise ValueError('Invalid fitting scales')
    lo,hi=y[fit_mask,:16].min(0),y[fit_mask,:16].max(0)
    truth=labels[score]
    days=idx.loc[score,'day_group'].to_numpy()
    all_metrics={}
    for mode in MODES:
        f,_,d,flag=capture(cal,x,known,net,transform,threshold,mode,'calibration')
        cal_concepts=forecast(base,f,d)
        delta,counts,usable=shift.freeze_offsets(source,cal_concepts,cal_concepts,head,iqr)
        triggered=bool(flag.mean()>=.8)
        active=delta['conditional'] if triggered else [0.]*16
        write_json(OUT/f'{mode}_frozen_calibration.json',{'triggered':triggered,'flag_rate':float(flag.mean()),
                   'confident_counts':counts,'eligible_pseudo_classes':usable,'active_offsets':active,'scoring_rows_seen':0})
        f,raw,d,flag=capture(idx.loc[score,capture_cols],x,known,net,transform,threshold,mode,'scoring')
        fixed=forecast(base,f,d)
        trained=forecast(robust,f,d)
        variants={'raw':np.column_stack((fixed[:,:16],raw)),'fixed_filter':fixed,
                  'gated_alignment':shift.apply(fixed,active,lo,hi),'noise_trained':trained,
                  'gated_noise_trained':trained if triggered else fixed}
        pred_fixed=head.predict(fixed)
        rows=idx.loc[score,['ROI','day_group','class']].copy()
        stats={}
        for k,v in variants.items():
            pred=head.predict(v)
            rows[k]=pred
            stats[k]={**metrics(truth,pred,classes),'global_nmae':float((np.abs(v[:,:16]-y[score,:16])/iqr).mean()),
                      'paired_f1_gain_vs_filter95':interval(truth,pred_fixed,pred,days,classes)}
        rows.to_csv(OUT/f'{mode}_predictions.csv',index=False)
        all_metrics[mode]={'triggered':triggered,'calibration_flag_rate':float(json.loads((OUT/f'{mode}_frozen_calibration.json').read_text())['flag_rate']),
                           'scoring_flag_rate':float(flag.mean()),'eligible_pseudo_classes':usable,'scores':stats}
        write_json(OUT/'metrics_partial.json',all_metrics)
        print(mode,{k:round(v['macro_f1'],4) for k,v in stats.items()},flush=True)
    def passes(k):
        noise=all_metrics['noise03']['scores']
        return bool(noise[k]['macro_f1']>=noise['fixed_filter']['macro_f1']+.005 and
                    noise[k]['global_nmae']<noise['fixed_filter']['global_nmae'] and all(
                        all_metrics[mode]['scores'][k]['macro_f1']>=all_metrics[mode]['scores']['fixed_filter']['macro_f1']-.005
                        for mode in ('clean','contrast_blur')))
    write_json(OUT/'metrics.json',{'modes':all_metrics,'passed':{k:passes(k) for k in ('gated_alignment','noise_trained','gated_noise_trained')},
               'development_scored':False,'reserved_test_evaluated':False,'da_flowcam_evaluated':False})


if __name__=='__main__':
    main()
