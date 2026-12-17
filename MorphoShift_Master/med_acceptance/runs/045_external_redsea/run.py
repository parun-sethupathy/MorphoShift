"""Evaluate the frozen matched predictors on the audited Red Sea label overlap."""

import importlib.util
import json
import re
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.metrics import f1_score,recall_score
from torchvision.models import Swin_T_Weights

OUT=Path(__file__).resolve().parent
RUNS=OUT.parent
PRIOR=RUNS/'044_noise_robustness'
spec=importlib.util.spec_from_file_location('noise_pilot044',PRIOR/'run.py')
pilot=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)
from stress import restore

LABELS={'diatom_chaetoceros':'Chaetoceros_spp','diatom_leptocylindrus':'Leptocylindrus_spp',
        'diatom_rhizosolenia_proboscia':'Proboscia_spp._Rhizosolenia_spp',
        'diatom_thalassionema':'Thalassionema_spp','chlorophyta_pyramimonas':'Pyramimonas_spp',
        'chlorophyta_pyramimonas_small':'Pyramimonas_spp'}
CONCEPTS=('Area','Eccentricity','Solidity','numBlobs','MinorAxisLength','Extent')
LOG={'Area','numBlobs','MinorAxisLength'}
SPECIFIC='Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus'
PREFIX='ifcbdata-redsea-steinsdottir'


def audit():
    meta=json.loads((OUT/'zenodo.json').read_text(encoding='utf-8'))
    if meta['metadata']['license']['id']!='cc-by-4.0':
        raise ValueError('License metadata changed')
    files={f['key']:f for f in meta['files']}
    names=('class_overview.csv',f'{PREFIX}_features.csv',f'{PREFIX}.zip')
    for name in names:
        p=OUT/name
        if p.stat().st_size!=files[name]['size'] or 'md5:'+pilot.digest(p,'md5')!=files[name]['checksum']:
            raise ValueError(f'External file failed integrity check: {name}')
    data=pd.read_csv(OUT/f'{PREFIX}_features.csv')
    overview=pd.read_csv(OUT/'class_overview.csv')
    if overview.n_images.sum()!=len(data) or not data.groupby('class').size().eq(overview.set_index('class').n_images).all():
        raise ValueError('Feature table and class index disagree')
    chosen=data.loc[data['class'].isin(LABELS)].copy()
    duplicated=set(data.loc[data.image.duplicated(keep=False),'image'])
    bad=chosen.image.isin(duplicated)
    dropped=int(bad.sum())
    chosen=chosen.loc[~bad].copy()
    med=set(pd.read_csv(RUNS/'007_day_group_baseline/split_manifest.csv',usecols=['ROI']).ROI)
    if med & set(chosen.image.str.removesuffix('.png')):
        raise ValueError('External ROI overlaps Med')
    if not all(f'{row.bin}_{int(row.roi_number):05}.png'==row.image for row in chosen.itertuples(index=False)):
        raise ValueError('External feature row has inconsistent bin or ROI ID')
    ids=chosen['bin'].str.extract(r'^D(\d{8})T\d{6}_(IFCB\d+)$')
    if ids.isna().any().any():
        raise ValueError('Cannot parse an acquisition day or IFCB ID')
    chosen['day']=ids[0]+'|'+ids[1]
    chosen['label']=chosen['class'].map(LABELS)
    index={}
    with zipfile.ZipFile(OUT/f'{PREFIX}.zip') as archive:
        for name in archive.namelist():
            parts=Path(name).parts
            if len(parts)>=2 and name.endswith('.png'):
                index.setdefault((parts[-2],parts[-1]),[]).append(name)
        keys=list(zip(chosen['class'],chosen.image))
        if any(len(index.get(key,[]))!=1 for key in keys):
            raise ValueError('Image-to-feature join is incomplete or ambiguous')
        chosen['path']=[index[key][0] for key in keys]
        for path in chosen.path:
            with archive.open(path) as handle,Image.open(handle) as image:
                image.load()
    if not chosen.image.is_unique or set(chosen.label)!=set(LABELS.values()):
        raise ValueError('Invalid selected image or label coverage')
    chosen=chosen.sort_values('image').reset_index(drop=True)
    chosen.to_csv(OUT/'audit_manifest.csv',index=False)
    result={'rows':len(chosen),'ambiguous_rows_excluded':dropped,'classes':chosen.label.value_counts().to_dict(),
            'acquisition_days':int(chosen.day.nunique()),'bins':int(chosen['bin'].nunique()),
            'instrument_ids':sorted(ids[1].unique()),'med_roi_overlap':0,'files':{n:files[n]['checksum'] for n in names}}
    pilot.write_json(OUT/'audit.json',result)
    print('Audit',result,flush=True)
    return chosen


def predict(head,v):
    p=head.predict_proba(v)
    classes=head.classes_
    broad=np.flatnonzero(classes=='Chaetoceros_spp').item()
    specific=np.flatnonzero(classes==SPECIFIC).item()
    p[:,broad]+=p[:,specific]
    p[:,specific]=0
    np.testing.assert_allclose(p.sum(1),1.,atol=1e-8)
    return classes[p.argmax(1)]


def paired(truth,a,b,days,classes):
    groups=sorted(set(days)); n=len(groups)
    weights=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=2000)
    def resample(pred):
        true=(truth[:,None]==classes)
        positive=(pred[:,None]==classes)
        tp=np.stack([(true & positive)[days==day].sum(0) for day in groups])
        denom=np.stack([(true[days==day].sum(0)+positive[days==day].sum(0)) for day in groups])
        d=weights@denom
        return np.divide(2*(weights@tp),d,out=np.zeros_like(d,dtype=float),where=d>0).mean(1)
    return np.quantile(resample(b)-resample(a),[.025,.975]).tolist()


def vectors(rows,net,transform,models,threshold,mode):
    result={k:[] for k in models}; flags=[]
    blur=ImageFilter.GaussianBlur(.6)
    with zipfile.ZipFile(OUT/f'{PREFIX}.zip') as archive:
        for start in range(0,len(rows),8):
            images=[]
            for row in rows.iloc[start:start+8].itertuples(index=False):
                with archive.open(row.path) as handle,Image.open(handle) as im:
                    images.append(pilot.corrupted(im.convert('L'),row.image,mode))
            x=pilot.encode(images,net,transform)
            direct=[]
            for im in images:
                flagged=pilot.noise_estimate(im)>threshold
                flags.append(flagged)
                direct.append(np.r_[pilot.measure(im.filter(blur) if flagged else im).image_values,pilot.symmetry(im)])
            for k,model in models.items():
                result[k].append(pilot.forecast(model,x,np.asarray(direct)))
            if (start+8)%1024==0:
                print(mode,start+8,'/',len(rows),flush=True)
    return {k:np.concatenate(v) for k,v in result.items()},float(np.mean(flags))


def main():
    rows=audit()
    source_cfg=json.loads((PRIOR/'config.json').read_text())
    idx,_,y,_,_,_,_,_,_,names,_=pilot.load_inputs()
    m=pd.read_csv(PRIOR/'manifest.csv')
    fit=idx.ROI.isin(m.loc[m.role.eq('fit'),'ROI']).to_numpy()
    if pilot.digest(PRIOR/'manifest.csv')!=source_cfg['manifest_sha256'] or int(fit.sum())!=source_cfg['role_counts']['fit']:
        raise ValueError('Source fit provenance changed')
    use=[names.index(k) for k in CONCEPTS]
    scale=np.quantile(y[fit][:,use],.75,axis=0)-np.quantile(y[fit][:,use],.25,axis=0)
    if np.any(scale<=0):
        raise ValueError('Invalid source concept scale')
    raw=rows.loc[:,CONCEPTS].to_numpy(dtype=float)
    valid=np.isfinite(raw) & (raw>=0)
    for j,name in enumerate(CONCEPTS):
        if name in LOG:
            valid[:,j] &= raw[:,j]>0
            raw[valid[:,j],j]=np.log1p(raw[valid[:,j],j])
        else:
            valid[:,j] &= raw[:,j]<=1
    head=joblib.load(PRIOR/'matched_ebm.joblib')
    if list(head.feature_names_in_)!=source_cfg['schema']:
        raise ValueError('Frozen source head schema changed')
    models={k:[restore(PRIOR/f'{k}_seed{s}.pt',386,16) for s in (42,43,44)] for k in ('clean','noise')}
    net=pilot.encoder().features[:6].eval()
    transform=Swin_T_Weights.IMAGENET1K_V1.transforms()
    truth=rows.label.to_numpy(); classes=np.array(sorted(set(truth))); days=rows.day.to_numpy()
    result={}
    for mode in ('clean','noise03'):
        inputs,flag=vectors(rows,net,transform,models,source_cfg['noise_threshold'],mode)
        pred={k:predict(head,v) for k,v in inputs.items()}
        info={}
        for k,v in inputs.items():
            errors=np.abs(v[:,use]-raw)/scale
            by={name:float(errors[valid[:,j],j].mean()) for j,name in enumerate(CONCEPTS)}
            info[k]={'macro_f1':float(f1_score(truth,pred[k],labels=classes,average='macro',zero_division=0)),
                     'accuracy':float(np.mean(pred[k]==truth)), 'out_of_slice_rate':float(np.mean(~np.isin(pred[k],classes))),
                     'per_class_recall':dict(zip(classes.tolist(),recall_score(truth,pred[k],labels=classes,average=None).tolist())),
                     'per_concept_nmae':by,'six_concept_nmae':float(np.mean(list(by.values())))}
        result[mode]={'models':info,'filter_flag_rate':flag,'paired_gain_95':paired(truth,pred['clean'],pred['noise'],days,classes)}
        rows[['image','day','label']].assign(**pred).to_csv(OUT/f'{mode}_predictions.csv',index=False)
        print(mode,info,flush=True)
    c,n=[result[mode]['models'] for mode in ('clean','noise03')]
    qualifies=bool(n['noise']['macro_f1']>=n['clean']['macro_f1']+.005 and
                   n['noise']['six_concept_nmae']<n['clean']['six_concept_nmae'] and
                   c['noise']['macro_f1']>=c['clean']['macro_f1']-.005)
    pilot.write_json(OUT/'metrics.json',{'modes':result,'qualifies':qualifies,
               'valid_concept_pairs':dict(zip(CONCEPTS,valid.sum(0).tolist())),
               'reserved_test_evaluated':False,'da_flowcam_evaluated':False})


if __name__=='__main__':
    main()
