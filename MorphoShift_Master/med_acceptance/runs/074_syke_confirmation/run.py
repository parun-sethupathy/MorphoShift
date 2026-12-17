"""Replay the frozen equal-budget recipes on the eligible SYKE cohort."""

import importlib.util
import json
from pathlib import Path
import shutil
import time
import zipfile

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torchvision.models import Swin_T_Weights

from audit import archive_source, digest

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
MIXED = RUNS/'065_multisite_calibration'


def load(name, folder):
    spec = importlib.util.spec_from_file_location(name, RUNS/folder/'run.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fit_heads(local, previous):
    pilot = local.pilot
    idx, med_image, targets, _, _, scoring, _, _, _, _, _ = pilot.load_inputs()
    fit = pd.read_csv(local.prior/'manifest.csv')
    selected = idx.ROI.isin(fit.loc[fit.role.eq('fit'),'ROI']).to_numpy()
    assert selected.sum()==16852 and set(idx.loc[selected,'day_group']).isdisjoint(idx.loc[scoring,'day_group'])
    cfg = json.loads((local.prior/'config.json').read_text())
    assert digest(local.prior/'manifest.csv')==cfg['manifest_sha256']
    hashes = json.loads((local.WHOI/'metrics.json').read_text())['frozen_sha256']
    assert all(digest(local.prior/name)==v for name,v in hashes.items())
    estimators=[local.red.restore(local.prior/f'noise_seed{s}.pt',386,16) for s in pilot.SEEDS]
    with np.load(RUNS/'026_concept_capacity/symmetry_cues.npz',allow_pickle=False) as c:
        np.testing.assert_array_equal(c['ROI'],idx.ROI)
        med_concepts=pilot.forecast(estimators,med_image[selected],np.column_stack((targets[selected,16:],c['cues'][selected])))
    whoi = pd.read_csv(local.WHOI/'manifest.csv')
    with np.load(RUNS/'056_whoi_label_budget/whoi_concepts.npz',allow_pickle=False) as c, np.load(
        RUNS/'054_transfer_image_control/WHOI_clean_features.npz',allow_pickle=False) as i:
        np.testing.assert_array_equal(c['ROI'],whoi.ROI)
        np.testing.assert_array_equal(i['ROI'],whoi.image)
        whoi_features={'image':i['features'],'concept':c['v']}
    sources={'image':med_image[selected], 'concept':med_concepts}
    ids = {site:pd.Index(r) for site,r in [('med',idx.ROI[selected]),('whoi',whoi.ROI)]}
    med_label=idx.loc[selected,'class'].replace({local.red.SPECIFIC:'Chaetoceros_spp'}).to_numpy()
    labels={'med':med_label,'whoi':whoi.label.to_numpy()}
    pick=pd.read_csv(MIXED/'fit_labels.csv')
    pick=pick.loc[pick.arm.isin(['med','mixed'])]
    late=ids['whoi'].get_indexer(previous.ROI)
    assert (late>=0).all()
    models={}
    for (arm,seed), part in pick.groupby(['arm','seed']):
        assert part.label.value_counts().eq(100).all() and part.ROI.is_unique
        assert part.loc[part.site.eq('whoi'),'day'].lt(previous.day.min()).all()
        a=ids['med'].get_indexer(part.loc[part.site.eq('med'),'ROI'])
        b=ids['whoi'].get_indexer(part.loc[part.site.eq('whoi'),'ROI'])
        assert (a>=0).all() and (b>=0).all()
        np.testing.assert_array_equal(part.label,np.r_[labels['med'][a],labels['whoi'][b]])
        for mode, features in sources.items():
            model=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',max_iter=1000,random_state=42))
            model.fit(np.concatenate((features[a],whoi_features[mode][b])),part.label)
            assert model.steps[-1][1].n_iter_.max()<1000
            key=f'{mode}_{arm}_{seed}'
            np.testing.assert_array_equal(model.predict(whoi_features[mode][late]),previous[key])
            models[key]=model
    assert len(models)==20
    return models,estimators,cfg


def encode(archive, rows, local, estimators, cfg):
    pilot = local.pilot
    net=pilot.encoder().features[:6].eval()
    transform=Swin_T_Weights.IMAGENET1K_V1.transforms()
    blur=ImageFilter.GaussianBlur(.6)
    concepts, features, used_filter = [],[],[]
    for start in range(0,len(rows),8):
        images=[]
        for path in rows.path.iloc[start:start+8]:
            with archive.open(path) as f, Image.open(f) as image:
                images.append(image.convert('L'))
        x=pilot.encode(images,net,transform)
        direct=[]
        for image in images:
            flagged=pilot.noise_estimate(image)>cfg['noise_threshold']
            texture_image=image.filter(blur) if flagged else image
            direct.append(np.r_[pilot.measure(texture_image).image_values,pilot.symmetry(image)])
            used_filter.append(flagged)
        concepts.append(pilot.forecast(estimators,x,np.asarray(direct)))
        features.append(x)
        if (start+8)%256==0:
            print(f'Encoded {start+8}/{len(rows)}',flush=True)
    return np.concatenate(concepts),np.concatenate(features),np.asarray(used_filter)


def summarize(local, rows, keys):
    y=rows.label.to_numpy()
    days=rows.day.to_numpy()
    classes=np.unique(y)
    info={}
    for k in keys:
        pred=rows[k].to_numpy()
        precision, recall, _, _=precision_recall_fscore_support(y,pred,labels=classes,zero_division=0)
        info[k]={'macro_f1':f1_score(y,pred,labels=classes,average='macro',zero_division=0),
                 'accuracy':float(np.mean(y==pred)), 'outside':float(np.mean(~np.isin(pred,classes))),
                 'precision':dict(zip(classes,precision)), 'recall':dict(zip(classes,recall))}
    effects, monthly={},[]
    rows=rows.assign(month=rows.day.str[:7])
    for mode in ('concept','image'):
        base,test=f'{mode}_med',f'{mode}_mixed'
        delta = info[test]['macro_f1']-info[base]['macro_f1']
        paired = local.red.paired(y,rows[base].to_numpy(),rows[test].to_numpy(),days,classes)
        effects[mode]={'delta':delta,'paired_day_95':paired}
        for month in sorted(rows.month.unique()):
            g=rows.loc[rows.month.ne(month)]
            if g.label.nunique()!=len(classes):
                continue
            f = {k:f1_score(g.label,g[k],labels=classes,average='macro',zero_division=0) for k in (base,test)}
            monthly.append({'mode':mode,'omitted_month':month,'omitted_crops':len(rows)-len(g),'delta':f[test]-f[base]})
    pd.DataFrame(monthly).to_csv(OUT/'leave_month_out.csv',index=False)
    return info,effects


def main():
    if shutil.disk_usage(OUT).free<10*1024**3:
        raise RuntimeError('Below the disk floor')
    assert torch.cuda.is_available()
    started=time.monotonic()
    audit=json.loads((OUT/'audit.json').read_text())
    assert audit['passes'] and digest(OUT/'manifest.csv')==audit['manifest_sha256']
    metadata=json.loads((OUT/'zenodo.json').read_text(encoding='utf-8'))
    file=next(f for f in metadata['files'] if f['key']=='Syke-plankton_IFCB_2025.zip')
    source, acquisition=archive_source(file)
    assert acquisition==audit['acquisition']
    rows=pd.read_csv(OUT/'manifest.csv')
    previous=pd.read_csv(MIXED/'whoi_predictions.csv')
    local=load('local056','056_whoi_label_budget')
    groups=np.asarray(local.GROUPS)
    assert rows.ROI.is_unique and set(rows.label).issubset(groups) and len(groups)==5
    with threadpool_limits(limits=3):
        models,estimators,cfg=fit_heads(local,previous)
    assert all(np.array_equal(model.classes_,groups) for model in models.values())
    joblib.dump(models,OUT/'class_heads.joblib')
    common={'manifest_sha256':audit['manifest_sha256'],'design_sha256':digest(OUT/'DESIGN.md'),
            'script_sha256':digest(Path(__file__)),'heads_sha256':digest(OUT/'class_heads.joblib'),
            'fit_labels_sha256':digest(MIXED/'fit_labels.csv'),'replayed_predictions':len(models)*len(previous),
            'source_044_checkpoint_hashes':json.loads((local.WHOI/'metrics.json').read_text())['frozen_sha256'],
            'output_groups':groups.tolist(),'reserved_tests_used':False}
    local.pilot.write_json(OUT/'frozen.json',common)
    with zipfile.ZipFile(source) as z:
        concepts,images,filtered=encode(z,rows,local,estimators,cfg)
    assert concepts.shape==(len(rows),23) and images.shape==(len(rows),386)
    assert np.isfinite(concepts).all() and np.isfinite(images).all()
    np.savez(OUT/'features.npz',ROI=rows.ROI.to_numpy(dtype=str),concept=concepts,image=images,filtered=filtered)
    for key,m in models.items():
        rows[key]=m.predict(concepts if key.startswith('concept') else images)
    keys=['concept_med','concept_mixed','image_med','image_mixed']
    for key in keys:
        p=rows[[f'{key}_{seed}' for seed in range(42,47)]].to_numpy()
        rows[key]=groups[(p[:,:,None]==groups).sum(1).argmax(1)]
    rows.to_csv(OUT/'predictions.csv',index=False)
    scores,effects=summarize(local,rows,keys)
    support=[]
    for label,g in rows.groupby('label'):
        weights=g.day.value_counts(normalize=True)
        support.append({'label':label,'crops':len(g),'dates':len(weights),'effective_dates':float(1/np.square(weights).sum())})
    for folder,g in rows.groupby('folder'):
        support.append({'folder':folder,'crops':len(g),'dates':g.day.nunique(),
                        'recall':{k:float(g[k].eq(g.label).mean()) for k in keys}})
    primary=effects['concept']
    data={'rows':len(rows),'dates':rows.day.nunique(),'cohort':support,'scores':scores,'effects':effects,
          'passed':bool(primary['delta']>=.020 and primary['paired_day_95'][0]>0),
          'filter_rate':float(filtered.mean()),'runtime_seconds':time.monotonic()-started}
    local.pilot.write_json(OUT/'metrics.json',data)
    print(json.dumps(data),flush=True)


if __name__=='__main__':
    main()
