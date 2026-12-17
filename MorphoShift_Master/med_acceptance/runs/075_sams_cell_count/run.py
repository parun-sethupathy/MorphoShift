"""Check frozen blob counts and fit supervised count probes on other genera."""

from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path
import shutil
import time
import warnings
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torchvision.models import Swin_T_Weights

from audit import ARCHIVE, OUT

RUNS=OUT.parent


def load(name, folder):
    spec=importlib.util.spec_from_file_location(name,RUNS/folder/'run.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def worker_setup(threshold):
    global _worker_threshold, _worker_workflow, _worker_pilot, _worker_zip, _worker_limit
    _worker_threshold=threshold
    _worker_workflow=load('workflow048','048_measurement_workflow')
    _worker_pilot=load('local056','056_whoi_label_budget').pilot
    _worker_zip=ZipFile(ARCHIVE)
    _worker_limit=threadpool_limits(limits=1)
    warnings.filterwarnings('ignore',category=FutureWarning,module=r'ifcb_features\..*')


def prepare_batch(paths):
    crops, values, blobs = [], [], []
    blur=ImageFilter.GaussianBlur(.6)
    for path in paths:
        with _worker_zip.open(path) as source, Image.open(source) as raw:
            image=raw.convert('L')
        crops.append(image)
        filtered=image.filter(blur) if _worker_pilot.noise_estimate(image)>_worker_threshold else image
        values.append(np.r_[_worker_pilot.measure(filtered).image_values,_worker_pilot.symmetry(image)])
        try:
            blobs.append(float(_worker_workflow.RoiFeatures(np.asarray(image)).num_blobs))
        except (ValueError,TypeError,IndexError,ArithmeticError,AttributeError,OSError):
            blobs.append(np.nan)
    return crops,np.asarray(values),np.asarray(blobs)


def acquire(rows, local, checked, cfg, estimator, output):
    if output.exists():
        with np.load(output,allow_pickle=False) as results:
            np.testing.assert_array_equal(results['ROI'],rows.ROI)
            assert results['input_hash'].item()==checked['manifest_sha256']
            return results['concept'],results['image'],results['blob']
    pilot=local.pilot
    backbone=pilot.encoder().features[:6].eval()
    transform=Swin_T_Weights.IMAGENET1K_V1.transforms()
    concepts, images, blobs = [], [], []
    started=time.monotonic()
    groups=[rows.iloc[start:start+64] for start in range(0,len(rows),64)]
    expected={f'block_{i:03d}.npz':group for i,group in enumerate(groups)}
    pending=[(OUT/name, group) for name,group in expected.items() if not (OUT/name).is_file()]
    with ProcessPoolExecutor(max_workers=4,initializer=worker_setup,initargs=(cfg['noise_threshold'],)) as pool:
        ready=pool.map(prepare_batch,[group.path.tolist() for _,group in pending])
        for index, ((path,group),(crops,values,measured)) in enumerate(zip(pending,ready,strict=True),1):
            x=np.concatenate([pilot.encode(crops[k:k+8],backbone,transform) for k in range(0,len(crops),8)])
            c=pilot.forecast(estimator,x,values)
            with path.with_suffix('.tmp').open('wb') as f:
                np.savez(f,ROI=group.ROI.to_numpy(dtype=str),concept=c,image=x,blob=measured,
                         input_hash=checked['manifest_sha256'])
            path.with_suffix('.tmp').replace(path)
            if index==4:
                projected=(time.monotonic()-started)*len(pending)/4
                print(f'Projected encoding time {projected:.0f}s',flush=True)
                if projected>12*3600:
                    raise RuntimeError('Projected encoding exceeds 12 hours')
            if index%8==0 or index==len(pending):
                print(f'Encoded {len(expected)-len(pending)+index}/{len(expected)} blocks',flush=True)
    for name,group in expected.items():
        with np.load(OUT/name,allow_pickle=False) as block:
            np.testing.assert_array_equal(block['ROI'],group.ROI)
            assert block['input_hash'].item()==checked['manifest_sha256']
            concepts.append(block['concept'])
            images.append(block['image'])
            blobs.append(block['blob'])
    concepts,images,blobs=np.concatenate(concepts),np.concatenate(images),np.concatenate(blobs)
    assert np.isfinite(concepts).all() and np.isfinite(images).all()
    assert concepts.shape==(len(rows),23) and images.shape==(len(rows),386)
    with output.with_suffix('.tmp').open('wb') as f:
        np.savez(f,ROI=rows.ROI.to_numpy(dtype=str),concept=concepts,image=images,blob=blobs,input_hash=checked['manifest_sha256'])
    output.with_suffix('.tmp').replace(output)
    return concepts,images,blobs


def errors(y,p):
    keep=np.isfinite(p)
    assert keep.any()
    y,p=y[keep],p[keep]
    difference=p-y
    rank=float(spearmanr(y,p).statistic) if np.unique(p).size>1 and np.unique(y).size>1 else None
    return {'n':len(y),'mae':float(np.abs(difference).mean()),'bias':float(difference.mean()),
            'spearman':rank,'exact_rounded':float((np.rint(p)==y).mean())}


def paired(y,arm,base,days):
    groups,which=np.unique(days,return_inverse=True)
    improvement=np.abs(base-y)-np.abs(arm-y)
    values=np.bincount(which,weights=improvement)
    counts=np.bincount(which)
    weights=np.random.default_rng(42).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=2000)
    return np.quantile((weights@values)/(weights@counts),[.025,.975]).tolist()


def main():
    if shutil.disk_usage(OUT).free<10*1024**3:
        raise RuntimeError('Below the disk floor')
    assert torch.cuda.is_available()
    local=load('local056','056_whoi_label_budget')
    digest=local.pilot.digest
    checked=json.loads((OUT/'audit.json').read_text())
    assert digest(ARCHIVE)==checked['archive_sha256'] and digest(OUT/'manifest.csv')==checked['manifest_sha256']
    cfg=json.loads((local.prior/'config.json').read_text())
    hashes=json.loads((local.WHOI/'metrics.json').read_text())['frozen_sha256']
    assert all(digest(local.prior/name)==value for name,value in hashes.items())
    rows=pd.read_csv(OUT/'manifest.csv')
    syke=pd.read_csv(RUNS/'074_syke_confirmation/manifest.csv',usecols=['ROI'])
    assert set(rows.ROI).isdisjoint(syke.ROI) and rows.ROI.is_unique and rows.pixel_hash.is_unique
    estimator=[local.red.restore(local.prior/f'noise_seed{s}.pt',386,16) for s in local.pilot.SEEDS]
    c,x,direct=acquire(rows,local,checked,cfg,estimator,OUT/'features.npz')
    y=rows['count'].to_numpy()
    pred=rows[['ROI','genus','day','instrument','count']].copy()
    pred['estimated_blobs']=np.expm1(c[:,cfg['schema'].index('numBlobs')])
    pred['measured_blobs']=direct
    assert pred.estimated_blobs.ge(0).all()
    with threadpool_limits(limits=3):
        scores={}
        for genus,g in pred.groupby('genus'):
            keep=rows.genus.eq(genus).to_numpy()
            truth=y[keep]
            train=~keep & ~rows.day.isin(g.day).to_numpy()
            assert not (set(rows.loc[train,'day'])&set(g.day)) and not rows.loc[train,'genus'].eq(genus).any()
            observed=pred.loc[keep,['estimated_blobs','measured_blobs']]
            result={k:errors(truth,observed[k].to_numpy()) for k in observed}
            usable=len(g)>=100 and g.day.nunique()>=10 and len(np.unique(truth))>1 and train.sum()>=300 and rows.loc[train,'day'].nunique()>=10
            if usable:
                control=np.full(len(g),np.median(y[train]))
                pred.loc[keep,'train_median']=control
                result['train_median']=errors(truth,control)
                predicted={}
                for key,all_inputs in [('concept_regression',c),('image_regression',x)]:
                    model=make_pipeline(StandardScaler(),Ridge(alpha=1.,solver='svd'))
                    model.fit(all_inputs[train],np.log1p(y[train]))
                    v=np.expm1(np.clip(model.predict(all_inputs[keep]),np.log(2),np.log1p(y[train].max())))
                    pred.loc[keep,key]=v
                    predicted[key]=v
                    result[key]=errors(truth,v)
                    result[f'{key}_gain_vs_median_95']=paired(truth,v,control,g.day)
                result['concept_gain_vs_image_95']=paired(truth,predicted['concept_regression'],predicted['image_regression'],g.day)
            scores[genus]={'fit_rows':int(train.sum()),'fit_dates':int(rows.loc[train,'day'].nunique()),
                           'scored_rows':len(g),'scored_dates':int(g.day.nunique()),'count_probe_eligible':bool(usable),'scores':result}
    pred.to_csv(OUT/'predictions.csv',index=False)
    by_count=[]
    groups=pd.cut(pred['count'],[0,1,3,6,np.inf],labels=['1','2–3','4–6','7+'])
    for (genus, count_group),g in pred.groupby(['genus',groups],observed=True):
        for key in ['estimated_blobs','measured_blobs','concept_regression','image_regression']:
            values=g[key].to_numpy()
            if np.isfinite(values).any():
                by_count.append({'genus':genus,'count_range':count_group,'method':key,**errors(g['count'].to_numpy(),values)})
    pd.DataFrame(by_count).to_csv(OUT/'by_count.csv',index=False)
    same=pred.dropna(subset=['measured_blobs'])
    paired_blobs={g:{k:errors(t['count'].to_numpy(),t[k].to_numpy()) for k in ('measured_blobs','estimated_blobs')}
                  for g,t in same.groupby('genus')}
    all_mae={k:float(np.mean([g['scores'][k]['mae'] for g in scores.values() if k in g['scores']]))
             for k in ('estimated_blobs','measured_blobs','train_median','concept_regression','image_regression')}
    local.pilot.write_json(OUT/'metrics.json',{'cohorts':scores,'mean_mae_by_genus':all_mae,'paired_blobs':paired_blobs,
                                             'reference_sha256':checked['archive_sha256'],'frozen_sha256':hashes})
    print(all_mae,flush=True)


if __name__=='__main__':
    main()
