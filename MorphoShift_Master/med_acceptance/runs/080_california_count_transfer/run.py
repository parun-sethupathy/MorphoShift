"""Score Scottish-only count models on the audited external images."""

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torchvision.models import Swin_T_Weights

from audit_california import OUT, SAMS, SOURCE, digest

GRID = OUT.parent/'076_box_supervised_grid_count'


def features(rows, pilot):
    cache = OUT/'external_features.npz'
    if cache.exists():
        with np.load(cache,allow_pickle=False) as f:
            np.testing.assert_array_equal(f['ROI'],rows.ROI)
            assert f['manifest_hash'].item()==digest(OUT/'manifest.csv')
            return f['features']
    net = pilot.encoder().features[:6].eval()
    transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
    series = []
    for start in range(0,len(rows),8):
        batch = []
        for row in rows.iloc[start:start+8].itertuples(index=False):
            with Image.open(SOURCE/row.image) as image:
                pixels = np.asarray(image)
                assert pixels.dtype==np.uint8 and pixels.ndim==2 and image.size==(row.width,row.height)
                assert hashlib.sha256(repr(pixels.shape).encode()+pixels.tobytes()).hexdigest()==row.pixel_sha256
                batch.append(image.copy())
        series.append(pilot.encode(batch,net,transform))
    x = np.concatenate(series)
    with cache.with_suffix('.tmp').open('wb') as stream:
        np.savez(stream, ROI=rows.ROI.to_numpy(dtype=str), features=x, manifest_hash=digest(OUT/'manifest.csv'))
    cache.with_suffix('.tmp').replace(cache)
    return x


def evaluate(rows, sam):
    result = {'crops':len(rows),'dates':rows.day.nunique(),'arms':{}}
    y, g = rows['count'].to_numpy(), rows.day.to_numpy()
    for regime in ('all','other_genera'):
        keys = ('pooled','median','size')
        p = {k:rows[f'{regime}_{k}'].to_numpy() for k in keys}
        stats = {k:{**sam.errors(y,v), 'within_one_rounded':float((np.abs(np.rint(v)-y)<=1).mean())} for k,v in p.items()}
        strongest = min(('median','size'),key=lambda k:stats[k]['mae'])
        relative = float(1-stats['pooled']['mae']/stats[strongest]['mae'])
        paired = {k:sam.paired(y,p['pooled'],p[k],g) for k in ('median','size')}
        result['arms'][regime] = {'scores':stats,'stronger_simple_control':strongest,'relative_mae_gain':relative,
            'paired_mae_gain_95':paired,'passing':bool(relative>=.15 and paired[strongest][0]>0)}
    return result


def main():
    assert shutil.disk_usage(OUT).free>=10*1024**3 and torch.cuda.is_available()
    info = json.loads((OUT/'audit.json').read_text())
    assert info['passes'] and digest(OUT/'manifest.csv')==info['manifest_sha256']
    spec = importlib.util.spec_from_file_location('grid076',GRID/'run.py')
    grid = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(grid)
    sam = grid.import_sams()
    pilot = sam.load('local056','056_whoi_label_budget').pilot
    rows = pd.read_csv(OUT/'manifest.csv')
    scot = pd.read_csv(SAMS/'manifest.csv')
    assert set(scot.ROI).isdisjoint(rows.ROI) and len(scot)==4000 and rows.ROI.is_unique
    source_info = json.loads((SAMS/'audit.json').read_text())
    assert digest(SAMS/'manifest.csv')==source_info['manifest_sha256']
    ext = features(rows,pilot)
    assert ext.shape==(len(rows),386) and np.isfinite(ext).all()
    np.testing.assert_array_equal(ext[:,-2:],np.log1p(rows[['width','height']].to_numpy()).astype(np.float16))
    with np.load(GRID/'capture.npz',allow_pickle=False) as data:
        np.testing.assert_array_equal(data['ROI'],scot.ROI)
        assert data['manifest_hash'].item()==source_info['manifest_sha256']
        votes = data['count_tiles']
        np.testing.assert_array_equal(votes.sum(1),scot['count'])
        raw = np.concatenate((data['pooled'],ext[:,:384].astype(np.float16)))
        dim = np.concatenate((data['dims'],ext[:,384:])).astype(np.float32)
    safe_targets = np.pad(votes,((0,len(rows)),(0,0)))
    device = tuple(torch.as_tensor(v,device='cuda') for v in (raw,dim,safe_targets.astype(np.float32)))
    external_ids = np.arange(len(scot),len(scot)+len(rows))
    usable = ~scot.day.isin(rows.day)
    fit_records,fit_summary = [],{}
    with threadpool_limits(limits=3):
        for tag, subset in [('all',usable),('other_genera',usable&scot.genus.ne('pseudo-nitzschia'))]:
            fit = np.flatnonzero(subset)
            fit_group = scot.iloc[fit]
            assert len(fit)>=300 and fit_group.day.nunique()>=10 and set(fit_group.day).isdisjoint(rows.day)
            fit_records.append(fit_group[['ROI','day','genus']].assign(arm=tag))
            fit_summary[tag] = {'crops':len(fit),'dates':fit_group.day.nunique(),'genera':sorted(fit_group.genus.unique())}
            y = fit_group['count'].to_numpy()
            rows[f'{tag}_median'] = np.median(y)
            ridge = make_pipeline(StandardScaler(),Ridge(alpha=1.)).fit(dim[fit],np.log1p(y))
            rows[f'{tag}_size'] = np.expm1(np.clip(ridge.predict(dim[external_ids]),np.log1p(y.min()),np.log1p(y.max())))
            predictions = []
            for seed in grid.SEEDS:
                test,_ = grid.fit_predict(*device,fit,external_ids,'pooled',seed)
                rows[f'{tag}_seed{seed}'] = test
                predictions.append(test)
            rows[f'{tag}_pooled'] = np.mean(predictions,axis=0)
            assert rows[f'{tag}_pooled'].gt(0).all()
            print(f'Fit {tag} on {len(fit)} Scottish crops',flush=True)
    report = {'fit':fit_summary, 'overall':evaluate(rows,sam), 'by_instrument':{}, 'by_count':{},
              'overlapping_days_excluded':sorted(set(scot.day)&set(rows.day)),
              'manifest_sha256':info['manifest_sha256'],'source_manifest_sha256':source_info['manifest_sha256'],
              'spatial_capture_sha256':digest(GRID/'capture.npz'),'count_recipe_sha256':digest(GRID/'run.py')}
    for name,g in rows.groupby('instrument'):
        if len(g)>=50 and g.day.nunique()>=10:
            report['by_instrument'][name] = evaluate(g,sam)
    for name,g in rows.groupby(pd.cut(rows['count'],[0,2,4,np.inf],labels=['1–2','3–4','5+']),observed=True):
        report['by_count'][name] = {'crops':len(g),'dates':g.day.nunique(),**{
            k:sam.errors(g['count'].to_numpy(),g[k].to_numpy()) for k in ('all_pooled','other_genera_pooled')}}
    rows.to_csv(OUT/'predictions.csv',index=False)
    pd.concat(fit_records).to_csv(OUT/'fitting_rois.csv',index=False)
    pilot.write_json(OUT/'metrics.json', report)
    print(report['overall'],flush=True)


if __name__ == '__main__':
    main()
