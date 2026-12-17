"""Allocate frozen external counts using Scottish-only local grid models."""

import importlib.util
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision.models import Swin_T_Weights

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
BASE = RUNS/'080_california_count_transfer'
GRID = RUNS/'076_box_supervised_grid_count'
SAMS = RUNS/'075_sams_cell_count'


def module(name, source):
    spec = importlib.util.spec_from_file_location(name,source)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@torch.inference_mode()
def encode(rows, grid, pilot, source, digest):
    transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
    resize,crop = transform.resize_size[0],transform.crop_size[0]
    net = pilot.encoder().features[:6].eval()
    fields,labels,pooled = [],[],[]
    for start in range(0,len(rows),8):
        images = []
        for row in rows.iloc[start:start+8].itertuples(index=False):
            with Image.open(source/row.image) as raw:
                assert raw.size==(row.width,row.height) and raw.mode=='L'
                image=raw.copy()
            label_file = source/f'data/labels/{row.ROI}.txt'
            assert digest(label_file)==row.annotation_sha256
            centers = []
            for line in label_file.read_text(encoding='utf-8-sig').splitlines():
                if line.strip():
                    poly=np.asarray(line.split()[1:],dtype=float).reshape(-1,2)
                    centers.append((poly.min(0)+poly.max(0))/2)
            assert len(centers)==row.count
            labels.append(grid.centers_to_tiles(np.asarray(centers),*image.size,resize,crop))
            images.append(image)
        batch = torch.stack([pilot.prepare(im,transform) for im in images]).cuda()
        with torch.autocast('cuda',dtype=torch.float16):
            maps = net(batch)
        assert maps.shape[1:]==(14,14,384)
        d=F.avg_pool2d(maps.permute(0,3,1,2).float(),2).permute(0,2,3,1).flatten(1,2)
        fields.append(d.cpu().numpy().astype(np.float16))
        pooled.append(maps.float().mean((1,2)).cpu().numpy().astype(np.float16))
    data = np.concatenate(fields),np.asarray(labels,dtype=np.int16),np.concatenate(pooled)
    np.savez(OUT/'external_spatial.npz', ROI=rows.ROI.to_numpy(dtype=str), grid=data[0], truth=data[1], pooled=data[2])
    return data


def main():
    assert torch.cuda.is_available() and shutil.disk_usage(OUT).free>=10*1024**3
    sys.path.insert(0,str(BASE))
    from audit_california import SOURCE, digest
    grid = module('grid076',GRID/'run.py')
    sampler = grid.import_sams()
    pilot = sampler.load('local056','056_whoi_label_budget').pilot
    paired = module('map078',RUNS/'078_conserved_count_maps/run.py').paired
    previous = json.loads((BASE/'metrics.json').read_text())
    assert digest(BASE/'manifest.csv')==previous['manifest_sha256']
    assert digest(SAMS/'manifest.csv')==previous['source_manifest_sha256']
    assert digest(GRID/'capture.npz')==previous['spatial_capture_sha256'] and digest(GRID/'run.py')==previous['count_recipe_sha256']
    rows = pd.read_csv(BASE/'predictions.csv')
    scot = pd.read_csv(SAMS/'manifest.csv')
    pick = pd.read_csv(BASE/'fitting_rois.csv')
    ext,truth,pooled = encode(rows,grid,pilot,SOURCE,digest)
    np.testing.assert_array_equal(truth.sum(1),rows['count'])
    with np.load(BASE/'external_features.npz',allow_pickle=False) as f, np.load(GRID/'capture.npz',allow_pickle=False) as c:
        np.testing.assert_array_equal(f['ROI'],rows.ROI)
        np.testing.assert_array_equal(c['ROI'],scot.ROI)
        np.testing.assert_allclose(pooled,f['features'][:,:384],atol=.002,rtol=.002)
        device = tuple(torch.tensor(v,device='cuda') for v in (
            np.concatenate((c['grid'],ext)),np.vstack((c['dims'],f['features'][:,384:])).astype(np.float32),
            np.pad(c['count_tiles'],((0,len(rows)),(0,0))).astype(np.float32)))
    ids = np.arange(len(scot),len(scot)+len(rows))
    score = rows[['ROI','day','instrument','count']].copy()
    maps = {}
    for regime,selection in pick.groupby('arm'):
        train = pd.Index(scot.ROI).get_indexer(selection.ROI)
        assert (train>=0).all() and set(selection.day).isdisjoint(rows.day)
        np.testing.assert_array_equal(scot.day.iloc[train],selection.day)
        totals = rows[f'{regime}_pooled'].to_numpy()[:,None]
        assert (totals>0).all()
        maps[f'{regime}_uniform'] = np.broadcast_to(totals/49,truth.shape)
        for arm in ('total_grid','box_grid'):
            estimates=[]
            for seed in grid.SEEDS:
                _, tile = grid.fit_predict(*device,train,ids,arm,seed)
                assert np.isfinite(tile).all() and (tile>0).all()
                estimates.append(tile)
            v = np.mean(estimates,axis=0).astype(np.float64)
            maps[f'{regime}_{arm}'] = (v/v.sum(1,keepdims=True))*totals
            print(f'Completed {regime} {arm}',flush=True)
        for k in ('uniform','total_grid','box_grid'):
            pred=maps[f'{regime}_{k}']
            np.testing.assert_allclose(pred.sum(1),totals[:,0],rtol=1e-9,atol=1e-9)
            diff=np.abs(pred-truth)
            score[f'{regime}_{k}_all']=diff.mean(1)
            score[f'{regime}_{k}_occupied']=(diff*(truth>0)).sum(1)/(truth>0).sum(1)
    results = {}
    subsets = {'overall':score, **{k:g for k,g in score.groupby('instrument') if len(g)>=50 and g.day.nunique()>=10}}
    for name,group in subsets.items():
        results[name] = {'crops':len(group),'dates':group.day.nunique(),'arms':{}}
        for regime in sorted(pick.arm.unique()):
            t,b=group[f'{regime}_total_grid_occupied'],group[f'{regime}_box_grid_occupied']
            gain=float(1-b.mean()/t.mean())
            interval=paired(t,b,group.day)
            results[name]['arms'][regime]={'errors':group.filter(regex=f'^{regime}_(uniform|total_grid|box_grid)_').mean().to_dict(),
                'relative_occupied_tile_mae_gain':gain,'mae_gain_95':interval,'passing':bool(gain>=.15 and interval[0]>0)}
    score.to_csv(OUT/'per_crop.csv',index=False)
    np.savez(OUT/'maps.npz',ROI=rows.ROI.to_numpy(dtype=str),truth=truth,**maps)
    pilot.write_json(OUT/'metrics.json',results)
    print(results['overall'],flush=True)


if __name__=='__main__':
    main()
