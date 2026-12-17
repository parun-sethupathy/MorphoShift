"""Compare pooled and box-supervised local cell counting on held-out genera."""

from io import BytesIO
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import Swin_T_Weights

OUT=Path(__file__).resolve().parent
SAMS=OUT.parent/'075_sams_cell_count'
SEEDS=(42,43,44)
ARMS=('pooled','total_grid','box_grid')


def import_sams():
    sys.path.insert(0,str(SAMS))
    spec=importlib.util.spec_from_file_location('sams075',SAMS/'run.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def centers_to_tiles(centers,w,h,resize,crop):
    side=math.ceil(max(w,h)*1.12)
    offset=np.asarray(((side-w)//2,(side-h)//2))
    cut=round((resize-crop)/2)
    mapped=(centers*np.asarray([w,h])+offset)*resize/side-cut
    assert ((mapped>=0)&(mapped<crop)).all(), 'An annotated center left the transformed canvas'
    x,y=np.floor(mapped/crop*7).astype(int).T
    return np.bincount(y*7+x,minlength=49)


@torch.inference_mode()
def encode(pilot, rows, archive_path, cfg):
    weight=Swin_T_Weights.IMAGENET1K_V1
    net=pilot.encoder().features[:6].eval()
    transform=weight.transforms()
    resize,crop=transform.resize_size[0],transform.crop_size[0]
    test=centers_to_tiles(np.array([[0.,0.],[.5,.5],[1.,1.]]),300,300,resize,crop)
    assert test[[0,24,48]].tolist()==[1,1,1] and test.sum()==3
    features,labels,dims,pooled=[],[],[],[]
    with ZipFile(archive_path) as z:
        for start in range(0,len(rows),8):
            images=[]
            for row in rows.iloc[start:start+8].itertuples(index=False):
                with Image.open(BytesIO(z.read(row.path))) as raw:
                    image=raw.convert('L')
                boxes=np.loadtxt(BytesIO(z.read(row.annotations)),ndmin=2)
                assert len(boxes)==row.count
                labels.append(centers_to_tiles(boxes[:,1:3],*image.size,resize,crop))
                images.append(image)
            batch=torch.stack([pilot.prepare(im,transform) for im in images]).cuda()
            with torch.autocast('cuda',dtype=torch.float16):
                grid=net(batch)
            assert grid.shape[1:]==(14,14,384)
            spatial=F.avg_pool2d(grid.permute(0,3,1,2).float(),2).permute(0,2,3,1).flatten(1,2)
            features.append(spatial.cpu().numpy().astype(np.float16))
            pooled.append(grid.float().mean((1,2)).cpu().numpy().astype(np.float16))
            dims.append(np.log1p([im.size for im in images]).astype(np.float16))
            if (start+8)%512==0:
                print(f'Cached {start+8}/{len(rows)} grids',flush=True)
    data={'grid':np.concatenate(features),'pooled':np.concatenate(pooled),'dims':np.concatenate(dims),
          'count_tiles':np.asarray(labels,dtype=np.int16),'ROI':rows.ROI.to_numpy(dtype=str),
          'manifest_hash':np.asarray(cfg['manifest_sha256'])}
    with (OUT/'capture.tmp').open('wb') as f:
        np.savez(f,**data)
    (OUT/'capture.tmp').replace(OUT/'capture.npz')
    return data


def fit_predict(x, dim, votes, train, val, arm, seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    mean,sd=dim[train].mean(0),dim[train].std(0)
    assert (sd>0).all()
    d=(dim-mean)/sd
    y=votes.sum(1)
    model=nn.Sequential(nn.Linear(386,32),nn.GELU(),nn.Linear(32,1)).cuda()
    initial=float(y[train].median())/(1 if arm=='pooled' else 49)
    with torch.no_grad():
        model[-1].bias.fill_(initial+math.log(-math.expm1(-initial)))
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)

    def forward(indices):
        tile=x[indices].float()
        delta=d[indices]
        if tile.ndim==3:
            delta=delta[:,None].expand(-1,49,-1)
        result=F.softplus(model(torch.cat((tile,delta),dim=-1)).squeeze(-1))
        return (result,result.sum(1)) if tile.ndim==3 else (None,result)

    for _ in range(20):
        shuffled=rng.permutation(train)
        for start in range(0,len(train),64):
            ids=shuffled[start:start+64]
            optimizer.zero_grad(set_to_none=True)
            tile,total=forward(ids)
            loss=F.smooth_l1_loss(torch.log1p(total),torch.log1p(y[ids]))
            if arm=='box_grid':
                loss=loss+F.poisson_nll_loss(tile,votes[ids],log_input=False)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite count loss')
            loss.backward()
            optimizer.step()
    with torch.inference_mode():
        tile,total=forward(val)
        return total.cpu().numpy(), None if tile is None else tile.cpu().numpy()


def main():
    assert shutil.disk_usage(OUT).free>=11*1024**3 and torch.cuda.is_available()
    sams=import_sams()
    local=sams.load('local056','056_whoi_label_budget')
    pilot=local.pilot
    info=json.loads((SAMS/'audit.json').read_text())
    assert pilot.digest(SAMS/'manifest.csv')==info['manifest_sha256']
    assert pilot.digest(sams.ARCHIVE)==info['archive_sha256']
    rows=pd.read_csv(SAMS/'manifest.csv')
    saved_scores=pd.read_csv(SAMS/'predictions.csv')
    np.testing.assert_array_equal(saved_scores.ROI,rows.ROI)
    cache=OUT/'capture.npz'
    if cache.is_file():
        with np.load(cache,allow_pickle=False) as results:
            data={k:results[k] for k in results.files}
    else:
        data=encode(pilot,rows,sams.ARCHIVE,info)
    assert data['manifest_hash'].item()==info['manifest_sha256']
    np.testing.assert_array_equal(data['ROI'],rows.ROI)
    np.testing.assert_array_equal(data['count_tiles'].sum(1),rows['count'])
    with np.load(SAMS/'features.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['ROI'],rows.ROI)
        np.testing.assert_array_equal(data['dims'],f['image'][:,-2:])
        np.testing.assert_allclose(data['pooled'],f['image'][:,:384],atol=.002,rtol=.002)
    tensor={key:torch.as_tensor(data[key],device='cuda') for key in ('grid','pooled','dims','count_tiles')}
    tensor['dims']=tensor['dims'].float()
    tensor['count_tiles']=tensor['count_tiles'].float()
    result={}
    tile_truth=data['count_tiles']
    all_tiles={k:np.empty_like(tile_truth,dtype=np.float32) for k in ('total_grid','box_grid')}
    for genus,group in rows.groupby('genus'):
        val=group.index.to_numpy(copy=True)
        train=np.flatnonzero(~rows.genus.eq(genus)&~rows.day.isin(group.day))
        assert len(train)>=300 and group.day.nunique()>=10 and len(group)>=100
        assert set(rows.day.iloc[train]).isdisjoint(group.day) and not rows.genus.iloc[train].eq(genus).any()
        actual=group['count'].to_numpy()
        results={}
        for arm in ARMS:
            predictions,spatial=[],[]
            x=tensor['pooled' if arm=='pooled' else 'grid']
            for seed in SEEDS:
                p,v=fit_predict(x,tensor['dims'],tensor['count_tiles'],train,val,arm,seed)
                predictions.append(p)
                if v is not None:
                    spatial.append(v)
                saved_scores.loc[val,f'{arm}_{seed}']=p
            p=np.mean(predictions,axis=0)
            saved_scores.loc[val,arm]=p
            detail=sams.errors(actual,p)
            if spatial:
                a=np.mean(spatial,axis=0)
                np.testing.assert_allclose(a.sum(1),p,atol=1e-5,rtol=1e-5)
                all_tiles[arm][val]=a
                detail['tile_mae']=float(np.abs(a-tile_truth[val]).mean())
                detail['occupied_tile_mae']=float(np.abs(a-tile_truth[val])[tile_truth[val]>0].mean())
            results[arm]=detail
        for comparator in ('pooled','total_grid','image_regression','concept_regression'):
            results[f'box_grid_gain_vs_{comparator}_95']=sams.paired(actual,
                saved_scores.loc[val,'box_grid'].to_numpy(),saved_scores.loc[val,comparator].to_numpy(),group.day)
        result[genus]=results
        print(genus,{k:round(results[k]['mae'],3) for k in ARMS},flush=True)
    saved_scores.to_csv(OUT/'predictions.csv',index=False)
    np.savez(OUT/'tile_predictions.npz',ROI=rows.ROI.to_numpy(dtype=str),truth=tile_truth,**all_tiles)
    source=json.loads((SAMS/'metrics.json').read_text())['mean_mae_by_genus']
    average={k:float(np.mean([g[k]['mae'] for g in result.values()])) for k in ARMS}
    comparison={'pooled':average['pooled']}
    comparison.update({k:source[k] for k in ('image_regression','concept_regression')})
    strongest=min(comparison,key=comparison.get)
    genus_baseline={genus:sams.errors(g['count'].to_numpy(),g[strongest].to_numpy())['mae']
                    for genus,g in saved_scores.groupby('genus')}
    passes=average['box_grid']<=.9*comparison[strongest] and all(
        g['box_grid']['mae']<=genus_baseline[k]+.2 for k,g in result.items()) and np.mean(
        [g['box_grid']['tile_mae']-g['total_grid']['tile_mae'] for g in result.values()])<0
    pilot.write_json(OUT/'metrics.json',{'by_genus':result,'average_mae':average,'strongest_pooled':strongest,
        'pooled_comparison':comparison,'passing':bool(passes),'sams_fit_hash':info['manifest_sha256']})
    print(average,comparison,passes,flush=True)


if __name__=='__main__':
    main()
