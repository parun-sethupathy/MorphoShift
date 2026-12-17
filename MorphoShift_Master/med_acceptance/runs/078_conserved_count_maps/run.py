"""Hold crop totals fixed while comparing tile allocations."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
PRIOR=OUT.parent/'076_box_supervised_grid_count'


def paired(a,b,days):
    groups,which=np.unique(days,return_inverse=True)
    values=np.bincount(which,weights=a-b)
    group_size=np.bincount(which)
    weights=np.random.default_rng(42).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=2000)
    return np.quantile((weights@values)/(weights@group_size),[.025,.975]).tolist()


def main():
    rows=pd.read_csv(PRIOR/'predictions.csv')
    with np.load(PRIOR/'tile_predictions.npz',allow_pickle=False) as source:
        np.testing.assert_array_equal(source['ROI'],rows.ROI)
        truth=source['truth']
        values={k:source[k].astype(np.float64) for k in ('total_grid','box_grid')}
    totals=rows.pooled.to_numpy()[:,None]
    np.testing.assert_array_equal(truth.sum(1),rows['count'])
    assert (totals>0).all() and all((v>0).all() for v in values.values())
    maps={'uniform':np.broadcast_to(totals/truth.shape[1],truth.shape),
          **{name:(v/v.sum(1,keepdims=True))*totals for name,v in values.items()}}
    for name,v in maps.items():
        np.testing.assert_allclose(v.sum(1),totals[:,0],atol=1e-8)
        delta=np.abs(v-truth)
        occupied=truth>0
        rows[f'{name}_mae']=delta.mean(1)
        rows[f'{name}_occupied_mae']=(delta*occupied).sum(1)/occupied.sum(1)
    keys=[f'{k}_{field}' for k in maps for field in ('mae','occupied_mae')]
    stats={}
    for genus,group in rows.groupby('genus'):
        stats[genus]={'errors':group[keys].mean().to_dict(),
                      'box_gain_vs_total_95': {f:paired(group[f'total_grid_{f}'],group[f'box_grid_{f}'],group.day)
                                               for f in ('mae','occupied_mae')}}
    means=rows[keys].mean().to_dict()
    passes=means['box_grid_occupied_mae']<=.90*means['total_grid_occupied_mae'] and all(
        v['box_gain_vs_total_95']['occupied_mae'][0]>0 for v in stats.values())
    rows[['ROI','genus','day','count','pooled',*keys]].to_csv(OUT/'per_crop.csv',index=False)
    np.savez(OUT/'count_maps.npz',ROI=rows.ROI.to_numpy(dtype=str),truth=truth,**maps)
    result={'by_genus':stats,'mean':means,'passes':bool(passes)}
    (OUT/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(result,flush=True)


if __name__=='__main__':
    main()
