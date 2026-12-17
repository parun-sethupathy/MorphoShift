"""Determine whether the added count carries a stable gain over direct blobs."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

OUT=Path(__file__).resolve().parent
BASE=OUT.parent/'079_scottish_count_taxonomy'
SAMS=OUT.parent/'075_sams_cell_count'


def main():
    spec=importlib.util.spec_from_file_location('base079',BASE/'run.py')
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    prev=json.loads((BASE/'metrics.json').read_text())
    assert all(old.digest(OUT.parent/name)==h for name,h in prev['source_hashes'].items())
    rows=pd.read_csv(BASE/'predictions.csv')
    with np.load(SAMS/'features.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['ROI'],rows.ROI)
        x=f['concept']
    annotated=rows['count'].to_numpy()
    classes=np.asarray(sorted(rows.genus.unique()))
    with threadpool_limits(limits=3):
        for i,(fit,score) in enumerate(old.split(rows,5)):
            with np.load(BASE/f'fold_{i}.npz',allow_pickle=False) as f:
                np.testing.assert_array_equal(f['ROI'],rows.ROI.iloc[score])
                np.testing.assert_array_equal(f['fit_ROI'],rows.ROI.iloc[fit])
                np.testing.assert_allclose(f['count'],rows.predicted_cells.iloc[score],atol=1e-6)
                train,test=f['fit_count_predictions'],f['count']
            for name,a,b in [('rounded',np.log1p(np.maximum(1,np.rint(train))),np.log1p(np.maximum(1,np.rint(test)))),
                             ('residual',np.log1p(train)-np.log1p(annotated[fit]),
                              np.log1p(test)-np.log1p(annotated[score]))]:
                head=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',max_iter=1000,random_state=42))
                head.fit(np.column_stack((x[fit],a)),rows.genus.iloc[fit])
                assert head.steps[-1][1].n_iter_.max()<1000
                rows.loc[score,name]=head.predict(np.column_stack((x[score],b)))
    assert rows[['rounded','residual']].notna().all().all()
    focus=rows.loc[rows.genus.eq('skeletonema')].groupby('day').size().sort_index().idxmax()
    core=rows.loc[rows['count'].between(2,6)].copy()
    held=rows.loc[rows.day.ne(focus)]
    analyses={'all':(rows,np.ones(len(rows))),
              'date_balanced':(rows,1/(rows.groupby(['genus','day']).ROI.transform('size')*rows.groupby('genus').day.transform('nunique')).to_numpy()),
              'common_count':(core,1/core.groupby(['genus','count']).ROI.transform('size').to_numpy()),
              'without_biggest_skeletonema_day':(held,np.ones(len(held)))}
    summary={}
    keys=('base','direct_blob','measured','predicted','rounded','residual','edit')
    for tag,(r,w) in analyses.items():
        scores={k:f1_score(r.genus,r[k],labels=classes,average='macro',sample_weight=w,zero_division=0) for k in keys}
        summary[tag]={'n':len(r),'days':r.day.nunique(),'scores':scores,
                      'paired_intervals':{f'{b}_vs_{a}':old.paired(r,a,b,classes,w) for a,b in [
                          ('direct_blob','predicted'),('base','predicted'),('base','rounded'),('base','residual')]}}
    for tag in ('all','date_balanced','common_count'):
        assert all(np.isclose(summary[tag]['scores'][k],prev[tag]['scores'][k]['f1'])
                   for k in ('base','direct_blob','measured','predicted','edit'))
    series=[]
    for date in sorted(rows.day.unique()):
        subset=rows.loc[rows.day.ne(date)]
        vals={k:f1_score(subset.genus,subset[k],labels=classes,average='macro',zero_division=0)
              for k in ('base','direct_blob','predicted')}
        series.append({'omitted_day':date,'omitted_crops':int(rows.day.eq(date).sum()),
                       'prediction_minus_base':vals['predicted']-vals['base'],
                       'prediction_minus_blob':vals['predicted']-vals['direct_blob']})
    series=pd.DataFrame(series)
    series.to_csv(OUT/'leave_day_out.csv',index=False)
    rows[['ROI','day','genus','fold','count','predicted_cells',*keys]].to_csv(OUT/'predictions.csv',index=False)
    result={'results':summary,'largest_skeletonema_day':focus,
            'max_day_skeletonema':int((rows.day.eq(focus)&rows.genus.eq('skeletonema')).sum()),
            'omissions':{k:{'positive':int(series[k].gt(0).sum()),'min':float(series[k].min()),'max':float(series[k].max())}
                         for k in ('prediction_minus_base','prediction_minus_blob')}}
    (OUT/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print({k:{'f1':{a:round(v,5) for a,v in d['scores'].items()},'patch':d['paired_intervals']}
           for k,d in summary.items()},flush=True)


if __name__=='__main__':
    main()
