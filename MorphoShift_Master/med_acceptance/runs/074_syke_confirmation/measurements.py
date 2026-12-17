"""Check measurement agreement and the predefined eccentricity edit on SYKE."""

import importlib.util
import json
from pathlib import Path
import zipfile

import joblib
import numpy as np
import pandas as pd
from PIL import Image

from audit import archive_source, digest

OUT = Path(__file__).resolve().parent


def main():
    spec=importlib.util.spec_from_file_location('syke_scoring',OUT/'run.py')
    scorer=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    load=scorer.load
    local=load('local056','056_whoi_label_budget')
    eval_edit=load('eval046','046_redsea_interventions')
    measures=load('measures048','048_measurement_workflow')
    saved=json.loads((OUT/'frozen.json').read_text())
    audit=json.loads((OUT/'audit.json').read_text())
    cfg=json.loads((local.prior/'config.json').read_text())
    assert digest(OUT/'class_heads.joblib')==saved['heads_sha256']
    schema=cfg['schema']
    fields=measures.CONCEPTS
    cols=[schema.index(k) for k in fields]
    target_col=schema.index('Eccentricity')
    rows=pd.read_csv(OUT/'predictions.csv')
    assert rows.ROI.equals(pd.read_csv(OUT/'manifest.csv').ROI)
    with np.load(OUT/'features.npz',allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache['ROI'],rows.ROI)
        estimate=cache['concept']
    source,acquisition=archive_source(json.loads((OUT/'zenodo.json').read_text(encoding='utf-8'))['files'][0])
    assert acquisition==audit['acquisition']
    records=[]
    with zipfile.ZipFile(source) as z:
        for row in rows.itertuples(index=False):
            try:
                with z.open(row.path) as handle, Image.open(handle) as image:
                    pixels=np.asarray(image)
                if pixels.ndim!=2 or pixels.dtype!=np.uint8:
                    raise ValueError('Reference requires native 8-bit grayscale PNG')
                roi=measures.RoiFeatures(pixels)
                blob=roi.blobs[0]
                vector=[blob.area,blob.eccentricity,blob.solidity,roi.num_blobs,blob.minor_axis_length,blob.extent]
                if not np.isfinite(vector).all() or min(vector[j] for j in (0,3,4))<=0:
                    raise ValueError('Invalid measurement')
                if not all(0<=vector[j]<=1 for j in (1,2,5)):
                    raise ValueError('Ratio outside valid range')
                records.append([row.ROI,*vector,''])
            except (ValueError,TypeError,IndexError,ArithmeticError,AttributeError,OSError) as error:
                records.append([row.ROI,*[np.nan]*len(fields),f'{type(error).__name__}: {error}'])
    measured=pd.DataFrame(records,columns=['ROI',*fields,'failure'])
    measured.to_csv(OUT/'measured_geometry.csv',index=False)
    ok=measured.failure.eq('')
    coverage=rows.assign(reference=ok).groupby('label').reference.mean().to_dict()
    detail={'eligible':int(ok.sum()),'total':len(rows),'coverage':coverage,'metrics':{},'edits':{}}
    if not ok.any() or min(coverage.values())<.90:
        local.pilot.write_json(OUT/'measurement_metrics.json',detail)
        return
    reference=measured.loc[ok,fields].to_numpy(copy=True)
    reference[:,measures.LOG]=np.log1p(reference[:,measures.LOG])
    idx, _, train_concepts, _, _, _, _, _, _, names, _=local.pilot.load_inputs()
    assert [names[i] for i in cols]==fields
    roles=pd.read_csv(local.prior/'manifest.csv')
    fit=idx.ROI.isin(roles.loc[roles.role.eq('fit'),'ROI'])
    iqr=np.diff(np.quantile(train_concepts[fit][:,cols],[.25,.75],axis=0),axis=0).ravel()
    assert (iqr>0).all()
    diff=estimate[ok][:,cols]-reference
    detail['metrics']={name:{'mae_iqr':float(np.abs(v).mean()/scale),'bias_iqr':float(v.mean()/scale)}
                       for name,v,scale in zip(fields,diff.T,iqr)}
    edited=estimate[ok].copy()
    edited[:,target_col]=measured.loc[ok,'Eccentricity']
    np.testing.assert_array_equal(np.delete(estimate[ok],target_col,axis=1),np.delete(edited,target_col,axis=1))
    models=joblib.load(OUT/'class_heads.joblib')
    subset=rows.loc[ok,['ROI','day','label','concept_med','concept_mixed']].copy()
    outputs=np.asarray(saved['output_groups'])
    truth,days=subset.label.to_numpy(),subset.day.to_numpy()
    for arm in ('med','mixed'):
        votes=[]
        for seed in range(42,47):
            key=f'concept_{arm}_{seed}'
            head=models[key]
            np.testing.assert_array_equal(head.predict(estimate[ok]),rows.loc[ok,key])
            votes.append(head.predict(edited))
        stacked=np.stack(votes,axis=1)
        new=outputs[(stacked[:,:,None]==outputs).sum(1).argmax(1)]
        old=subset[f'concept_{arm}'].to_numpy()
        subset[f'{arm}_edited']=new
        detail['edits'][arm]=eval_edit.results(truth,old,new,days,np.unique(truth),True)
    subset.to_csv(OUT/'edit_predictions.csv',index=False)
    local.pilot.write_json(OUT/'measurement_metrics.json',detail)
    print(detail,flush=True)


if __name__=='__main__':
    main()
