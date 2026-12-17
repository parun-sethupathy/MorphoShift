"""Transport the chronological WHOI shape extension to the scored SMHI slice."""

from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
SHAPE = RUNS / '062_whoi_named_geometry'
SMHI = RUNS / '060_smhi_four_group_transfer'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def measure(paths):
    wf = load('workflow048', RUNS / '048_measurement_workflow/run.py')
    values = []
    with zipfile.ZipFile(RUNS/'051_smhi_confirmation/smhi_ifcb_annotated_images.zip') as archive:
        for path in paths:
            try:
                with archive.open(path) as src, Image.open(src) as im:
                    pixels = np.asarray(im)
                feature = wf.RoiFeatures(pixels)
                blob = feature.blobs[0]
                ratios = [blob.area/feature.summed_area, feature.summed_area/pixels.size,
                          blob.min_feret_diameter/blob.max_feret_diameter, blob.convex_perimeter/blob.perimeter]
                if not np.isfinite(ratios).all() or not all(v > 0 for v in ratios):
                    raise ValueError('Invalid shape ratio')
                values.append(ratios)
            except (ValueError, ArithmeticError, IndexError, OSError, TypeError):
                values.append([np.nan]*4)
    return values


def main():
    local = load('local056',RUNS/'056_whoi_label_budget/run.py')
    names = ['largest_blob_fraction','foreground_occupancy','feret_aspect','convex_perimeter_ratio']
    rows = pd.read_csv(SMHI/'manifest.csv',dtype={'day':str})
    info = json.loads((SMHI/'cohort.json').read_text())
    assert local.pilot.digest(SMHI/'manifest.csv') == info['manifest_sha256']
    assert local.pilot.digest(RUNS/'051_smhi_confirmation/smhi_ifcb_annotated_images.zip','md5') == info['archive_md5']
    path = OUT/'shape.csv'
    if path.exists():
        fields = pd.read_csv(path)
        assert fields.ROI.equals(rows.ROI)
    else:
        paths = rows.path.tolist()
        results = []
        with ProcessPoolExecutor(max_workers=4) as pool:
            for part in pool.map(measure,[paths[i:i+128] for i in range(0,len(paths),128)]):
                results.extend(part)
                print(f'SMHI ratios {len(results)}/{len(rows)}',flush=True)
        fields = pd.DataFrame(results,columns=names).assign(ROI=rows.ROI)
        fields.to_csv(path,index=False)
    selected = np.isfinite(fields[names]).all(axis=1)
    assert selected.mean() >= .95 and rows.loc[selected,'label'].nunique() == 4
    with np.load(SMHI/'features.npz',allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['ROI'],rows.ROI)
        test = saved['concept'][selected]
        image_test = saved['image'][selected]
    new_values = fields.loc[selected,names].to_numpy()
    source = pd.read_csv(RUNS/'052_whoi_confirmation/manifest.csv')
    with np.load(RUNS/'056_whoi_label_budget/whoi_concepts.npz',allow_pickle=False) as c, np.load(
            RUNS/'054_transfer_image_control/WHOI_clean_features.npz',allow_pickle=False) as i:
        np.testing.assert_array_equal(c['ROI'],source.ROI)
        np.testing.assert_array_equal(i['ROI'],source.image)
        train,image_train = c['v'],i['features']
    whoi = pd.read_csv(SHAPE/'measurements.csv').set_index('ROI')
    picks = pd.read_csv(RUNS/'061_whoi_chronological/fit_labels.csv')
    truth = rows.loc[selected,'label'].to_numpy()
    days = rows.loc[selected,'day'].to_numpy()
    classes = np.asarray(sorted(picks.label.unique()))
    result = {'concept':[],'expanded':[],'image':[]}
    with threadpool_limits(limits=3):
        for _, pick in picks.groupby('seed'):
            assert pick.label.value_counts().eq(100).all()
            ids = pd.Index(source.ROI).get_indexer(pick.ROI)
            assert (ids>=0).all() and source.label.iloc[ids].tolist()==pick.label.tolist()
            shape = whoi.loc[pick.ROI,names].to_numpy()
            if not np.isfinite(shape).all():
                shape = np.where(np.isfinite(shape).all(axis=1)[:,None],shape,np.nanmedian(shape,axis=0))
            result['concept'].append(local.fit_predict(train[ids],pick.label,test))
            result['expanded'].append(local.fit_predict(np.column_stack((train[ids],shape)),pick.label,np.column_stack((test,new_values))))
            result['image'].append(local.fit_predict(image_train[ids],pick.label,image_test))
    evaluated = np.unique(truth)
    votes = {k:classes[(np.stack(v,axis=1)[:,:,None]==classes).sum(1).argmax(1)] for k,v in result.items()}
    metrics = {'rows':len(truth),'unusable':int((~selected).sum()),
               'scores':{k:f1_score(truth,v,labels=evaluated,average='macro',zero_division=0) for k,v in votes.items()},
               'change_95':local.red.paired(truth,votes['concept'],votes['expanded'],days,evaluated)}
    rows.loc[selected,['ROI','label','day']].assign(**votes).to_csv(OUT/'predictions.csv',index=False)
    local.pilot.write_json(OUT/'metrics.json',metrics)
    print(metrics,flush=True)


if __name__=='__main__':
    main()
