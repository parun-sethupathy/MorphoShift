"""Add named segmentation measurements to the chronological WHOI comparison."""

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
WHOI = RUNS / '052_whoi_confirmation'
CHRONO = RUNS / '061_whoi_chronological'
LOCAL = RUNS / '056_whoi_label_budget'
ADDED = ['largest_blob_fraction', 'foreground_occupancy', 'feret_aspect', 'convex_perimeter_ratio']


def load(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def measure(rois):
    workflow = load('workflow048',RUNS/'048_measurement_workflow/run.py')
    records = []
    with zipfile.ZipFile(WHOI/'selected_pngs.zip') as archive:
        for roi in rois:
            failure = ''
            try:
                with archive.open(roi+'.png') as stream, Image.open(stream) as image:
                    pixels = np.asarray(image)
                item = workflow.RoiFeatures(pixels)
                if not item.num_blobs:
                    raise ValueError('No segmented particle')
                b = item.blobs[0]
                v = np.array([b.area/item.summed_area, item.summed_area/pixels.size,
                              b.min_feret_diameter/b.max_feret_diameter, b.convex_perimeter/b.perimeter])
                if not np.isfinite(v).all() or (v<=0).any():
                    raise ValueError('Invalid shape ratio')
            except (ValueError, ArithmeticError, OSError, IndexError, TypeError) as error:
                v, failure = [np.nan]*4, str(error)
            records.append((roi,*v,failure))
    return records


def prepare(ids):
    batches = [ids[i:i+128] for i in range(0,len(ids),128)]
    paths = [OUT/f'measurement_batch_{i:03d}.csv' for i in range(len(batches))]
    with ProcessPoolExecutor(max_workers=4) as pool:
        computed = iter(pool.map(measure,[b for b,p in zip(batches,paths) if not p.is_file()]))
        pieces = []
        for b,p in zip(batches,paths):
            if p.is_file():
                data = pd.read_csv(p)
            else:
                data = pd.DataFrame(next(computed),columns=['ROI',*ADDED,'failure'])
                tmp = p.with_suffix('.tmp')
                data.to_csv(tmp,index=False)
                tmp.replace(p)
            assert data.ROI.tolist()==b
            pieces.append(data)
            print('WHOI measurements',sum(len(x) for x in pieces),'/',len(ids),flush=True)
    return pd.concat(pieces,ignore_index=True)


def main():
    prior = load('local056',LOCAL/'run.py')
    assert prior.pilot.digest(WHOI/'selected_pngs.zip')==json.loads((WHOI/'cohort.json').read_text())['image_sha256']
    score = pd.read_csv(CHRONO/'predictions.csv')
    fit = pd.read_csv(CHRONO/'fit_labels.csv')
    assert fit.day.max()<score.day.min() and set(fit.ROI).isdisjoint(score.ROI)
    names = sorted(set(fit.ROI)|set(score.ROI))
    measurements = prepare(names)
    measurements.to_csv(OUT/'measurements.csv',index=False)
    measurements = measurements.set_index('ROI')
    raw = pd.read_csv(WHOI/'measurements.csv').set_index('ROI')
    base = raw.loc[names,list(prior.red.CONCEPTS)].copy()
    assert np.isfinite(base).all().all()
    for key in prior.red.LOG:
        base[key] = np.log1p(base[key])
    known_values = measurements[ADDED].to_numpy(dtype=float)
    valid = np.isfinite(known_values).all(axis=1)
    valid_ids = set(measurements.index[valid])
    scored = score.loc[score.ROI.isin(valid_ids)].copy()
    assert len(scored)>=.95*len(score)
    manifest = pd.read_csv(WHOI/'manifest.csv')
    ids = pd.Index(manifest.ROI).get_indexer(names)
    assert (ids>=0).all()
    with np.load(LOCAL/'whoi_concepts.npz',allow_pickle=False) as c, np.load(
            RUNS/'054_transfer_image_control/WHOI_clean_features.npz',allow_pickle=False) as i:
        np.testing.assert_array_equal(c['ROI'],manifest.ROI)
        np.testing.assert_array_equal(i['ROI'],manifest.image)
        vectors = {'measured': base.to_numpy(), 'concept': c['v'][ids], 'image': i['features'][ids]}
    all_names = pd.Index(names)
    b = all_names.get_indexer(scored.ROI)
    truth, days = scored.label.to_numpy(),scored.day.to_numpy()
    classes = np.unique(truth)
    result = {'rows':len(scored),'removed_score_rows':len(score)-len(scored),'added_names':ADDED,'arms':{}}
    predictions = {}
    with threadpool_limits(limits=3):
        for seed, pick in fit.groupby('seed'):
            a = all_names.get_indexer(pick.ROI)
            assert (a>=0).all() and pick.label.value_counts().eq(100).all()
            fill = np.nanmedian(known_values[a][valid[a]],axis=0)
            branch = np.where(valid[:,None], known_values, fill)
            recipes = {**vectors, 'measured_plus':np.column_stack((vectors['measured'],branch)),
                       'concept_plus':np.column_stack((vectors['concept'],branch))}
            result.setdefault('imputed_train_by_seed',{})[str(seed)] = int((~valid[a]).sum())
            for arm, x in recipes.items():
                y = prior.fit_predict(x[a],pick.label,x[b])
                if arm in ('concept','image'):
                    np.testing.assert_array_equal(y,scored[f'{arm}_100_{seed}'])
                predictions.setdefault(arm,[]).append(y)
        votes = {}
        for arm, pred in predictions.items():
            stacked = np.stack(pred,axis=1)
            vote = classes[(stacked[:,:,None]==classes[None,None,:]).sum(1).argmax(1)]
            votes[arm] = vote
            result['arms'][arm] = {'vote':prior.pilot.metrics(truth,vote,classes),
                                   'seed_f1':[f1_score(truth,p,labels=classes,average='macro') for p in pred]}
        for name in ('measured','concept'):
            result['arms'][name+'_plus']['plus_gain_95'] = prior.red.paired(
                truth,votes[name],votes[name+'_plus'],days,classes)
    scored[['ROI','label','day']].assign(**votes).to_csv(OUT/'predictions.csv',index=False)
    prior.pilot.write_json(OUT/'metrics.json',result)
    print({k:(v['vote']['macro_f1'],v.get('plus_gain_95')) for k,v in result['arms'].items()},flush=True)


if __name__=='__main__':
    main()
