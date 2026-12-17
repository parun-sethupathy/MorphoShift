"""Measure the value of small local label budgets on distinct WHOI dates."""

import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
WHOI = RUNS / '052_whoi_confirmation'
spec = importlib.util.spec_from_file_location('external045', RUNS / '045_external_redsea/run.py')
red = importlib.util.module_from_spec(spec)
spec.loader.exec_module(red)
pilot, prior = red.pilot, red.PRIOR
GROUPS = sorted(set(red.LABELS.values()))
BUDGETS = (10, 25)


def read_vectors(rows, embeddings, config, models, head):
    path = OUT / 'whoi_concepts.npz'
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data['ROI'], rows.ROI)
            return data['v']
    archive_path = WHOI / 'selected_pngs.zip'
    assert pilot.digest(archive_path) == json.loads((WHOI/'cohort.json').read_text())['image_sha256']
    blur = ImageFilter.GaussianBlur(.6)
    direct = []
    with zipfile.ZipFile(archive_path) as z:
        for j, path_in_zip in enumerate(rows.path, 1):
            with z.open(path_in_zip) as f, Image.open(f) as raw:
                image = raw.convert('L')
            local = image.filter(blur) if pilot.noise_estimate(image)>config['noise_threshold'] else image
            direct.append(np.r_[pilot.measure(local).image_values, pilot.symmetry(image)])
            if j % 1024 == 0:
                print(f'WHOI direct measurements {j}/{len(rows)}', flush=True)
    result = pilot.forecast(models, embeddings, np.asarray(direct))
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f, ROI=rows.ROI.to_numpy(dtype=str), v=result)
    tmp.replace(path)
    return result


def fit_predict(train, y, test):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight='balanced',
                                                               max_iter=1000, random_state=42))
    model.fit(train,y)
    assert model.steps[-1][1].n_iter_.max() < 1000
    return model.predict(test)


def main():
    config = json.loads((prior/'config.json').read_text())
    assert pilot.digest(prior/'manifest.csv') == config['manifest_sha256']
    frozen_record = json.loads((WHOI/'metrics.json').read_text())['frozen_sha256']
    for file, expected in frozen_record.items():
        assert pilot.digest(prior/file) == expected
    rows = pd.read_csv(WHOI/'manifest.csv')
    ref = pd.read_csv(WHOI/'measurements.csv')
    old = pd.read_csv(WHOI/'clean_predictions.csv')
    pd.testing.assert_frame_equal(rows[['ROI','label','day']],old[['ROI','label','day']])
    assert rows.ROI.equals(ref.ROI) and rows.ROI.is_unique
    with np.load(RUNS/'054_transfer_image_control/WHOI_clean_features.npz',allow_pickle=False) as data:
        np.testing.assert_array_equal(data['ROI'], rows.image)
        embeddings = data['features']
    head = joblib.load(prior/'matched_ebm.joblib')
    assert list(head.feature_names_in_) == config['schema']
    models = [red.restore(prior/f'noise_seed{s}.pt',386,16) for s in pilot.SEEDS]
    vector = read_vectors(rows, embeddings, config, models, head)
    np.testing.assert_array_equal(red.predict(head,vector),old.noise)
    p = head.predict_proba(vector)
    classes = head.classes_
    p[:,classes=='Chaetoceros_spp'] += p[:,classes==red.SPECIFIC]
    mask = np.isin(classes,GROUPS)
    restricted = classes[mask][p[:,mask].argmax(axis=1)]
    reference = ref[list(red.CONCEPTS)].to_numpy(dtype=float,copy=True)
    valid = np.isfinite(reference).all(axis=1)
    for j, name in enumerate(red.CONCEPTS):
        if name in red.LOG:
            reference[:,j] = np.log1p(reference[:,j])
    rows = rows.loc[valid].reset_index(drop=True)
    target = {'concept':vector[valid], 'image':embeddings[valid], 'measured':reference[valid]}
    truth, days = rows.label.to_numpy(), rows.day.to_numpy()
    idx, x, y, _, _, _, _, _, _, names, _ = pilot.load_inputs()
    manifest = pd.read_csv(prior/'manifest.csv')
    fit = idx.ROI.isin(manifest.loc[manifest.role.eq('fit'),'ROI']).to_numpy()
    assert fit.sum() == 16852
    med_labels = idx['class'].replace({red.SPECIFIC:'Chaetoceros_spp'}).to_numpy()
    fit = fit & np.isin(med_labels,GROUPS)
    with np.load(RUNS/'026_concept_capacity/symmetry_cues.npz',allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['ROI'],idx.ROI)
        med_direct = np.column_stack((y[fit,16:],saved['cues'][fit]))
    med = {'concept':pilot.forecast(models,x[fit],med_direct),
           'image':x[fit],'measured':y[fit][:,[names.index(k) for k in red.CONCEPTS]]}
    frame = rows[['ROI','label','day']].assign(frozen_open=old.noise.to_numpy()[valid],frozen_five=restricted[valid])
    for name in target:
        frame[f'{name}_local_10'] = ''
        frame[f'{name}_local_25'] = ''
    fold_id = np.full(len(rows),-1)
    picks = []
    folds = StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42).split(rows,truth,days)
    with threadpool_limits(limits=3):
        for name in target:
            frame[f'{name}_med'] = fit_predict(med[name],med_labels[fit],target[name])
        for fold, (train, score) in enumerate(folds):
            assert set(days[train]).isdisjoint(days[score]) and set(truth[score])==set(GROUPS)
            assert np.all(fold_id[score]==-1)
            fold_id[score]=fold
            available = rows.iloc[train].copy()
            available['order'] = available.ROI.map(lambda roi:hashlib.sha256(f'42:{fold}:{roi}'.encode()).hexdigest())
            sample = available.sort_values('order').drop_duplicates(['label','day']).groupby('label').head(max(BUDGETS))
            assert sample.label.value_counts().eq(max(BUDGETS)).all()
            picks.append(sample[['ROI','label','day']].assign(fold=fold,rank=sample.groupby('label').cumcount()+1))
            for budget in BUDGETS:
                a = sample.groupby('label').head(budget).index
                for name, values in target.items():
                    frame.loc[score,f'{name}_local_{budget}'] = fit_predict(values[a],truth[a],values[score])
    assert (fold_id>=0).all()
    frame.insert(3,'fold',fold_id)
    frame.to_csv(OUT/'predictions.csv',index=False)
    pd.concat(picks,ignore_index=True).to_csv(OUT/'fit_labels.csv',index=False)
    result = {}
    for name in frame.columns[4:]:
        prediction = frame[name].to_numpy()
        assert np.isin(prediction,GROUPS).all() or name == 'frozen_open'
        stats = pilot.metrics(truth,prediction,GROUPS)
        stats['vs_frozen_five_95'] = red.paired(truth,restricted[valid],prediction,days,np.array(GROUPS))
        if '_local_' in name:
            source = frame[name.split('_')[0]+'_med'].to_numpy()
            stats['vs_matched_source_95'] = red.paired(truth,source,prediction,days,np.array(GROUPS))
        result[name] = stats
    pilot.write_json(OUT/'metrics.json',{'rows':len(rows),'med_fit_rows':int(fit.sum()),'models':result,
        'run_sha256':pilot.digest(Path(__file__)), 'reserved_test_evaluated':False,'da_flowcam_evaluated':False})
    print({k:round(v['macro_f1'],4) for k,v in result.items()},flush=True)


if __name__=='__main__':
    main()
