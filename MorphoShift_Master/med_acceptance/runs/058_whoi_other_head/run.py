"""Evaluate a separate other outcome on unseen publisher folders."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
WHOI = RUNS/'052_whoi_confirmation'
LOCAL = RUNS/'056_whoi_label_budget'
SCREEN = RUNS/'057_whoi_unknown_groups'
spec = importlib.util.spec_from_file_location('local056',LOCAL/'run.py')
local = importlib.util.module_from_spec(spec)
spec.loader.exec_module(local)
OTHER = '__other__'


def main():
    known = pd.read_csv(LOCAL/'predictions.csv')
    picked = pd.read_csv(LOCAL/'fit_labels.csv')
    all_rois = pd.read_csv(WHOI/'manifest.csv')
    unknown = pd.read_csv(SCREEN/'concept_unknown.csv').sort_values('ROI').reset_index(drop=True)
    assert known.ROI.is_unique and unknown.ROI.is_unique and set(known.ROI).isdisjoint(unknown.ROI)
    ids = pd.Index(all_rois.ROI).get_indexer(known.ROI)
    assert (ids>=0).all()
    with np.load(LOCAL/'whoi_concepts.npz',allow_pickle=False) as c, np.load(
            RUNS/'054_transfer_image_control/WHOI_clean_features.npz',allow_pickle=False) as i, np.load(
            SCREEN/'unknown_features.npz',allow_pickle=False) as u:
        np.testing.assert_array_equal(c['ROI'],all_rois.ROI)
        np.testing.assert_array_equal(i['ROI'],all_rois.image)
        np.testing.assert_array_equal(u['ROI'],unknown.ROI)
        features = {'concept':(c['v'][ids],u['concept']),'image':(i['features'][ids],u['image'])}
    k_records, u_records, fit_records = [],[],[]
    with threadpool_limits(limits=3):
        for fold in range(5):
            train = picked.loc[picked.fold.eq(fold)]
            a = pd.Index(known.ROI).get_indexer(train.ROI)
            k = known.fold.eq(fold)
            u = unknown.fold.eq(fold)
            scoring_days = set(known.loc[k,'day']) | set(unknown.loc[u,'day'])
            assert (a>=0).all() and len(train)==125 and set(train.day).isdisjoint(scoring_days)
            pool = unknown.loc[~unknown.day.isin(scoring_days)].copy()
            pool['hash'] = pool.ROI.map(lambda r:hashlib.sha256(f'42:{fold}:{r}'.encode()).hexdigest())
            for folder in sorted(unknown.classname.unique()):
                b = (pool.loc[pool.classname.ne(folder)].sort_values('hash')
                     .drop_duplicates(['classname','day']).groupby('classname').head(10))
                assert len(b)>0 and b.classname.ne(folder).all() and set(b.day).isdisjoint(scoring_days)
                fit_records.append(b[['ROI','day','classname']].assign(fold=fold,excluded_folder=folder))
                score_other = u & unknown.classname.eq(folder)
                k_rows = known.loc[k,['ROI','day','label']].copy()
                u_rows = unknown.loc[score_other,['ROI','day','classname','panel']].copy()
                k_rows['excluded_folder'] = folder
                labels = np.r_[train.label.to_numpy(),np.repeat(OTHER,len(b))]
                for arm,(x,z) in features.items():
                    target = np.vstack((x[k],z[score_other]))
                    predicted = local.fit_predict(np.vstack((x[a],z[b.index])),labels,target)
                    k_rows[arm] = predicted[:len(k_rows)]
                    u_rows[arm] = predicted[len(k_rows):]
                k_records.append(k_rows)
                u_records.append(u_rows)
    known_scores, other_scores = pd.concat(k_records),pd.concat(u_records)
    assert other_scores.ROI.is_unique and len(other_scores)==len(unknown)
    assert known_scores.groupby('ROI').size().eq(unknown.classname.nunique()).all()
    old = json.loads((SCREEN/'metrics.json').read_text())['models']
    results = {}
    for arm in features:
        rate = float(known_scores[arm].ne(OTHER).mean())
        correct = float(known_scores[arm].eq(known_scores.label).mean())
        rates = other_scores.assign(accepted=other_scores[arm].ne(OTHER)).groupby('panel').accepted.mean().to_dict()
        results[arm] = {'known_acceptance':rate,'known_correct_and_accepted':correct,'by_panel':rates,
           'unknown_acceptance':float(other_scores[arm].ne(OTHER).mean()),
           'passes':bool(rate>=.90 and max(rates.values())<=.20 and correct>=old[arm]['known_correct_and_accepted']-.03)}
    known_scores.to_csv(OUT/'known_predictions.csv',index=False)
    other_scores.to_csv(OUT/'unknown_predictions.csv',index=False)
    pd.concat(fit_records).to_csv(OUT/'other_fit_labels.csv',index=False)
    local.pilot.write_json(OUT/'metrics.json',results)
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
