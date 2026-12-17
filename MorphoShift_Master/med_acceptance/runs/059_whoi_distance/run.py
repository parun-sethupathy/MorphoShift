"""Compare source-independent distance-based rejection on fixed WHOI folds."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
WHOI = RUNS/'052_whoi_confirmation'
LOCAL = RUNS/'056_whoi_label_budget'
SCREEN = RUNS/'057_whoi_unknown_groups'


def distance(name, x, y, query):
    scale = StandardScaler().fit(x)
    x, q = scale.transform(x.astype(float)), scale.transform(query.astype(float))
    classes = np.unique(y)
    means = np.stack([x[y==c].mean(0) for c in classes])
    if name == 'knn':
        d = cdist(q, x, 'sqeuclidean')
        return -np.partition(d, 2, axis=1)[:, :3].mean(1)
    if name == 'cosine':
        return -cdist(q, means, 'cosine').min(1)
    residuals = x - means[np.searchsorted(classes, y)]
    cov = LedoitWolf(assume_centered=True).fit(residuals)
    return -cdist(q, means, 'mahalanobis', VI=cov.precision_).min(1)


def summarized(k, u):
    panels = u.groupby('panel').accepted.mean().to_dict()
    scores = {'known_acceptance':float(k.accepted.mean()),
              'known_correct_and_accepted':float((k.accepted & k.correct).mean()),
              'unknown_acceptance':float(u.accepted.mean()),'by_panel':panels,
              'auroc':roc_auc_score(np.r_[np.ones(len(k)),np.zeros(len(u))],np.r_[k.score,u.score])}
    scores['passes'] = bool(scores['known_acceptance']>=.90 and max(panels.values())<=.20)
    return scores


def main():
    known = pd.read_csv(LOCAL/'predictions.csv')
    picks = pd.read_csv(LOCAL/'fit_labels.csv')
    all_rows = pd.read_csv(WHOI/'manifest.csv')
    unknown = pd.read_csv(SCREEN/'concept_unknown.csv').sort_values('ROI').reset_index(drop=True)
    ids = pd.Index(all_rows.ROI).get_indexer(known.ROI)
    assert (ids>=0).all() and known.ROI.is_unique and unknown.ROI.is_unique
    with np.load(LOCAL/'whoi_concepts.npz',allow_pickle=False) as c, np.load(
            RUNS/'054_transfer_image_control/WHOI_clean_features.npz',allow_pickle=False) as i, np.load(
            SCREEN/'unknown_features.npz',allow_pickle=False) as u:
        np.testing.assert_array_equal(c['ROI'],all_rows.ROI)
        np.testing.assert_array_equal(i['ROI'],all_rows.image)
        np.testing.assert_array_equal(u['ROI'],unknown.ROI)
        inputs = {'concept':(c['v'][ids],u['concept']),'image':(i['features'][ids],u['image'])}
    result = {}
    with threadpool_limits(limits=3):
        for arm,(x,z) in inputs.items():
            for method in ('knn','cosine','mahalanobis'):
                known_parts, unknown_parts = [], []
                for fold in range(5):
                    fit = picks.loc[picks.fold.eq(fold)]
                    train = pd.Index(known.ROI).get_indexer(fit.ROI)
                    score, unseen = known.fold.eq(fold), unknown.fold.eq(fold)
                    calibrate = ~score & ~known.day.isin(fit.day)
                    assert (train>=0).all() and len(train)==125
                    assert set(fit.day).isdisjoint(set(known.loc[score,'day'])|set(unknown.loc[unseen,'day']))
                    scores = distance(method,x[train],fit.label.to_numpy(), np.vstack((x[calibrate],x[score],z[unseen])))
                    assert np.isfinite(scores).all()
                    cal, k, u = np.split(scores,[calibrate.sum(),calibrate.sum()+score.sum()])
                    # Store within-fold percentile so scores have the same scale across folds.
                    cal = np.sort(cal)
                    k = np.searchsorted(cal,k,side='right')/len(cal)
                    u = np.searchsorted(cal,u,side='right')/len(cal)
                    threshold = np.floor(.05*(len(cal)-1))/len(cal)
                    known_parts.append(known.loc[score,['ROI','day','label','fold']].assign(
                        score=k, accepted=k>threshold, correct=known.loc[score,f'{arm}_local_25'].eq(known.loc[score,'label'])))
                    unknown_parts.append(unknown.loc[unseen,['ROI','day','panel','classname','fold']].assign(
                        score=u,accepted=u>threshold))
                a,b = pd.concat(known_parts),pd.concat(unknown_parts)
                assert len(a)==2499 and len(b)==674 and a.ROI.is_unique and b.ROI.is_unique
                key = f'{arm}_{method}'
                result[key] = summarized(a,b)
                # A retrospective trade-off bound, never used as an operating threshold.
                boundary = float(np.sort(a.score)[int(np.floor(.10*len(a)))])
                result[key]['unknown_at_empirical_90_known'] = b.assign(
                    accepted=b.score.ge(boundary)).groupby('panel').accepted.mean().to_dict()
                a.to_csv(OUT/f'{key}_known.csv',index=False)
                b.to_csv(OUT/f'{key}_unknown.csv',index=False)
    (OUT/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
