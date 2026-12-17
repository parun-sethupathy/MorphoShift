"""Evaluate visible-cell count with nested acquisition-day cross-fitting."""

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
SAMS = RUNS / '075_sams_cell_count'
GRID = RUNS / '076_box_supervised_grid_count'
ARMS = ('base', 'direct_blob', 'measured', 'predicted', 'measured_only', 'predicted_only', 'image', 'edit')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def split(rows, n):
    for fit, score in StratifiedGroupKFold(n, shuffle=True, random_state=42).split(rows, rows.genus, rows.day):
        a, b = rows.iloc[fit], rows.iloc[score]
        assert a.genus.nunique() == b.genus.nunique() == 4
        assert set(a.day).isdisjoint(b.day)
        yield fit, score


def vote_count(grid, device, fit, score):
    return np.mean([grid.fit_predict(*device, fit, score, 'pooled', s)[0] for s in grid.SEEDS], axis=0)


def fits(grid, device, rows, x, image, blobs, a, b, inner):
    count_train = np.full(len(a), np.nan)
    for fit, score in inner:
        count_train[score] = vote_count(grid, device, a[fit], a[score])
    count_score = vote_count(grid, device, a, b)
    assert np.isfinite(count_train).all() and np.isfinite(count_score).all()
    assert (count_train > 0).all() and (count_score > 0).all()
    true = np.log1p(rows['count'].to_numpy())[:,None]
    estimated_train, estimated_score = np.log1p(count_train[:,None]), np.log1p(count_score[:,None])
    extended = {
        'base': (x[a], x[b]),
        'direct_blob': (np.column_stack((x[a], blobs[a])), np.column_stack((x[b], blobs[b]))),
        'measured': (np.column_stack((x[a], true[a])), np.column_stack((x[b], true[b]))),
        'predicted': (np.column_stack((x[a], estimated_train)), np.column_stack((x[b], estimated_score))),
        'measured_only': (true[a], true[b]),
        'predicted_only': (estimated_train, estimated_score),
        'image': (image[a], image[b]),
    }
    results = {}
    for arm, (train, test) in extended.items():
        head = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight='balanced', max_iter=1000, random_state=42))
        head.fit(train, rows.genus.iloc[a])
        assert head.steps[-1][1].n_iter_.max() < 1000
        results[arm] = head.predict(test).astype(str)
        if arm == 'predicted':
            edited = test.copy()
            edited[:,-1:] = true[b]
            np.testing.assert_array_equal(edited[:,:-1], test[:,:-1])
            results['edit'] = head.predict(edited).astype(str)
    return results, count_score, count_train


def paired(rows, a, b, classes, weights):
    _, index = np.unique(rows.day, return_inverse=True)
    n = index.max()+1
    boot = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=2000)
    by_class = rows.genus.to_numpy()[:,None] == classes

    def totals(active):
        return np.column_stack([np.bincount(index, weights=weights*group, minlength=n) for group in active.T])

    truth = boot @ totals(by_class)
    def f1(arm):
        p = rows[arm].to_numpy()[:,None] == classes
        num = 2*(boot @ totals(p & by_class))
        den = boot @ totals(p) + truth
        return np.divide(num,den,out=np.zeros_like(num),where=den>0).mean(1)

    return np.quantile(f1(b)-f1(a), [.025,.975]).tolist()


def summarize(rows):
    wide = rows.loc[rows.day.map(rows.groupby('day').genus.nunique()).ge(2)]
    common = rows.loc[rows['count'].between(2,6)].copy()
    assert common.groupby(['genus','count']).size().size == 20
    frames = {'all': (rows, np.ones(len(rows))), 'date_balanced': (rows, 1/(
        rows.groupby(['genus','day']).ROI.transform('size') * rows.groupby('genus').day.transform('nunique')).to_numpy()),
        'common_count': (common, 1/common.groupby(['genus','count']).ROI.transform('size').to_numpy()),
        'multi_genus_dates': (wide, np.ones(len(wide)))}
    classes = np.asarray(sorted(rows.genus.unique()))
    results = {}
    for tag, (frame, weight) in frames.items():
        assert set(frame.genus) == set(classes)
        scores = {arm: {'f1': f1_score(frame.genus, frame[arm], labels=classes, average='macro', sample_weight=weight, zero_division=0),
            'recall': dict(zip(classes, recall_score(frame.genus, frame[arm], labels=classes, average=None, sample_weight=weight, zero_division=0)))}
                  for arm in ARMS}
        results[tag] = {'rows':len(frame), 'dates':frame.day.nunique(), 'scores':scores,
            'intervals':{arm:paired(frame, 'predicted' if arm=='edit' else 'base', arm, classes, weight)
                         for arm in ('direct_blob','measured','predicted','edit')}}
    support = rows.groupby(['genus','instrument']).agg(crops=('ROI','size'),dates=('day','nunique'))
    support.to_csv(OUT/'device_support.csv')
    changed = rows.assign(fixed=rows.predicted.ne(rows.genus)&rows.edit.eq(rows.genus),
                          broken=rows.predicted.eq(rows.genus)&rows.edit.ne(rows.genus))
    results['intervention'] = changed.groupby('genus')[['fixed','broken']].sum().to_dict(orient='index')
    mae = (rows.predicted_cells-rows['count']).abs()
    results['count_mae'] = {'all':float(mae.mean()),'genus':rows.assign(mae=mae).groupby('genus').mae.mean().to_dict()}
    gain = {tag: results[tag]['scores']['predicted']['f1']-results[tag]['scores']['base']['f1'] for tag in frames}
    results['gain'] = gain
    results['passing'] = bool(gain['all']>=.02 and results['all']['intervals']['predicted'][0]>0 and
                            min(gain['date_balanced'],gain['common_count'])>=-.01)
    return results


def main():
    assert torch.cuda.is_available() and shutil.disk_usage(OUT).free >= 10*1024**3
    spec = importlib.util.spec_from_file_location('grid076', GRID/'run.py')
    grid = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(grid)
    rows = pd.read_csv(SAMS/'manifest.csv')
    hashes = {p.relative_to(RUNS).as_posix():digest(p) for p in
              (SAMS/'manifest.csv', SAMS/'features.npz', GRID/'capture.npz', GRID/'run.py', Path(__file__), OUT/'DESIGN.md')}
    manifest_hash = hashes['075_sams_cell_count/manifest.csv']
    assert json.loads((SAMS/'audit.json').read_text())['manifest_sha256'] == manifest_hash
    assert len(rows)==4000 and rows.ROI.is_unique and rows.pixel_hash.is_unique
    with np.load(SAMS/'features.npz',allow_pickle=False) as f, np.load(GRID/'capture.npz',allow_pickle=False) as c:
        for cache, key in ((f,'input_hash'),(c,'manifest_hash')):
            np.testing.assert_array_equal(cache['ROI'], rows.ROI)
            assert cache[key].item()==manifest_hash
        x,image,blobs = f['concept'],f['image'],f['blob']
        np.testing.assert_allclose(c['pooled'], image[:,:384], atol=.002, rtol=.002)
        np.testing.assert_array_equal(c['dims'], image[:,384:])
        np.testing.assert_array_equal(c['count_tiles'].sum(1), rows['count'])
        device = tuple(torch.tensor(c[k].copy(), dtype=dtype, device='cuda') for k,dtype in
                       [('pooled',torch.float16),('dims',torch.float32),('count_tiles',torch.float32)])
    assert x.shape==(len(rows),23) and all(np.isfinite(v).all() for v in (x,image,blobs)) and (blobs>=0).all()
    blobs = np.log1p(blobs)
    signature = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    roles, results = [], []
    with threadpool_limits(limits=3):
        for fold,(a,b) in enumerate(split(rows,5)):
            inner = list(split(rows.iloc[a],3))
            assert np.array_equal(np.sort(np.concatenate([c for _,c in inner])), np.arange(len(a)))
            block = rows[['ROI','day']].assign(outer_fold=fold, outer_role='score', inner_score_fold=-1)
            block.loc[a,'outer_role'] = 'fit'
            for j,(_,c) in enumerate(inner):
                block.loc[a[c],'inner_score_fold'] = j
            assert block.loc[a,'inner_score_fold'].ge(0).all()
            roles.append(block)
            path = OUT/f'fold_{fold}.npz'
            if not path.exists():
                heads,count,count_fit = fits(grid, device, rows, x, image, blobs, a, b, inner)
                with path.with_suffix('.tmp').open('wb') as stream:
                    np.savez(stream, ROI=rows.ROI.iloc[b].to_numpy(dtype=str), fit_ROI=rows.ROI.iloc[a].to_numpy(dtype=str),
                             signature=np.asarray(signature), count=count, fit_count_predictions=count_fit, **heads)
                path.with_suffix('.tmp').replace(path)
            with np.load(path,allow_pickle=False) as f:
                assert f['signature'].item()==signature
                np.testing.assert_array_equal(f['ROI'], rows.ROI.iloc[b])
                np.testing.assert_array_equal(f['fit_ROI'], rows.ROI.iloc[a])
                results.append(rows.iloc[b][['ROI','day','genus','instrument','count']].assign(
                    fold=fold, predicted_cells=f['count'], **{k:f[k] for k in ARMS}))
            print(f'Finished fold {fold}', flush=True)
    pred = pd.concat(results).sort_index()
    np.testing.assert_array_equal(pred.ROI,rows.ROI)
    pred.to_csv(OUT/'predictions.csv',index=False)
    pd.concat(roles).to_csv(OUT/'nested_folds.csv',index=False)
    stats = summarize(pred)
    stats['source_hashes'] = hashes
    (OUT/'metrics.json').write_text(json.dumps(stats,indent=2,allow_nan=False),encoding='utf-8')
    print({k:v for k,v in stats.items() if k in ('passing','gain','intervention','count_mae')},flush=True)


if __name__ == '__main__':
    main()
