"""Compare concept-error routing with equal-budget controls and live dense inference."""

import io
import time
import zipfile

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import torch
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate import SEEDS, load_cache, manifest, metrics, paired_interval
from extract import HERE, SOURCE, encode, encoder, write_json
from grid_measurements import COORDINATES, CORE, PARENTS, Grid, canvas_for
from grid_models import classify, merge_tiles, project


def geometry(image):
    canvas, (y0, x0, y1, x1), background = canvas_for(image)
    areas = np.zeros((4, 4), dtype=int)
    contrast = np.zeros(4)
    for p, (py, px) in enumerate(PARENTS):
        patch = canvas[max(py,y0):min(py+2*CORE,y1), max(px,x0):min(px+2*CORE,x1)]
        contrast[p] = patch.std() / 255 if patch.size else 0
        for c, (y,x) in enumerate(COORDINATES[p]):
            areas[p,c] = max(0,min(y+CORE,y1)-max(y,y0)) * max(0,min(x+CORE,x1)-max(x,x0))
    return Grid(canvas, None, background, areas, None, contrast)


def pick(scores, valid):
    selected = np.zeros(valid.shape, dtype=bool)
    for row in range(len(scores)):
        options = np.flatnonzero(valid[row])
        selected[row, options[np.argsort(-scores[row, options], kind='stable')[:2]]] = True
    return selected


def restore(name):
    state = torch.load(HERE / name, weights_only=False, map_location='cpu')
    network = (torch.nn.Sequential(torch.nn.Linear(768,128), torch.nn.GELU(), torch.nn.Linear(128,3), torch.nn.Sigmoid())
               if name.startswith('crop') else torch.nn.Linear(768,16))
    network.load_state_dict(state['network'])
    state['network'] = network.eval().cuda()
    return state


def live_vector(payload, net, whole_head, crop_head, router, dense):
    with Image.open(io.BytesIO(payload)) as image:
        layout = geometry(image)
    whole, batch = encode(net, [layout.canvas], 8)
    global_vector = project(whole_head, whole, 'cuda')
    parent_area = layout.areas.sum(axis=1)
    valid = parent_area > 0
    parents = np.zeros((4,3))
    crop_image = lambda p, c: np.asarray(layout.crop(p, c).resize((224,224), Image.Resampling.BICUBIC))
    if dense:
        chosen = valid
    else:
        embedded, batch = encode(net, [crop_image(p,None) for p in np.flatnonzero(valid)], batch)
        parents[valid] = project(crop_head, embedded, 'cuda')
        predictors = np.column_stack((parents, layout.contrast))
        chosen = pick(router.predict(predictors)[None], valid[None])[0]
    cells = [(p,c) for p in np.flatnonzero(chosen) for c in np.flatnonzero(layout.areas[p])]
    embedded, _ = encode(net, [crop_image(p,c) for p,c in cells], batch)
    children = np.zeros((4,4,3))
    children[tuple(np.asarray(cells).T)] = project(crop_head, embedded, 'cuda')
    parents[chosen] = merge_tiles(children[chosen], layout.areas[chosen])
    return np.column_stack((global_vector, merge_tiles(parents[None], parent_area[None])))


def timing(rows, router, head, cached):
    net = encoder()
    whole_head, crop_head = restore('linear16_seed42.pt'), restore('crop_seed42.pt')
    durations = {'dense': [], 'adaptive': []}
    first = {}
    with zipfile.ZipFile(SOURCE) as archive:
        for k, row in enumerate(rows.itertuples()):
            payload = archive.read(row.archive_path)
            for name in (('dense','adaptive') if k % 2 else ('adaptive','dense')):
                torch.cuda.synchronize()
                start = time.perf_counter()
                vector = live_vector(payload, net, whole_head, crop_head, router, name == 'dense')
                classify(head, vector)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter() - start) * 1000
                if k == 0:
                    first[name] = float(np.max(np.abs(vector[0] - cached[name][row.Index])))
                if k >= 10:
                    durations[name].append(elapsed)
    result = {k: {'p50_ms': float(np.median(v)), 'p95_ms': float(np.quantile(v,.95))} for k,v in durations.items()}
    result['max_abs_cached_vs_live_first_image'] = first
    result['n'] = len(rows) - 10
    return result


def main():
    frame = manifest()
    cache = load_cache('clean', frame.ROI)
    areas, targets = cache['areas'], cache['targets']
    va = frame.role.eq('source_valid').to_numpy()
    dv = frame.role.eq('development').to_numpy()
    train = frame.role.eq('source_train').to_numpy()
    valid = areas[:,:,0] > 0
    contrast = np.zeros((len(frame),4))
    with zipfile.ZipFile(SOURCE) as archive:
        for k in np.flatnonzero(va | dv):
            with archive.open(frame.archive_path.iloc[k]) as handle, Image.open(handle) as image:
                layout = geometry(image)
            np.testing.assert_array_equal(layout.areas, areas[k,:,1:])
            contrast[k] = layout.contrast
    head = joblib.load(HERE / 'matched_ebm.joblib')
    classes = sorted(frame.loc[train,'class'].unique())
    y = frame.loc[dv,'class'].to_numpy()
    all_rows = []
    result = {'seeds': {}}
    for seed in SEEDS:
        with np.load(HERE / f'concepts_seed{seed}.npz') as file:
            assert file['ROI'].tolist() == frame.ROI.tolist()
            whole = file['dense'][:,:16]
            measured = file['measured']
            local = file['local']
        iqr = np.quantile(measured[train,16:], .75,axis=0) - np.quantile(measured[train,16:], .25,axis=0)
        coarse = local[:,:,0]
        fine = np.zeros_like(coarse)
        fine[valid] = merge_tiles(local[:,:,1:][valid], areas[:,:,1:][valid])
        gold = targets[:,:,0]
        improvement = (np.abs(coarse - gold) - np.abs(fine - gold)).mean(axis=2)
        features = np.concatenate((coarse, contrast[...,None]),axis=2)
        router = make_pipeline(StandardScaler(), Ridge(alpha=1)).fit(features[va][valid[va]],
                                                                      improvement[va][valid[va]])
        joblib.dump(router, HERE / f'router_seed{seed}.joblib')
        eligible = valid[va | dv]
        scores = router.predict(features[va | dv].reshape(-1,4)).reshape(-1,4)
        selected = {'dense': eligible, 'adaptive': pick(scores, eligible),
                    'contrast': pick(contrast[va | dv], eligible),
                    'random': pick(np.random.default_rng(seed).random(eligible.shape), eligible)}
        subset_dev = dv[va | dv]
        result['seeds'][seed] = {}
        predictions = frame.loc[dv, ['ROI','day_group','class']].assign(seed=seed)
        vectors = {}
        for name, mask in selected.items():
            local_merge = merge_tiles(np.where(mask[...,None], fine[va | dv], coarse[va | dv]), areas[va | dv,:,0])
            vec = np.column_stack((whole[va | dv], local_merge))
            dev_vec = vec[subset_dev]
            pred = classify(head, dev_vec)
            predictions[name] = pred
            error = np.abs(dev_vec[:,16:] - measured[dv,16:]) / iqr
            result['seeds'][seed][name] = {**metrics(y, pred, classes), 'local_nmae': float(error.mean()),
                                          'mean_fine_views': float((mask[subset_dev,:,None] & (areas[dv,:,1:] > 0)).sum((1,2)).mean())}
            vector_full = np.zeros((len(frame), 19))
            vector_full[va | dv] = vec
            vectors[name] = vector_full
        all_rows.append(predictions)
        print(seed, {k: (round(v['macro_f1'],4),round(v['local_nmae'],4)) for k,v in result['seeds'][seed].items()}, flush=True)
        if seed == 42:
            timings = timing(frame.loc[va].sample(n=130, random_state=42), router, head, vectors)
            write_json(HERE / 'router_timings.json', timings)
            print('latency', timings, flush=True)
    table = pd.concat(all_rows)
    table.to_csv(HERE / 'router_predictions.csv', index=False)
    means = {name:{metric:float(np.mean([v[name][metric] for v in result['seeds'].values()]))
                   for metric in ('macro_f1','local_nmae','mean_fine_views')} for name in selected}
    a,d = means['adaptive'],means['dense']
    gates = {'latency': timings['adaptive']['p50_ms'] <= .8 * timings['dense']['p50_ms'],
             'dense_f1': a['macro_f1'] >= d['macro_f1'] - .01,
             'dense_local_error': a['local_nmae'] <= 1.05 * d['local_nmae'],
             'equal_budget_error': a['local_nmae'] < min(means['contrast']['local_nmae'],means['random']['local_nmae'])}
    result.update(means=means, gates=gates, paired_adaptive_minus_dense_95=paired_interval(table,'adaptive','dense',classes),
                  passed=all(gates.values()), reserved_test_evaluated=False, da_flowcam_evaluated=False)
    write_json(HERE / 'router_metrics.json', result)


if __name__ == '__main__':
    main()
