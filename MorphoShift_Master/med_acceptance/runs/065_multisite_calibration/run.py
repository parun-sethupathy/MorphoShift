"""Compare equal-budget Med-only, WHOI-only and mixed calibration."""

import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.metrics import f1_score, recall_score
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
ARMS = ('med', 'whoi', 'mixed')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, RUNS / path / 'run.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def take_med(rows, seed):
    rows = rows.assign(order=rows.ROI.map(lambda roi: hashlib.sha256(f'{seed}:{roi}'.encode()).hexdigest()))
    rows = rows.sort_values('order')
    rank = rows.groupby(['label', 'day']).cumcount()
    return rows.assign(round=rank).sort_values(['round', 'order']).groupby('label').head(100)


def read_redsea(rows, image, local, predictors, cfg):
    path = OUT / 'redsea_concepts.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data['ROI'], rows.ROI)
            return data['concept']
    folder = RUNS / '045_external_redsea'
    blur = ImageFilter.GaussianBlur(.6)
    values = []
    archive = folder / f'{local.red.PREFIX}.zip'
    expected = json.loads((folder/'audit.json').read_text())['files'][archive.name]
    assert 'md5:' + local.pilot.digest(archive, 'md5') == expected
    with zipfile.ZipFile(archive) as z:
        for i, path_in_zip in enumerate(rows.path, 1):
            with z.open(path_in_zip) as f, Image.open(f) as source:
                crop = source.convert('L')
            filtered = crop.filter(blur) if local.pilot.noise_estimate(crop) > cfg['noise_threshold'] else crop
            values.append(np.r_[local.pilot.measure(filtered).image_values, local.pilot.symmetry(crop)])
            if i % 1024 == 0:
                print(f'Red Sea concepts {i}/{len(rows)}', flush=True)
    concept = local.pilot.forecast(predictors, image, np.asarray(values))
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f, ROI=rows.ROI.to_numpy(dtype=str), concept=concept)
    tmp.replace(path)
    return concept


def main():
    chrono = load('chrono061', '061_whoi_chronological')
    local, pilot = chrono.local, chrono.local.pilot
    classes = np.asarray(local.GROUPS)
    cfg = json.loads((local.prior/'config.json').read_text())
    assert pilot.digest(local.prior/'manifest.csv') == cfg['manifest_sha256']
    for name, expected in json.loads((local.WHOI/'metrics.json').read_text())['frozen_sha256'].items():
        assert pilot.digest(local.prior/name) == expected
    idx, med_image, targets, _, _, scoring, _, _, _, _, _ = pilot.load_inputs()
    manifest = pd.read_csv(local.prior/'manifest.csv')
    med = idx[['ROI', 'class', 'day_group']].rename(columns={'class':'label','day_group':'day'}).copy()
    med['label'] = med.label.replace({local.red.SPECIFIC: 'Chaetoceros_spp'})
    med = med.loc[med.ROI.isin(manifest.loc[manifest.role.eq('fit'),'ROI']) & med.label.isin(classes)]
    assert med.ROI.is_unique and not set(med.day) & set(idx.loc[scoring,'day_group'])
    predictors = [local.red.restore(local.prior/f'noise_seed{s}.pt', 386, 16) for s in pilot.SEEDS]
    with np.load(RUNS/'026_concept_capacity/symmetry_cues.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['ROI'], idx.ROI)
        direct = np.column_stack((targets[med.index, 16:], saved['cues'][med.index]))
    med_values = {'image': med_image[med.index], 'concept': pilot.forecast(predictors, med_image[med.index], direct)}
    med = med.reset_index(drop=True)
    source = pd.read_csv(local.WHOI/'manifest.csv')
    cache = RUNS/'054_transfer_image_control'
    with np.load(RUNS/'056_whoi_label_budget/whoi_concepts.npz', allow_pickle=False) as c, np.load(
            cache/'WHOI_clean_features.npz', allow_pickle=False) as x:
        np.testing.assert_array_equal(c['ROI'], source.ROI)
        np.testing.assert_array_equal(x['ROI'], source.image)
        whoi_values = {'concept':c['v'], 'image':x['features']}
    fit = pd.read_csv(RUNS/'061_whoi_chronological/fit_labels.csv')
    late = pd.read_csv(RUNS/'061_whoi_chronological/predictions.csv', usecols=['ROI','label','day'])
    late_ids = pd.Index(source.ROI).get_indexer(late.ROI)
    assert (late_ids>=0).all() and fit.day.max() < late.day.min()
    pd.testing.assert_frame_equal(late, source.iloc[late_ids][late.columns].reset_index(drop=True))
    smhi = RUNS/'060_smhi_four_group_transfer'
    sweden = pd.read_csv(smhi/'manifest.csv', usecols=['ROI','label','day'])
    with np.load(smhi/'features.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['ROI'], sweden.ROI)
        sweden_values = {k:saved[k] for k in ('concept','image')}
    redsea = pd.read_csv(RUNS/'045_external_redsea/audit_manifest.csv').assign(ROI=lambda t:t.image.str.removesuffix('.png'))
    with np.load(cache/'RedSea_clean_features.npz', allow_pickle=False) as x:
        np.testing.assert_array_equal(x['ROI'], redsea.image)
        red_image = x['features']
    red_values = {'image':red_image, 'concept':read_redsea(redsea, red_image, local, predictors, cfg)}
    cohorts = {'whoi': (late, {k:v[late_ids] for k,v in whoi_values.items()}), 'smhi': (sweden, sweden_values),
               'redsea': (redsea[['ROI','label','day']].copy(), red_values)}
    selected = []
    with threadpool_limits(limits=3):
        for seed, w in fit.groupby('seed'):
            m = take_med(med, seed)
            w = w.assign(index=pd.Index(source.ROI).get_indexer(w.ROI)).set_index('index')
            assert (w.index>=0).all() and source.label.iloc[w.index].tolist() == w.label.tolist()
            for arm, a, b in [('med', m, w.iloc[:0]), ('whoi', m.iloc[:0], w),
                              ('mixed', m.groupby('label').head(50), w.loc[w['rank'].le(50)])]:
                sample = pd.concat((a.assign(site='med'),b.assign(site='whoi')))[['ROI','label','day','site']]
                assert sample.ROI.is_unique and sample.groupby('label').size().reindex(classes).eq(100).all()
                assert len(sample)==500 and not any(set(sample.ROI) & set(r.ROI) for r,_ in cohorts.values())
                selected.append(sample.assign(seed=seed, arm=arm))
                for mode in med_values:
                    x = np.concatenate((med_values[mode][a.index], whoi_values[mode][b.index]))
                    predict = local.fit_predict(x, sample.label, np.concatenate([v[mode] for _,v in cohorts.values()]))
                    for rows, _ in cohorts.values():
                        rows[f'{mode}_{arm}_{seed}'], predict = predict[:len(rows)], predict[len(rows):]
                    assert len(predict) == 0
    pd.concat(selected).to_csv(OUT/'fit_labels.csv', index=False)
    scores = {}
    for tag, (rows, _) in cohorts.items():
        results = {}
        labels = np.unique(rows.label)
        for mode in med_values:
            for arm in ARMS:
                key = f'{mode}_{arm}'
                seeds = rows[[f'{key}_{seed}' for seed in chrono.SEEDS]].to_numpy()
                vote = classes[(seeds[:,:,None] == classes).sum(1).argmax(1)]
                rows[key] = vote
                results[key] = {'macro_f1':f1_score(rows.label, vote, labels=labels, average='macro', zero_division=0),
                                'recall':dict(zip(labels, recall_score(rows.label, vote, labels=labels, average=None))),
                                'seeds':[f1_score(rows.label,p,labels=labels,average='macro',zero_division=0) for p in seeds.T]}
            ref = f'{mode}_{"whoi" if tag=="whoi" else "med"}'
            key = f'{mode}_mixed'
            results[key]['reference'] = ref
            results[key]['delta'] = results[key]['macro_f1'] - results[ref]['macro_f1']
            results[key]['paired_95'] = local.red.paired(rows.label.to_numpy(), rows[ref].to_numpy(),
                                                        rows[key].to_numpy(), rows.day.to_numpy(), labels)
        scores[tag] = {'rows':len(rows), 'acquisition_groups':int(rows.day.nunique()), 'scores':results}
        rows.to_csv(OUT/f'{tag}_predictions.csv', index=False)
    pilot.write_json(OUT/'metrics.json', scores)
    print({tag: {key: round(value['macro_f1'], 5) for key,value in result['scores'].items()}
           for tag,result in scores.items()}, flush=True)


if __name__ == '__main__':
    main()
