"""Compare source-fit image-only probes with frozen CBMs on transfer cohorts."""

import importlib.util
import json
from pathlib import Path
import zipfile

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torchvision.models import Swin_T_Weights

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
spec = importlib.util.spec_from_file_location('external045', RUNS/'045_external_redsea/run.py')
red = importlib.util.module_from_spec(spec)
spec.loader.exec_module(red)
pilot, prior = red.pilot, red.PRIOR
MODES = ('clean', 'noise03')
MODELS = ('clean', 'noise')


def external_features(tag, mode, rows, archive, net, transform):
    path = OUT/f'{tag}_{mode}_features.npz'
    ids = rows.image.to_numpy(dtype=str)
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data['ROI'], ids)
            result = data['features']
    else:
        chunks = []
        with zipfile.ZipFile(archive) as z:
            for offset in range(0, len(rows), 8):
                batch = []
                for row in rows.iloc[offset:offset+8].itertuples(index=False):
                    with z.open(row.path) as f, Image.open(f) as im:
                        batch.append(pilot.corrupted(im.convert('L'), row.image, mode))
                chunks.append(pilot.encode(batch, net, transform))
                if (offset+8) % 1024 == 0:
                    print(f'{tag} {mode} {offset+8}/{len(rows)}', flush=True)
        result = np.concatenate(chunks)
        tmp = path.with_suffix('.tmp')
        with tmp.open('wb') as handle:
            np.savez(handle, ROI=ids, features=result)
        tmp.replace(path)
    assert result.shape == (len(rows), 386) and np.isfinite(result).all()
    return result


def score(tag, mode, rows, embedding, models, saved):
    labels, days = rows.label.to_numpy(), rows.day.to_numpy()
    classes = np.unique(labels)
    frame = rows[['image', 'label', 'day']].copy()
    result = {}
    for arm, model in models.items():
        image_only = red.predict(model, embedding.astype(np.float64))
        cbm = saved[arm].to_numpy()
        frame[f'cbm_{arm}'] = cbm
        frame[f'probe_{arm}'] = image_only
        detail = {}
        for name, decision in [('cbm', cbm), ('probe', image_only)]:
            detail[name] = {
                'macro_f1': f1_score(labels, decision, labels=classes, average='macro', zero_division=0),
                'accuracy': float(np.mean(labels == decision)),
                'outside': float(np.mean(~np.isin(decision, classes))),
                'recall': dict(zip(classes, recall_score(labels, decision, labels=classes, average=None).tolist())),
            }
        detail['probe_minus_cbm_95'] = red.paired(labels, cbm, image_only, days, classes)
        result[arm] = detail
    frame.to_csv(OUT/f'{tag}_{mode}_predictions.csv', index=False)
    print(tag, mode, {k:(round(v['cbm']['macro_f1'],4),round(v['probe']['macro_f1'],4)) for k,v in result.items()}, flush=True)
    return result


def main():
    config = json.loads((prior/'config.json').read_text())
    assert pilot.digest(prior/'manifest.csv') == config['manifest_sha256']
    idx, x, _, _, _, scoring, _, _, _, _, classes = pilot.load_inputs()
    fit_manifest = pd.read_csv(prior/'manifest.csv')
    fit = np.flatnonzero(idx.ROI.isin(fit_manifest.loc[fit_manifest.role.eq('fit'), 'ROI']))
    aug = pd.Index(idx.ROI).get_indexer(config['augmentation_roi'])
    assert len(fit) == 16852 and len(aug) == 5000 and np.isin(aug, fit).all()
    assert set(idx.iloc[fit].day_group).isdisjoint(idx.loc[scoring, 'day_group'])
    with np.load(prior/'training_noise_augmentation.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['ROI'], idx.ROI.iloc[aug])
        noise = saved['features']
    train = idx['class'].to_numpy()
    labels = np.concatenate((train[fit], train[aug]))
    models = {}
    with threadpool_limits(limits=3):
        for arm, extras in [('clean', x[aug]), ('noise', noise)]:
            path = OUT/f'{arm}_image_probe.joblib'
            if path.exists():
                model = joblib.load(path)
            else:
                model = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight='balanced',
                                                                            max_iter=1000, random_state=42))
                model.fit(np.concatenate((x[fit], extras)), labels)
                assert model.steps[-1][1].n_iter_.max() < 1000
                tmp = path.with_suffix('.tmp')
                joblib.dump(model, tmp)
                tmp.replace(path)
            assert set(model.classes_) == set(classes)
            models[arm] = model
    source = {}
    score_rows = idx.loc[scoring]
    for mode in MODES:
        with np.load(prior/f'{mode}_scoring.npz', allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['ROI'],score_rows.ROI)
            embedding = saved['features']
        previous = pd.read_csv(prior/f'{mode}_predictions.csv')
        np.testing.assert_array_equal(previous.ROI,score_rows.ROI)
        predictions = {k:model.predict(embedding) for k,model in models.items()}
        score_rows[['ROI','class','day_group']].assign(**predictions).to_csv(OUT/f'Med_{mode}_predictions.csv',index=False)
        comparisons = {'probe_clean':predictions['clean'], 'probe_noise':predictions['noise'],
                       'cbm_clean':previous.fixed_filter.to_numpy(), 'cbm_noise':previous.noise_trained.to_numpy()}
        source[mode] = {k:pilot.metrics(score_rows['class'],v,classes) for k,v in comparisons.items()}
    pilot.write_json(OUT/'med_metrics.json',source)
    net = pilot.encoder().features[:6].eval()
    transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
    cohorts = {
        'WHOI': (RUNS/'052_whoi_confirmation', 'manifest.csv', 'selected_pngs.zip', 2500),
        'RedSea': (RUNS/'045_external_redsea', 'audit_manifest.csv', f'{red.PREFIX}.zip', 3111),
    }
    result = {}
    for tag, (folder, manifest, zip_name, n) in cohorts.items():
        rows = pd.read_csv(folder/manifest)
        path = folder/zip_name
        if tag == 'WHOI':
            assert pilot.digest(path) == json.loads((folder/'cohort.json').read_text())['image_sha256']
        else:
            assert pilot.digest(path,'md5') == '9c776e94d5f359c63e4897b1ee1c6e5c'
        assert len(rows) == n and rows.image.is_unique and rows.label.nunique() == 5
        assert set(rows.image.str.removesuffix('.png')).isdisjoint(idx.ROI)
        result[tag] = {}
        for mode in MODES:
            saved = pd.read_csv(folder/f'{mode}_predictions.csv')
            id_ = 'ROI' if tag == 'WHOI' else 'image'
            pd.testing.assert_frame_equal(rows[[id_,'label','day']],saved[[id_,'label','day']])
            embedding = external_features(tag, mode, rows, path, net, transform)
            result[tag][mode] = score(tag, mode, rows, embedding, models, saved)
            pilot.write_json(OUT/'external_partial.json', result)
    pilot.write_json(OUT/'metrics.json', {'med':source,'external':result,'source_fit_rows':len(fit),
        'source_augmentations':len(aug),'source_manifest_sha256':config['manifest_sha256'],
        'reserved_test_evaluated':False,'da_flowcam_evaluated':False})


if __name__ == '__main__':
    main()
