"""Compare Med and WHOI five-way heads on the eligible SMHI slice."""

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
from sklearn.metrics import f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torchvision.models import Swin_T_Weights

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
SMHI = RUNS / '051_smhi_confirmation'
WHOI = RUNS / '052_whoi_confirmation'
LOCAL = RUNS / '056_whoi_label_budget'
spec = importlib.util.spec_from_file_location('external045', RUNS / '045_external_redsea/run.py')
external = importlib.util.module_from_spec(spec)
spec.loader.exec_module(external)
pilot, prior = external.pilot, external.PRIOR
GROUPS = sorted(set(external.LABELS.values()))


def stable_hash(value):
    return hashlib.sha256(f'42:{value}'.encode()).hexdigest()


def sample(archive_path):
    audit = json.loads((SMHI / 'audit.json').read_text())
    assert not audit['passed'] and not audit['inference_started']
    assert pilot.digest(archive_path, 'md5') == audit['archive_md5']
    groups = sorted(k for k, value in audit['groups'].items() if value['pass'])
    assert len(groups) == 4
    table = pd.read_csv(SMHI / 'eligible_inventory.csv', dtype={'day': str})
    assert table.ROI.is_unique
    rows = table.loc[table['class'].isin(groups)].rename(columns={'class': 'label'}).copy()
    rows['roi_order'] = rows.ROI.map(stable_hash)
    rows['day_order'] = rows.day.map(stable_hash)
    rows = rows.sort_values('roi_order')
    rows['round'] = rows.groupby(['label', 'day']).cumcount()
    rows = rows.sort_values(['round', 'day_order', 'roi_order']).groupby('label').head(500)
    rows = rows.drop(columns=['roi_order', 'day_order', 'round']).sort_values('ROI')
    used = set(pd.read_csv(WHOI / 'manifest.csv', usecols=['ROI']).ROI)
    used.update(pd.read_csv(RUNS / '008_image_pilot/feature_index.csv', usecols=['ROI']).ROI)
    used.update(pd.read_csv(RUNS / '045_external_redsea/audit_manifest.csv', usecols=['image']).image.str.removesuffix('.png'))
    used.update(pd.read_csv(RUNS / '057_whoi_unknown_groups/unknown.csv', usecols=['ROI']).ROI)
    assert set(rows.ROI).isdisjoint(used)
    bad, hashes = [], {}
    with zipfile.ZipFile(archive_path) as archive:
        for row in rows.itertuples(index=False):
            try:
                with archive.open(row.path) as stream, Image.open(stream) as image:
                    pixels = np.asarray(image)
                if pixels.ndim != 2 or pixels.dtype != np.uint8:
                    raise ValueError('Expected grayscale image')
            except (ValueError, OSError) as error:
                bad.append((row.ROI, str(error)))
                continue
            digest = hashlib.sha256(repr(pixels.shape).encode() + pixels.tobytes()).hexdigest()
            hashes.setdefault(digest, []).append(row.ROI)
    repeated = {roi for ids in hashes.values() if len(ids) > 1 for roi in ids}
    rows = rows.loc[~rows.ROI.isin(repeated | {roi for roi, _ in bad})].reset_index(drop=True)
    support = rows.groupby('label').agg(images=('ROI', 'size'), dates=('day', 'nunique'))
    assert support.index.tolist() == groups and support.images.ge(50).all() and support.dates.ge(10).all()
    rows.to_csv(OUT / 'manifest.csv', index=False)
    pilot.write_json(OUT / 'cohort.json', {'support': support.to_dict(orient='index'), 'unreadable': bad,
        'duplicate_pixel_rois': len(repeated), 'archive_md5': audit['archive_md5'],
        'manifest_sha256': pilot.digest(OUT / 'manifest.csv')})
    print('SMHI eligible', support.to_dict(orient='index'), flush=True)
    return rows, groups


def features(rows, archive_path, config, models):
    path = OUT / 'features.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data['ROI'], rows.ROI)
            return data['image'], data['concept']
    encoder = pilot.encoder().features[:6].eval()
    transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
    blur = ImageFilter.GaussianBlur(.6)
    images, concepts = [], []
    with zipfile.ZipFile(archive_path) as archive:
        for start in range(0, len(rows), 8):
            batch = []
            for path_in_zip in rows.path.iloc[start:start+8]:
                with archive.open(path_in_zip) as stream, Image.open(stream) as image:
                    batch.append(image.convert('L'))
            x = pilot.encode(batch, encoder, transform)
            direct = []
            for im in batch:
                filtered = im.filter(blur) if pilot.noise_estimate(im) > config['noise_threshold'] else im
                direct.append(np.r_[pilot.measure(filtered).image_values, pilot.symmetry(im)])
            images.append(x)
            concepts.append(pilot.forecast(models, x, np.asarray(direct)))
            if (start+8) % 512 == 0:
                print(f'SMHI features {start+8}/{len(rows)}', flush=True)
    x, c = np.concatenate(images), np.concatenate(concepts)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as handle:
        np.savez(handle, ROI=rows.ROI.to_numpy(dtype=str), image=x, concept=c)
    tmp.replace(path)
    return x, c


def fit(x, y):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight='balanced',
                                                               max_iter=1000, random_state=42))
    model.fit(x, y)
    assert model.classes_.tolist() == GROUPS and model.steps[-1][1].n_iter_.max() < 1000
    return model


def main():
    archive = SMHI / 'smhi_ifcb_annotated_images.zip'
    rows, groups = sample(archive)
    cfg = json.loads((prior / 'config.json').read_text())
    assert pilot.digest(prior / 'manifest.csv') == cfg['manifest_sha256']
    for name, expected in json.loads((WHOI / 'metrics.json').read_text())['frozen_sha256'].items():
        assert pilot.digest(prior / name) == expected
    idx, x, y, _, _, _, _, _, _, _, _ = pilot.load_inputs()
    manifest = pd.read_csv(prior / 'manifest.csv')
    source = idx.ROI.isin(manifest.loc[manifest.role.eq('fit'), 'ROI']).to_numpy()
    assert source.sum() == 16852
    med_y = idx['class'].replace({external.SPECIFIC: 'Chaetoceros_spp'}).to_numpy()
    source = source & np.isin(med_y, GROUPS)
    predictors = [external.restore(prior / f'noise_seed{s}.pt', 386, 16) for s in pilot.SEEDS]
    with np.load(RUNS / '026_concept_capacity/symmetry_cues.npz', allow_pickle=False) as data:
        np.testing.assert_array_equal(data['ROI'], idx.ROI)
        med = {'image': x[source], 'concept': pilot.forecast(
            predictors, x[source], np.column_stack((y[source, 16:], data['cues'][source])))}
    whoi_rows = pd.read_csv(WHOI / 'manifest.csv')
    picks = pd.read_csv(LOCAL / 'fit_labels.csv')
    with np.load(LOCAL / 'whoi_concepts.npz', allow_pickle=False) as concept, np.load(
            RUNS / '054_transfer_image_control/WHOI_clean_features.npz', allow_pickle=False) as image:
        np.testing.assert_array_equal(concept['ROI'], whoi_rows.ROI)
        np.testing.assert_array_equal(image['ROI'], whoi_rows.image)
        whoi = {'image': image['features'], 'concept': concept['v']}
    truth, days = rows.label.to_numpy(), rows.day.to_numpy()
    images, concepts = features(rows, archive, cfg, predictors)
    head = joblib.load(prior / 'matched_ebm.joblib')
    assert list(head.feature_names_in_) == cfg['schema']
    p = head.predict_proba(concepts)
    p[:, head.classes_ == 'Chaetoceros_spp'] += p[:, head.classes_ == external.SPECIFIC]
    keep = np.isin(head.classes_, GROUPS)
    by_arm = {'frozen_15': external.predict(head, concepts), 'frozen_five': head.classes_[keep][p[:, keep].argmax(1)]}
    with threadpool_limits(limits=3):
        for name, target in [('image', images), ('concept', concepts)]:
            by_arm[f'{name}_med'] = fit(med[name], med_y[source]).predict(target)
            probabilities = []
            for _, subset in picks.groupby('fold'):
                a = pd.Index(whoi_rows.ROI).get_indexer(subset.ROI)
                assert (a >= 0).all() and len(subset) == 125 and whoi_rows.label.iloc[a].tolist() == subset.label.tolist()
                probabilities.append(fit(whoi[name][a], subset.label).predict_proba(target))
            by_arm[f'{name}_whoi'] = np.asarray(GROUPS)[np.mean(probabilities, axis=0).argmax(1)]
    rows[['ROI', 'label', 'day', 'instrument']].assign(**by_arm).to_csv(OUT / 'predictions.csv', index=False)
    metrics = {}
    for name, pred in by_arm.items():
        metrics[name] = {'macro_f1': f1_score(truth, pred, labels=groups, average='macro', zero_division=0),
                         'accuracy': float(np.mean(truth == pred)),
                         'outside': float(np.mean(~np.isin(pred, groups))),
                         'recall': dict(zip(groups, recall_score(truth, pred, labels=groups, average=None).tolist()))}
        if name.endswith('_whoi'):
            source_pred = by_arm[name.replace('_whoi', '_med')]
            metrics[name]['minus_med_95'] = external.paired(truth, source_pred, pred, days, np.asarray(groups))
    pilot.write_json(OUT / 'metrics.json', {'scores': metrics, 'rows': len(rows), 'days': int(rows.day.nunique()),
        'whoi_unique_training_rois': int(picks.ROI.nunique()), 'med_fit_rows': int(source.sum()),
        'reserved_test_evaluated': False, 'da_flowcam_evaluated': False})
    print({k: round(v['macro_f1'], 4) for k, v in metrics.items()}, flush=True)


if __name__ == '__main__':
    main()
