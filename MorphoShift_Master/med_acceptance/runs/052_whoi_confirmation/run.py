"""Audit and evaluate a fresh WHOI five-group IFCB cohort."""

from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import shutil
import sys
import zipfile

import numpy as np
import pandas as pd
from PIL import Image

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
sys.path.insert(0, str(OUT / 'vendor/arrow'))
import pyarrow.parquet as pq

MAPPING = {
    'Chaetoceros_spp': ('Chaetoceros', 'Chaetoceros_danicus', 'Chaetoceros_didymus',
                      'Chaetoceros_peruvianis', 'Chaetoceros_similis', 'Chaetoceros_socialis',
                      'Chaetoceros_subtilis', 'Chaetoceros_tenuissimus', 'Chaetoceros_throndsenii'),
    'Pyramimonas_spp': ('Pyramimonas', 'Pyramimonas_longicauda'),
    'Leptocylindrus_spp': ('Leptocylindrus', 'Leptocylindrus_mediterraneus'),
    'Thalassionema_spp': ('Thalassionema', 'pennate_Thalassionema'),
    'Proboscia_spp._Rhizosolenia_spp': ('Proboscia', 'Rhizosolenia'),
}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write(name, result):
    path = OUT / name
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def acquisition(id_):
    modern = re.fullmatch(r'D(\d{8})T\d{6}_(IFCB\d+)_\d+', id_)
    if modern:
        d, instrument = modern.groups()
        return date(int(d[:4]), int(d[4:6]), int(d[6:])).isoformat(), instrument
    legacy = re.fullmatch(r'(IFCB\d+)_(\d{4})_(\d{3})_\d{6}_\d+', id_)
    if not legacy:
        raise ValueError(f'Unknown acquisition ID: {id_}')
    instrument, year, ordinal = legacy.groups()
    d = date(int(year), 1, 1) + timedelta(days=int(ordinal)-1)
    if d.year != int(year) or int(ordinal) < 1:
        raise ValueError(f'Invalid legacy date: {id_}')
    return d.isoformat(), instrument


def coverage(rows):
    return {key: {'n': int(len(rows[rows.label == key])),
                  'days': int(rows.loc[rows.label == key, 'day'].nunique())}
            for key in MAPPING}


def qualifies(stats):
    return all(i['n'] >= 50 and i['days'] >= 10 for i in stats.values())


def audit():
    meta = json.loads((OUT/'dataset.json').read_text(encoding='utf-8-sig'))
    assert meta['sha'] == '89b22c10739e8ef91bde18e7d5a81c21edddba9b'
    assert meta['cardData']['license'] == 'cc-by-4.0'
    inventory = json.loads((OUT/'parquet.json').read_text(encoding='utf-8-sig'))['parquet_files']
    mapping = {folder: group for group, folders in MAPPING.items() for folder in folders}
    blocked = set(pd.read_csv(RUNS/'008_image_pilot/feature_index.csv', usecols=['ROI']).ROI)
    blocked.update(pd.read_csv(RUNS/'045_external_redsea/audit_manifest.csv', usecols=['image']).image.str.removesuffix('.png'))
    blocked.update(pd.read_csv(RUNS/'051_smhi_confirmation/eligible_inventory.csv', usecols=['ROI']).ROI)
    frames, hashes = [], {}
    for item in inventory:
        source = f"{item['split']}-{item['filename']}"
        path = OUT/'shards'/source
        assert path.stat().st_size == item['size']
        hashes[source] = digest(path)
        data = pq.read_table(path, columns=['ifcb_roi_pid', 'classname']).to_pandas()
        frames.append(data.assign(shard=source, row=np.arange(len(data))))
    all_rows = pd.concat(frames, ignore_index=True)
    ids = all_rows.ifcb_roi_pid
    ambiguous = set(all_rows.groupby('ifcb_roi_pid').classname.nunique().loc[lambda x:x>1].index)
    rows = all_rows.loc[all_rows.classname.isin(mapping) & ~ids.isin(blocked | ambiguous)].copy()
    rows = rows.drop_duplicates('ifcb_roi_pid').rename(columns={'ifcb_roi_pid':'ROI'})
    rows['label'] = rows.classname.map(mapping)
    rows[['day','instrument']] = pd.DataFrame(rows.ROI.map(acquisition).tolist(), index=rows.index)
    counts = coverage(rows)
    result = {'revision':meta['sha'], 'rows':len(all_rows), 'eligible':counts,
              'overlap_ids':int(ids.isin(blocked).sum()), 'cross_label_ids':len(ambiguous),
              'sha256':hashes,'mapping':MAPPING,'passed':qualifies(counts)}
    write('inventory.json', result)
    print('WHOI coverage', counts, flush=True)
    if not result['passed'] or '--inventory-only' in sys.argv:
        return None
    rows['roi_order'] = rows.ROI.map(lambda v: hashlib.sha256(f'42:{v}'.encode()).hexdigest())
    rows['day_order'] = rows.day.map(lambda v: hashlib.sha256(f'42:{v}'.encode()).hexdigest())
    rows = rows.sort_values('roi_order')
    rows['round'] = rows.groupby(['label','day']).cumcount()
    selected = rows.sort_values(['round','day_order','roi_order']).groupby('label').head(500)
    selected = selected.drop(columns=['round','roi_order','day_order']).sort_values('ROI').reset_index(drop=True)
    archive = OUT/'selected_pngs.zip'
    manifest = OUT/'manifest.csv'
    if archive.is_file() and manifest.is_file():
        cached = pd.read_csv(manifest)
        assert set(cached.ROI).issubset(selected.ROI) and qualifies(coverage(cached))
        assert digest(archive)==json.loads((OUT/'cohort.json').read_text())['image_sha256']
        return cached
    packed = archive.with_suffix('.tmp')
    pixels = {}
    bad = []
    with zipfile.ZipFile(packed, 'w', compression=zipfile.ZIP_STORED) as output:
        for shard, subset in selected.groupby('shard'):
            source = pq.ParquetFile(OUT/'shards'/shard)
            offset = 0
            for group in range(source.num_row_groups):
                n = source.metadata.row_group(group).num_rows
                matches = subset.loc[subset.row.between(offset,offset+n-1)]
                if len(matches):
                    images = source.read_row_group(group, columns=['image'])['image']
                    for row in matches.itertuples(index=False):
                        value = images[row.row-offset].as_py()['bytes']
                        try:
                            with Image.open(io.BytesIO(value)) as im:
                                gray = np.asarray(im)
                            assert gray.ndim==2 and gray.dtype==np.uint8
                        except (AssertionError, OSError, TypeError):
                            bad.append(row.ROI)
                            continue
                        key = hashlib.sha256(repr(gray.shape).encode()+gray.tobytes()).hexdigest()
                        pixels.setdefault(key,[]).append(row.ROI)
                        output.writestr(row.ROI+'.png',value)
                offset += n
    repeated = {roi for ids in pixels.values() if len(ids)>1 for roi in ids}
    selected = selected.loc[~selected.ROI.isin(repeated | set(bad))].copy()
    selected['image'] = selected.ROI+'.png'
    selected['path'] = selected.image
    counts = coverage(selected)
    packed.replace(archive)
    write('cohort.json', {'coverage':counts,'bad_images':len(bad),'exact_duplicate_crops_excluded':len(repeated),
                          'image_sha256':digest(archive),'passed':qualifies(counts)})
    selected.to_csv(manifest,index=False)
    return selected if qualifies(counts) else None


def measure_chunk(rows):
    workflow = load_module('workflow048', RUNS/'048_measurement_workflow/run.py')
    return workflow.measure_batch((OUT/'selected_pngs.zip',rows,True))


def measure(rows, concepts):
    path = OUT/'measurements.csv'
    if path.exists():
        result = pd.read_csv(path)
        np.testing.assert_array_equal(result.ROI,rows.ROI)
        return result[concepts].to_numpy()
    paths = rows.path.tolist()
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = []
        for chunk in pool.map(measure_chunk,[paths[i:i+128] for i in range(0,len(paths),128)]):
            results.extend(chunk)
            print(f'WHOI measurements {len(results)}/{len(paths)}',flush=True)
    result = pd.DataFrame(results,columns=[*concepts,'failure'])
    result.insert(0,'ROI',rows.ROI.to_numpy())
    result.to_csv(path,index=False)
    return result[concepts].to_numpy()


def main():
    if shutil.disk_usage(OUT).free < 10*2**30:
        raise RuntimeError('C: below 10 GiB free')
    rows = audit()
    if rows is None:
        return
    import joblib
    from PIL import ImageFilter
    from sklearn.metrics import f1_score, recall_score
    from torchvision.models import Swin_T_Weights
    red = load_module('external045',RUNS/'045_external_redsea/run.py')
    pilot, prior = red.pilot, red.PRIOR
    concepts = list(red.CONCEPTS)
    reference = measure(rows, concepts).copy()
    valid = np.isfinite(reference).all(1)
    edit_ready = valid.mean()>=.95 and qualifies(coverage(rows.loc[valid]))
    for j,key in enumerate(concepts):
        if key in red.LOG:
            reference[:,j] = np.log1p(reference[:,j])
    cfg = json.loads((prior/'config.json').read_text())
    assert pilot.digest(prior/'manifest.csv')==cfg['manifest_sha256']
    idx, _, y, _, _, _, _, _, _, names, _ = pilot.load_inputs()
    fitting = pd.read_csv(prior/'manifest.csv').query("role == 'fit'")
    fit = idx.ROI.isin(fitting.ROI).to_numpy()
    assert fit.sum() == cfg['role_counts']['fit']
    columns = [names.index(k) for k in concepts]
    iqr = np.quantile(y[fit][:,columns],.75,axis=0)-np.quantile(y[fit][:,columns],.25,axis=0)
    assert np.all(iqr>0)
    head = joblib.load(prior/'matched_ebm.joblib')
    assert list(head.feature_names_in_)==cfg['schema']
    models = {k:[red.restore(prior/f'{k}_seed{s}.pt',386,16) for s in pilot.SEEDS] for k in ('clean','noise')}
    net = pilot.encoder().features[:6].eval()
    transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
    threshold = cfg['noise_threshold']
    truth, days = rows.label.to_numpy(), rows.day.to_numpy()
    classes = np.unique(truth)
    gaussian_filter = ImageFilter.GaussianBlur(.6)
    results = {}
    for mode in ('clean','noise03'):
        inputs, flags = {k:[] for k in models}, []
        with zipfile.ZipFile(OUT/'selected_pngs.zip') as archive:
            for start in range(0,len(rows),8):
                images = []
                for row in rows.iloc[start:start+8].itertuples(index=False):
                    with archive.open(row.path) as src, Image.open(src) as image:
                        images.append(pilot.corrupted(image.convert('L'),row.image,mode))
                x = pilot.encode(images,net,transform)
                direct = []
                for image in images:
                    flag = pilot.noise_estimate(image)>threshold
                    flags.append(flag)
                    local = image.filter(gaussian_filter) if flag else image
                    direct.append(np.r_[pilot.measure(local).image_values,pilot.symmetry(image)])
                for k,model in models.items():
                    inputs[k].append(pilot.forecast(model,x,np.asarray(direct)))
        yhat, result = {}, {}
        data = rows[['ROI','label','day']].copy()
        for key, parts in inputs.items():
            values = np.concatenate(parts)
            before = red.predict(head,values)
            yhat[key] = before
            f1 = f1_score(truth,before,labels=classes,average='macro',zero_division=0)
            stats = {'macro_f1':f1,'accuracy':float((before==truth).mean()),
                      'out_of_slice':float((~np.isin(before,classes)).mean()),
                      'recall':dict(zip(classes,recall_score(truth,before,labels=classes,average=None).tolist()))}
            if valid.any():
                error = np.abs(values[valid][:,columns]-reference[valid])/iqr
                stats.update(nmae=float(error.mean()),per_concept_nmae=dict(zip(concepts,error.mean(0).tolist())))
            if edit_ready:
                b, t, d = before[valid], truth[valid], days[valid]
                modified = values[valid].copy()
                modified[:,columns[1]] = reference[valid,1]
                after = red.predict(head,modified)
                ok, good = b==t, after==t
                fixed, broken = int((~ok & good).sum()), int((ok & ~good).sum())
                _, group = np.unique(d,return_inverse=True)
                n = group.max()+1
                w = np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=2000)
                counts = np.bincount(group)
                day_net = np.bincount(group,weights=good.astype(int)-ok.astype(int))
                stats['edit'] = {'before_f1':f1_score(t,b,labels=classes,average='macro',zero_division=0),
                                 'after_f1':f1_score(t,after,labels=classes,average='macro',zero_division=0),
                                 'fixed':fixed,'broken':broken,'f1_change_95':red.paired(t,b,after,d,classes),
                                 'net_fraction_95':np.quantile((w@day_net)/(w@counts),[.025,.975]).tolist()}
                data.loc[valid,key+'_edited'] = after
            result[key] = stats
            data[key] = before
        results[mode] = {'models':result,'noise_filter_rate':float(np.mean(flags)),
                         'training_gain_95':red.paired(truth,yhat['clean'],yhat['noise'],days,classes)}
        data.to_csv(OUT/f'{mode}_predictions.csv',index=False)
        write(f'{mode}_metrics.json',results[mode])
        print(mode,{k:(v['macro_f1'],v.get('edit')) for k,v in result.items()},flush=True)
    clean, noisy = (results[m]['models'] for m in ('clean','noise03'))
    robust = bool(edit_ready and noisy['noise']['macro_f1']>=noisy['clean']['macro_f1']+.005 and
                  noisy['noise']['nmae']<noisy['clean']['nmae'] and clean['noise']['macro_f1']>=clean['clean']['macro_f1']-.005)
    edit = clean['noise'].get('edit')
    confirmed = bool(edit and edit['f1_change_95'][0]>0 and edit['net_fraction_95'][0]>0)
    write('metrics.json',{'modes':results,'rows':len(rows),'valid_reference':int(valid.sum()),
                          'reference_coverage':coverage(rows.loc[valid]),'edit_ready':bool(edit_ready),
                          'robustness_gate':robust,'intervention_confirmed':confirmed,
                          'run_sha256':digest(Path(__file__)),
                          'frozen_sha256':{p.name:digest(p) for p in [prior/'matched_ebm.joblib',
                             *(prior/f'{k}_seed{s}.pt' for k in models for s in pilot.SEEDS)]},
                          'reserved_test_evaluated':False,'da_flowcam_evaluated':False})


if __name__=='__main__':
    main()
