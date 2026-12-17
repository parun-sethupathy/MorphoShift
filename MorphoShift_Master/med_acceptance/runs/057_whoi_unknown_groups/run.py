"""Evaluate local five-way models with held-out unknown WHOI groups."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torchvision.models import Swin_T_Weights

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
WHOI = RUNS/'052_whoi_confirmation'
LOCAL = RUNS/'056_whoi_label_budget'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


source = load('whoi052',WHOI/'run.py')
local = load('local056',LOCAL/'run.py')
pilot, prior = local.pilot, local.prior
PANELS = {'neighbor': ('Asterionellopsis_glacialis','Cerataulina_pelagica','Skeletonema','Thalassiosira','Nitzschia'),
          'nuisance': ('detritus','detritus_transparent','fiber','bubble','camera_spot')}


def hash_id(key):
    return hashlib.sha256(f'42:{key}'.encode()).hexdigest()


def unknown_cohort(known):
    manifest = OUT/'unknown.csv'
    archive = OUT/'unknown_pngs.zip'
    if manifest.exists() and archive.exists():
        return pd.read_csv(manifest)
    source_meta = json.loads((WHOI/'inventory.json').read_text())['sha256']
    blocked = set(pd.read_csv(RUNS/'008_image_pilot/feature_index.csv',usecols=['ROI']).ROI)
    blocked.update(pd.read_csv(RUNS/'045_external_redsea/audit_manifest.csv',usecols=['image']).image.str.removesuffix('.png'))
    blocked.update(known.ROI)
    mapping = {k:p for p,keys in PANELS.items() for k in keys}
    pieces = []
    for shard,h in source_meta.items():
        path = WHOI/'shards'/shard
        assert source.digest(path)==h
        frame = source.pq.read_table(path,columns=['ifcb_roi_pid','classname']).to_pandas()
        pieces.append(frame.assign(shard=shard,row=np.arange(len(frame))))
    frame = pd.concat(pieces,ignore_index=True)
    ambiguous = frame.groupby('ifcb_roi_pid').classname.nunique().loc[lambda v:v>1].index
    use = frame.classname.isin(mapping) & ~frame.ifcb_roi_pid.isin(blocked | set(ambiguous))
    frame = frame.loc[use].drop_duplicates('ifcb_roi_pid').rename(columns={'ifcb_roi_pid':'ROI'}).copy()
    frame['day'] = frame.ROI.map(lambda x:source.acquisition(x)[0])
    frame['order'] = frame.ROI.map(hash_id)
    frame['day_order'] = frame.day.map(hash_id)
    frame = frame.sort_values('order')
    frame['round'] = frame.groupby(['classname','day']).cumcount()
    frame = frame.sort_values(['round','day_order','order']).groupby('classname').head(80)
    frame['panel'] = frame.classname.map(mapping)
    bad = []
    tmp = archive.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w') as packed:
        for shard, rows in frame.groupby('shard'):
            p = source.pq.ParquetFile(WHOI/'shards'/shard)
            offset = 0
            for i in range(p.num_row_groups):
                n = p.metadata.row_group(i).num_rows
                subset = rows.loc[rows.row.between(offset,offset+n-1)]
                if len(subset):
                    images = p.read_row_group(i,columns=['image'])['image']
                    for record in subset.itertuples(index=False):
                        raw = images[record.row-offset].as_py()['bytes']
                        try:
                            with Image.open(io.BytesIO(raw)) as im:
                                im.verify()
                        except (OSError, ValueError, TypeError):
                            bad.append(record.ROI)
                            continue
                        packed.writestr(record.ROI+'.png',raw)
                offset += n
    tmp.replace(archive)
    frame = frame.loc[~frame.ROI.isin(bad),['ROI','day','classname','panel']].sort_values('ROI').reset_index(drop=True)
    frame.to_csv(manifest,index=False)
    (OUT/'unknown_audit.json').write_text(json.dumps({'unreadable':bad, 'shard_hashes':source_meta,
        'counts':frame.classname.value_counts().to_dict(),'image_sha256':source.digest(archive)},indent=2))
    return frame


def unknown_features(rows):
    path = OUT/'unknown_features.npz'
    if path.is_file():
        with np.load(path,allow_pickle=False) as cached:
            np.testing.assert_array_equal(cached['ROI'],rows.ROI)
            return cached['concept'],cached['image']
    net = pilot.encoder().features[:6].eval()
    transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
    config = json.loads((prior/'config.json').read_text())
    for file,expected in json.loads((WHOI/'metrics.json').read_text())['frozen_sha256'].items():
        assert pilot.digest(prior/file)==expected
    models = [local.red.restore(prior/f'noise_seed{s}.pt',386,16) for s in pilot.SEEDS]
    blur = local.ImageFilter.GaussianBlur(.6)
    ctr, emb = [], []
    with zipfile.ZipFile(OUT/'unknown_pngs.zip') as archive:
        for start in range(0,len(rows),8):
            batch = []
            for roi in rows.ROI.iloc[start:start+8]:
                with archive.open(roi+'.png') as raw, Image.open(raw) as im:
                    batch.append(im.convert('L'))
            features = pilot.encode(batch,net,transform)
            direct = []
            for im in batch:
                filtered = im.filter(blur) if pilot.noise_estimate(im)>config['noise_threshold'] else im
                direct.append(np.r_[pilot.measure(filtered).image_values,pilot.symmetry(im)])
            emb.append(features)
            ctr.append(pilot.forecast(models,features,np.asarray(direct)))
    concept,image = np.concatenate(ctr),np.concatenate(emb)
    np.savez(path,ROI=rows.ROI.to_numpy(dtype=str),concept=concept,image=image)
    return concept,image


def main():
    known = pd.read_csv(LOCAL/'predictions.csv')
    picks = pd.read_csv(LOCAL/'fit_labels.csv')
    full = pd.read_csv(WHOI/'manifest.csv')
    unknown = unknown_cohort(full)
    print('Unknown crops',unknown.panel.value_counts().to_dict(),flush=True)
    assert set(unknown.panel)==set(PANELS) and unknown.ROI.is_unique
    day_fold = known.groupby('day').fold.first()
    assert known.groupby('day').fold.nunique().eq(1).all()
    unknown['fold'] = [day_fold.get(day,int(hash_id(day)[:12],16)%5) for day in unknown.day]
    c,i = unknown_features(unknown)
    ids = pd.Index(full.ROI).get_indexer(known.ROI)
    assert (ids>=0).all()
    with np.load(LOCAL/'whoi_concepts.npz',allow_pickle=False) as a, np.load(
        RUNS/'054_transfer_image_control/WHOI_clean_features.npz',allow_pickle=False) as b:
        np.testing.assert_array_equal(a['ROI'],full.ROI)
        np.testing.assert_array_equal(b['ROI'],full.image)
        inputs = {'concept':(a['v'][ids],c),'image':(b['features'][ids],i)}
    result = {}
    with threadpool_limits(limits=3):
        for name,(x,z) in inputs.items():
            k_rows,u_rows,thresholds = [],[],[]
            for fold in range(5):
                fit = picks.loc[picks.fold.eq(fold)]
                score = known.fold.eq(fold)
                cal = ~score & ~known.day.isin(fit.day)
                a = pd.Index(known.ROI).get_indexer(fit.ROI)
                assert (a>=0).all() and len(fit)==125
                assert set(known.loc[score,'day']).isdisjoint(known.loc[cal,'day'])
                head = make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',max_iter=1000,random_state=42))
                head.fit(x[a],fit.label)
                t = float(np.quantile(head.predict_proba(x[cal]).max(1),.05,method='lower'))
                k_probability = head.predict_proba(x[score])
                prediction = head.classes_[k_probability.argmax(1)]
                np.testing.assert_array_equal(prediction,known.loc[score,f'{name}_local_25'])
                k_rows.append(known.loc[score,['ROI','day','label']].assign(fold=fold,confidence=k_probability.max(1),
                    accepted=k_probability.max(1)>=t,correct=prediction==known.loc[score,'label']))
                u = unknown.fold.eq(fold)
                confidence = head.predict_proba(z[u]).max(1)
                u_rows.append(unknown.loc[u].assign(confidence=confidence,accepted=confidence>=t))
                thresholds.append({'fold':fold,'threshold':t,'calibration_rows':int(cal.sum())})
            k,u = pd.concat(k_rows),pd.concat(u_rows)
            k.to_csv(OUT/f'{name}_known.csv',index=False)
            u.to_csv(OUT/f'{name}_unknown.csv',index=False)
            false_accept = u.groupby('panel').accepted.mean().to_dict()
            result[name] = {'known_acceptance':float(k.accepted.mean()),
                'known_correct_and_accepted':float((k.accepted&k.correct).mean()),
                'unknown_acceptance':float(u.accepted.mean()), 'by_panel':false_accept,
                'auroc':roc_auc_score(np.r_[np.ones(len(k)),np.zeros(len(u))],np.r_[k.confidence,u.confidence]),
                'passes':bool(k.accepted.mean()>=.9 and max(false_accept.values())<=.2),'thresholds':thresholds}
            print(name,result[name],flush=True)
    pilot.write_json(OUT/'metrics.json',{'known_rows':len(known),'unknown_rows':len(unknown),'models':result})


if __name__=='__main__':
    main()
