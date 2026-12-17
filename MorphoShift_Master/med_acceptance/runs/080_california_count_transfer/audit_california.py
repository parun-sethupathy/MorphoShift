"""Join image crops to per-cell polygons and the publisher's COCO export."""

from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess

import numpy as np
import pandas as pd
from PIL import Image

OUT = Path(__file__).resolve().parent
SOURCE = OUT/'source'
SAMS = OUT.parent/'075_sams_cell_count'
REVISION = '27bae108cff829cf0ee26e93a8d063d04d1ceb17'
STAMP = re.compile(r'D(?P<day>\d{8})T\d{6}_(?P<device>IFCB\d+)_(?P<roi>\d+)')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def polygons(contents):
    rows = []
    for line in contents.splitlines():
        if not line.strip():
            continue
        values = np.asarray(line.split(), dtype=float)
        assert len(values)>=7 and len(values)%2==1 and values[0]==0
        p = values[1:].reshape(-1,2)
        assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all() and len(np.unique(p,axis=0))>=3
        assert abs((p[:,0]*np.roll(p[:,1],1) - p[:,1]*np.roll(p[:,0],1)).sum()) > 0
        rows.append(tuple(p.ravel()))
    assert len(rows)>0 and len(rows)==len(set(rows))
    return len(rows)


def main():
    release = json.loads((OUT/'release.json').read_text(encoding='utf-8-sig'))
    assert release['sha']==REVISION and release['cardData']['license']=='mit'
    commit = subprocess.run(['git','-C',str(SOURCE),'rev-parse','HEAD'],capture_output=True,check=True,text=True).stdout.strip()
    assert commit==REVISION
    coco = json.loads((SOURCE/'instances_default.json').read_text(encoding='utf-8-sig'))
    names = [PurePosixPath(i['file_name']).stem for i in coco['images']]
    assert len(set(names))==len(names)
    export = dict(zip(names,coco['images']))
    counts = Counter(r['image_id'] for r in coco['annotations'])
    rois = {}
    for partition in ('train','val','test'):
        for line in (SOURCE/f'{partition}.txt').read_text(encoding='utf-8-sig').splitlines():
            if line.strip():
                roi = PurePosixPath(line.strip().replace('\\','/')).stem
                assert roi not in rois
                rois[roi]=partition
    img = {p.stem:p for p in (SOURCE/'data/images').glob('*.png')}
    ann = {p.stem:p for p in (SOURCE/'data/labels').glob('*.txt')}
    train = pd.read_csv(SAMS/'manifest.csv',usecols=['ROI','pixel_hash'])
    train_id, train_pixels = set(train.ROI), set(train.pixel_hash)
    good, skipped = [], []
    for roi in sorted(set(img)|set(ann)):
        try:
            stamp = STAMP.fullmatch(roi)
            assert stamp is not None, 'Unparseable ROI'
            day = datetime.strptime(stamp['day'],'%Y%m%d').date().isoformat()
            file, labels, original = img[roi],ann[roi],export[roi]
            y = polygons(labels.read_text(encoding='utf-8-sig'))
            assert y==counts[original['id']], 'YOLO count differs from COCO'
            with Image.open(file) as image:
                pixels = np.asarray(image)
            assert pixels.ndim==2 and pixels.dtype==np.uint8 and min(pixels.shape)>=3, 'Expected native 8-bit grayscale'
            assert pixels.shape==(original['height'],original['width']), 'Image dimensions differ from COCO'
            pixel_hash=hashlib.sha256(repr(pixels.shape).encode()+pixels.tobytes()).hexdigest()
            assert roi not in train_id and pixel_hash not in train_pixels, 'Scottish overlap'
            good.append((roi,day,stamp['device'],rois[roi],y,file.relative_to(SOURCE).as_posix(),pixels.shape[1],
                         pixels.shape[0],pixel_hash,digest(labels)))
        except (AssertionError, KeyError, ValueError, OSError) as error:
            skipped.append((roi, str(error) or type(error).__name__))
    cols = ['ROI','day','instrument','published_split','count','image','width','height','pixel_sha256','annotation_sha256']
    rows = pd.DataFrame(good,columns=cols)
    duplicate = rows.pixel_sha256.duplicated(keep=False)
    skipped.extend((r,'Duplicate pixels') for r in rows.ROI[duplicate])
    rows = rows.loc[~duplicate].copy()
    assert rows.ROI.is_unique and rows.pixel_sha256.is_unique
    rows.to_csv(OUT/'manifest.csv',index=False)
    pd.DataFrame(skipped,columns=['ROI','reason']).to_csv(OUT/'exclusions.csv',index=False)
    support = rows.groupby('instrument').agg(images=('ROI','size'),dates=('day','nunique'),min_count=('count','min'),max_count=('count','max'))
    info = {'release': REVISION,'license':'MIT','candidate_pngs':len(img),'candidate_polygon_files':len(ann),
            'scored':len(rows),'dates':rows.day.nunique(),'excluded':len(skipped),'device_support':support.to_dict(orient='index'),
            'manifest_sha256':digest(OUT/'manifest.csv'),'coco_sha256':digest(SOURCE/'instances_default.json'),
            'passes':bool(len(rows)>=100 and rows.day.nunique()>=10)}
    (OUT/'audit.json').write_text(json.dumps(info,indent=2,allow_nan=False),encoding='utf-8')
    print(info,flush=True)


if __name__=='__main__':
    main()
