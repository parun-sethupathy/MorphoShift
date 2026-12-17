"""Verify paired Scottish IFCB crops and the published per-cell boxes."""

from collections import Counter
from datetime import datetime
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
from PIL import Image

OUT=Path(__file__).resolve().parent
REVISION='3c7c055aace2b556314d53f12c228500c4ae3abb'
ARCHIVE=OUT/'sams_3c7c055.zip'
ROOT=f'IFCBChainCounts-{REVISION}'
NAME=re.compile(r'D(?P<day>\d{8})T\d{6}_(?P<device>IFCB\d+)_(?P<original>\d+)')


def cells(contents):
    boxes=np.asarray([line.split() for line in contents.splitlines() if line.strip()],dtype=float)
    if boxes.ndim!=2 or boxes.shape[1]!=5 or len(boxes)==0 or not np.isfinite(boxes).all():
        raise ValueError('Empty or malformed YOLO boxes')
    if not (boxes[:,0]==0).all() or not ((boxes[:,1:]>=0)&(boxes[:,1:]<=1)).all() or not (boxes[:,3:]>0).all():
        raise ValueError('Invalid class or normalized box geometry')
    if len(np.unique(boxes,axis=0))!=len(boxes):
        raise ValueError('Duplicated boxes')
    return len(boxes)


def main():
    assert cells('0 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.3 0.3')==2
    try:
        cells('0 0.5 0.5 0.2 0')
    except ValueError:
        pass
    else:
        raise AssertionError('Zero-area box accepted')
    records, failures=[],[]
    with ZipFile(ARCHIVE) as archive:
        assert archive.comment.decode()==REVISION
        assert b'GNU AFFERO GENERAL PUBLIC LICENSE' in archive.read(f'{ROOT}/LICENSE')
        members=archive.namelist()
        assert len(members)==len(set(members))
        labels=[PurePosixPath(p) for p in members if '/labels/' in p and p.endswith('.txt')]
        images=[PurePosixPath(p) for p in members if '/images/' in p and p.endswith('.png')]
        images_by_key={(p.parts[2],p.parts[4],p.stem):p.as_posix() for p in images}
        assert len(images_by_key)==len(images)
        label_keys={(p.parts[2],p.parts[4],p.stem) for p in labels}
        assert len(labels)==len(label_keys)
        missing_train=sum(k not in label_keys for k in images_by_key if k[1] in ('train','val'))
        for label in labels:
            key=(label.parts[2],label.parts[4],label.stem)
            try:
                image=images_by_key[key]
                match=NAME.fullmatch(label.stem)
                if match is None:
                    raise ValueError('Image name lacks date or instrument')
                day=datetime.strptime(match['day'],'%Y%m%d').date().isoformat()
                count=cells(archive.read(label.as_posix()).decode('utf-8-sig'))
                with Image.open(BytesIO(archive.read(image))) as source:
                    pixels=np.array(source.convert('L'))
                if min(pixels.shape)<3:
                    raise ValueError('Unusable image dimensions')
                content=hashlib.sha256(repr(pixels.shape).encode()+pixels.tobytes()).hexdigest()
                records.append((label.stem,day,match['device'],key[0],key[1],image,label.as_posix(),count,content))
            except (ValueError,KeyError,OSError,BadZipFile) as error:
                failures.append((label.as_posix(),str(error)))
    rows=pd.DataFrame(records,columns=['ROI','day','instrument','genus','published_split','path','annotations','count','pixel_hash'])
    duplicate=rows.ROI.duplicated(keep=False)|rows.pixel_hash.duplicated(keep=False)
    rows.loc[duplicate].to_csv(OUT/'duplicates.csv',index=False)
    rows=rows.loc[~duplicate].sort_values(['day','ROI']).reset_index(drop=True)
    assert rows.ROI.is_unique and rows.pixel_hash.is_unique and rows['count'].gt(0).all()
    rows.to_csv(OUT/'manifest.csv',index=False)
    pd.DataFrame(failures,columns=['annotation_path','failure']).to_csv(OUT/'exclusions.csv',index=False)
    stats=rows.groupby('genus').agg(images=('ROI','size'),days=('day','nunique'),
        devices=('instrument','nunique'),minimum=('count','min'),maximum=('count','max'))
    with ARCHIVE.open('rb') as src:
        sha=hashlib.file_digest(src,'sha256').hexdigest()
    info={'revision':REVISION,'archive_sha256':sha,'manifest_sha256':hashlib.sha256((OUT/'manifest.csv').read_bytes()).hexdigest(),
        'annotation_files':len(labels),'excluded':len(failures),'unlabelled_train_val':missing_train,
        'unlabelled_test':sum(k not in label_keys for k in images_by_key if k[1]=='test'),
        'duplicate_rows':int(duplicate.sum()),'support':stats.to_dict(orient='index')}
    (OUT/'audit.json').write_text(json.dumps(info,indent=2,allow_nan=False),encoding='utf-8')
    print(info,flush=True)


if __name__=='__main__':
    main()
