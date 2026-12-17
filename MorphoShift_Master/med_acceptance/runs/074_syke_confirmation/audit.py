"""Check provenance and prespecified support without calling a model."""

from collections import Counter
from datetime import datetime
import hashlib
from io import BytesIO, RawIOBase
import json
from pathlib import Path, PurePosixPath
import re
import zipfile

import numpy as np
import pandas as pd
from PIL import Image

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
ARCHIVE = OUT / 'Syke-plankton_IFCB_2025.zip'
GROUPS = {
    'Chaetoceros_spp_chain': 'Chaetoceros_spp',
    'Chaetoceros_spp_chain2': 'Chaetoceros_spp',
    'Chaetoceros_spp_single': 'Chaetoceros_spp',
    'Pyramimonas_spp': 'Pyramimonas_spp',
    'Thalassionema_nitzschioides': 'Thalassionema_spp',
}
STAMP = re.compile(r'D(?P<day>\d{8})T\d{6}_(?P<device>IFCB\d+)[_-](?P<roi>\d{5,})', re.I)


def digest(path, algorithm='sha256'):
    with path.open('rb') as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


class ArchiveRanges(RawIOBase):
    def __init__(self, blocks, size):
        super().__init__()
        self.blocks = blocks
        self.size = size
        self.position = 0

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def read(self, length=-1):
        start = self.position
        stop = self.size if length < 0 else min(start + length, self.size)
        if start >= stop:
            return b''
        for base, block in self.blocks:
            if base <= start and stop <= base + len(block):
                self.position = stop
                return block[start-base:stop-base]
        raise OSError(f'ZIP requested an unavailable range {start}:{stop}')


def archive_source(file):
    if ARCHIVE.is_file():
        checksum = digest(ARCHIVE,'md5')
        assert ARCHIVE.stat().st_size==file['size'] and file['checksum']=='md5:'+checksum
        return ARCHIVE, {'full_md5_verified':True,'expected_md5':checksum}
    settings = json.loads((OUT/'ranges.json').read_text())
    blocks, integrity = [], []
    for entry in settings:
        p = OUT/entry['file']
        h = p.with_name(p.name+'.headers').read_text(encoding='utf-8-sig')
        start,stop = entry['start'],entry['stop']
        assert re.search(r'^HTTP/\S+ 206\b',h,flags=re.M)
        assert f'content-range: bytes {start}-{stop-1}/{file["size"]}' in h.lower().splitlines()
        block = p.read_bytes()
        assert len(block)==stop-start
        blocks.append((start,block))
        integrity.append({**entry,'sha256':hashlib.sha256(block).hexdigest()})
        if entry['group']=='directory':
            assert block==(OUT/'zip_directory_tail.bin').read_bytes()
    return ArchiveRanges(blocks,file['size']), {'full_md5_verified':False,'expected_md5':file['checksum'],
                                                'ranges':integrity}


def find_rows(names):
    rows, missing = [], []
    for member in names:
        path = PurePosixPath(member)
        if path.parent.name not in GROUPS or path.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}:
            continue
        label = GROUPS[path.parent.name]
        parsed = STAMP.search(path.stem)
        if parsed is None:
            missing.append((label, member))
            continue
        roi = parsed.group().upper().replace('-', '_')
        day = datetime.strptime(parsed['day'], '%Y%m%d').date().isoformat()
        rows.append((roi, day, parsed['device'].upper(), path.parent.name, label, member))
    return pd.DataFrame(rows, columns=['ROI','day','instrument','folder','label','path']), missing


def prior_ids():
    result = set()
    for folder, name, field in [
        ('044_noise_robustness','manifest.csv','ROI'), ('052_whoi_confirmation','manifest.csv','ROI'),
        ('057_whoi_unknown_groups','unknown.csv','ROI'), ('045_external_redsea','audit_manifest.csv','image'),
        ('051_smhi_confirmation','eligible_inventory.csv','ROI'),
    ]:
        r = pd.read_csv(RUNS/folder/name, usecols=[field])[field].str.removesuffix('.png').str.upper()
        result.update(r)
    return result


def sample(rows):
    keyed = rows.assign(order=rows.ROI.map(lambda id_: hashlib.sha256(f'42:{id_}'.encode()).hexdigest()))
    keyed = keyed.sort_values('order')
    keyed['rank'] = keyed.groupby(['label','day']).cumcount()
    return keyed.sort_values(['rank','order']).groupby('label').head(500).drop(columns=['rank','order']).sort_values('ROI')


def main():
    record = json.loads((OUT/'zenodo.json').read_text(encoding='utf-8'))
    file = next(f for f in record['files'] if f['key']==ARCHIVE.name)
    assert record['id']==17601020 and record['metadata']['license']['id']=='cc-by-4.0'
    source, acquisition = archive_source(file)
    with zipfile.ZipFile(source) as archive:
        rows, missing = find_rows(archive.namelist())
        print('Matched candidate folders',rows.folder.value_counts().to_dict(),flush=True)
        print('Undated examples',missing[:3],flush=True)
        before = rows.groupby('label').size().to_dict()
        duplicate = rows.ROI.duplicated(keep=False)
        overlap = rows.ROI.isin(prior_ids())
        clean = rows.loc[~(duplicate|overlap)].copy()
        image_hashes, failures = {}, []
        for row in clean.itertuples(index=False):
            try:
                with Image.open(BytesIO(archive.read(row.path))) as image:
                    pixels = np.asarray(image.convert('L'))
                if min(pixels.shape)<3:
                    raise ValueError('Image is too small')
                image_hashes[row.ROI] = hashlib.sha256(repr(pixels.shape).encode()+pixels.tobytes()).hexdigest()
            except (ValueError, OSError, zipfile.BadZipFile) as exc:
                failures.append((row.ROI, str(exc)))
    repeated_hashes = {h for h,count in Counter(image_hashes.values()).items() if count>1}
    distinct_ids = {k for k,h in image_hashes.items() if h not in repeated_hashes}
    clean = clean.loc[clean.ROI.isin(distinct_ids)].copy()
    support = clean.groupby('label').agg(images=('ROI','size'), dates=('day','nunique'),
                                         instruments=('instrument','nunique'))
    support = support.reindex(sorted(set(GROUPS.values())),fill_value=0)
    support['eligible'] = support.images.ge(50)&support.dates.ge(10)
    eligible = set(support.index[support.eligible])
    scored = sample(clean.loc[clean.label.isin(eligible)])
    support_after = scored.groupby('label').agg(images=('ROI','size'), dates=('day','nunique'))
    assert support_after.images.ge(50).all() and support_after.dates.ge(10).all()
    scored.to_csv(OUT/'manifest.csv',index=False)
    pd.DataFrame(missing,columns=['label','path']).to_csv(OUT/'undated.csv',index=False)
    data = {'dataset':record['metadata']['title'],'doi':record['doi'],'license':record['metadata']['license']['id'],
        'acquisition':acquisition,'manifest_sha256':digest(OUT/'manifest.csv'),
        'duplicate_roi_rows': int(duplicate.sum()),'prior_roi_overlap_rows':int(overlap.sum()),
        'duplicate_pixel_rows':len(image_hashes)-len(distinct_ids),'unreadable':failures,
        'undated':len(missing),'dated_candidates_by_group':before,'support':support.to_dict(orient='index'),
        'score_support':support_after.to_dict(orient='index'),'passes':len(eligible)>=2}
    (OUT/'audit.json').write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    print({k:v for k,v in data.items() if k!='unreadable'},flush=True)


if __name__=='__main__':
    main()
