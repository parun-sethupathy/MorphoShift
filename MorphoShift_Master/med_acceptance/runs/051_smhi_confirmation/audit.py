"""Check eligibility of the frozen SMHI common-label slice before inference."""

import hashlib
import json
from pathlib import Path
import re
import zipfile

import pandas as pd

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
GROUPS = {
    'Chaetoceros_spp': (
        'Chaetoceros_affinis', 'Chaetoceros_castracanei', 'Chaetoceros_cf_peruvianus',
        'Chaetoceros_contortus', 'Chaetoceros_curvisetus_Chaetoceros_debilis',
        'Chaetoceros_danicus', 'Chaetoceros_debilis', 'Chaetoceros_didymus',
        'Chaetoceros_laciniosus', 'Chaetoceros_similis', 'Chaetoceros_spp_chain',
        'Chaetoceros_spp_single', 'Chaetoceros_wighamii',
    ),
    'Pyramimonas_spp': ('Pyramimonas_longicauda', 'Pyramimonas_spp_small'),
    'Leptocylindrus_spp': ('Leptocylindrus_danicus', 'Leptocylindrus_danicus_Leptocylindrus_minimus',
                          'Leptocylindrus_minimus'),
    'Thalassionema_spp': ('Thalassionema_nitzschioides',),
    'Proboscia_spp._Rhizosolenia_spp': ('Proboscia_alata', 'Rhizosolenia_hebetata_f_semispina',
                                        'Rhizosolenia_imbricata', 'Rhizosolenia_spp', 'Rhizosolenia_styliformis'),
}


def main():
    meta = json.loads((OUT/'figshare_v7.json').read_text(encoding='utf-8-sig'))
    info = next(f for f in meta['files'] if f['name'] == 'smhi_ifcb_annotated_images.zip')
    path = OUT/info['name']
    with path.open('rb') as f:
        md5 = hashlib.file_digest(f,'md5').hexdigest()
    assert meta['doi'] == '10.17044/scilifelab.25883455.v7' and meta['license']['name'] == 'CC BY 4.0'
    assert md5 == info['computed_md5'] and path.stat().st_size == info['size']
    mapping = {folder: group for group, folders in GROUPS.items() for folder in folders}
    rows, all_rois = [], []
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            folder, _, file = member.rpartition('/')
            if not file.endswith('.png'):
                continue
            roi = file.removesuffix('.png')
            all_rois.append(roi)
            if folder in mapping:
                day, device = re.fullmatch(r'D(\d{8})T\d{6}_(IFCB\d+)_\d+', roi).groups()
                rows.append((roi, day, device, folder, mapping[folder], member))
    med = set(pd.read_csv(RUNS/'008_image_pilot/feature_index.csv', usecols=['ROI']).ROI)
    redsea = set(pd.read_csv(RUNS/'045_external_redsea/audit_manifest.csv', usecols=['image']).image.str.removesuffix('.png'))
    frame = pd.DataFrame(rows,columns=['ROI','day','instrument','folder','class','path'])
    duplicate = set(pd.Series(all_rois)[pd.Series(all_rois).duplicated(keep=False)])
    flags = {'duplicate_ID':frame.ROI.isin(duplicate),
             'Med_overlap':frame.ROI.isin(med),'Red_Sea_overlap':frame.ROI.isin(redsea)}
    kept = frame.loc[~pd.DataFrame(flags).any(axis=1)].sort_values('ROI')
    groups = {k:{'images':int(len(d)),'days':int(d.day.nunique()),'instruments':sorted(d.instrument.unique()),
                 'pass':bool(len(d)>=50 and d.day.nunique()>=10)} for k,d in kept.groupby('class')}
    assert set(groups)==set(GROUPS)
    result = {'license':meta['license']['name'],'archive_md5':md5,'all_pngs':len(all_rois),
              'candidate_rows':len(frame),'eligible_rows':len(kept),
              'exclusions':{k:int(v.sum()) for k,v in flags.items()},'groups':groups,
              'passed':all(v['pass'] for v in groups.values()),'inference_started':False}
    kept.to_csv(OUT/'eligible_inventory.csv',index=False)
    (OUT/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
