"""Check a source-selected noise filter for the direct grid measurements."""

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from torchvision.models import Swin_T_Weights

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
sys.path.insert(0,str(RUNS / '031_capture_stress'))
from stress import SOURCE, SEEDS, load_inputs, measure, perturb, encoder, restore, live, classify, metrics, write_json

FILTERS = {'median3':ImageFilter.MedianFilter(3), 'gauss04':ImageFilter.GaussianBlur(.4),
           'gauss06':ImageFilter.GaussianBlur(.6)}


def noise_estimate(image):
    pixels = np.asarray(image).astype(np.float32) / 255
    if min(pixels.shape) < 2:
        return 0.
    hp = pixels[:-1,:-1]-pixels[:-1,1:]-pixels[1:,:-1]+pixels[1:,1:]
    r,c = [max(1,int(n*.15)) for n in hp.shape]
    border = np.concatenate((hp[:r].ravel(),hp[-r:].ravel(),hp[:, :c].ravel(),hp[:, -c:].ravel()))
    return float(np.median(np.abs(border))/(2*.67449))


def image_from(archive,path):
    with archive.open(path) as handle, Image.open(handle) as image:
        return image.convert('L')


def direct_filtered(image, threshold, name):
    return measure(image.filter(FILTERS[name]) if noise_estimate(image)>threshold else image).image_values


def main():
    idx, _, y, train, dev, _, _, _, head, names, classes = load_inputs()
    source = idx.loc[train].sample(n=512,random_state=42)
    iqr = np.quantile(y[train,16:],.75,axis=0)-np.quantile(y[train,16:],.25,axis=0)
    scores = {}
    with zipfile.ZipFile(SOURCE) as archive:
        calibration = [noise_estimate(image_from(archive,p)) for p in source.archive_path.iloc[:256]]
        threshold = float(np.quantile(calibration,.95))
        valid = source.iloc[256:]
        clean = [image_from(archive,p) for p in valid.archive_path]
        noisy = [perturb(image,roi,'noise') for image,roi in zip(clean,valid.ROI)]
        gold = y[valid.index,16:]
        err = lambda preds: float(np.mean(np.abs(np.asarray(preds)-gold)/iqr))
        scores['raw'] = {'noisy_nmae':err([measure(image).image_values for image in noisy]),'clean_nmae':0.}
        for name in FILTERS:
            scores[name] = {'noisy_nmae':err([direct_filtered(image,threshold,name) for image in noisy]),
                            'clean_nmae':err([direct_filtered(image,threshold,name) for image in clean])}
        eligible = [k for k,v in scores.items() if v['noisy_nmae']<=.8*scores['raw']['noisy_nmae'] and v['clean_nmae']<=.01]
        winner = min(eligible,key=lambda k:scores[k]['noisy_nmae']) if eligible else None
        write_json(OUT / 'frozen_selection.json',{'winner':winner,'source_measurement_errors':scores,
                   'threshold':threshold,'clean_flag_rate':float(np.mean([noise_estimate(x)>threshold for x in clean])),
                   'noise_flag_rate':float(np.mean([noise_estimate(x)>threshold for x in noisy])),
                   'rules':'20% lower noise error; clean local drift <=.01 train IQR units'})
        print('source selection',winner,scores,flush=True)
        if winner is None:
            return
        selected = idx.loc[dev].groupby('class',sort=True).sample(n=32,random_state=42).sort_index()
        config = json.loads((RUNS / '029_concept_ensemble/frozen_selection.json').read_text())
        columns = [names.index(k) for k in config['enabled_specialists']]
        net = encoder().features[:6].eval()
        transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
        base = [restore(RUNS / f'026_concept_capacity/wider_seed{s}.pt',386,16) for s in SEEDS]
        expert = [restore(RUNS / f'029_concept_ensemble/specialist_seed{s}.pt',390,len(columns)) for s in SEEDS] if columns else []
        result = {}
        for mode in ('clean','noise'):
            raw, cleaned = [], []
            for start in range(0,len(selected),8):
                rows = selected.iloc[start:start+8]
                images = [perturb(image_from(archive,row.archive_path),row.ROI,mode) for row in rows.itertuples(index=False)]
                vector = live(images,net,base,expert,columns,transform)
                raw.append(vector)
                filtered = vector.copy()
                filtered[:,16:] = [direct_filtered(image,threshold,winner) for image in images]
                cleaned.append(filtered)
            result[mode] = {}
            for key,parts in (('raw',raw),('filtered',cleaned)):
                vector = np.concatenate(parts)
                result[mode][key] = {**metrics(selected['class'],classify(head,vector),classes),
                                    'local_nmae':float((np.abs(vector[:,16:]-y[selected.index,16:])/iqr).mean())}
            print(mode,{k:v['macro_f1'] for k,v in result[mode].items()},flush=True)
    write_json(OUT / 'development_stress_metrics.json',{'winner':winner,'results':result,'synthetic':True,
               'reserved_test_evaluated':False,'da_flowcam_evaluated':False})


if __name__ == '__main__':
    main()
