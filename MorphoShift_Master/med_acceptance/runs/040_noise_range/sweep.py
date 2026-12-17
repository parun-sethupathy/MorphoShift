"""Check the fixed local noise filter away from its selected noise level."""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

OUT=Path(__file__).resolve().parent
RUNS=OUT.parent
sys.path.insert(0,str(RUNS/'033_noise_filter'))
from filter import direct_filtered, image_from, SOURCE, load_inputs, live, classify, metrics, write_json, noise_estimate
sys.path.insert(0,str(RUNS/'034_inference'))
from predict import load_model
from PIL import Image


def corrupted(image,roi,sigma):
    seed = int.from_bytes(hashlib.sha256(f'{roi}:severity-sweep'.encode()).digest()[:8],'little')
    pixels = np.asarray(image).astype(np.float32)/255
    pixels += np.random.default_rng(seed).normal(0,sigma,pixels.shape)
    return Image.fromarray(np.rint(np.clip(pixels,0,1)*255).astype(np.uint8))


def main():
    idx,_,y,train,dev,_,_,_,_,_,classes = load_inputs()
    rows = idx.loc[dev].groupby('class',sort=True).sample(n=32,random_state=42).sort_index()
    head,names,*model = load_model()
    spec = json.loads((RUNS/'033_noise_filter/frozen_selection.json').read_text())
    threshold,winner = spec['threshold'],spec['winner']
    iqr = np.quantile(y[train,16:],.75,axis=0)-np.quantile(y[train,16:],.25,axis=0)
    actual = y[rows.index,16:]
    result = {}
    with zipfile.ZipFile(SOURCE) as archive:
        for sigma in (.01,.03,.04):
            raw,cleaned,flagged = [],[],0
            for i in range(0,len(rows),8):
                batch = [corrupted(image_from(archive,r.archive_path),r.ROI,sigma)
                         for r in rows.iloc[i:i+8].itertuples(index=False)]
                vector = live(batch,*model)
                raw.append(vector)
                filtered = vector.copy()
                filtered[:,16:] = [direct_filtered(im,threshold,winner) for im in batch]
                flagged += sum(noise_estimate(im)>threshold for im in batch)
                cleaned.append(filtered)
            result[sigma] = {'flag_rate':flagged/len(rows)}
            for key, parts in (('raw',raw),('filtered',cleaned)):
                data = np.concatenate(parts)
                pred = classify(head,data)
                result[sigma][key] = {'macro_f1':metrics(rows['class'],pred,classes)['macro_f1'],
                                      'local_nmae':float((np.abs(data[:,16:]-actual)/iqr).mean())}
            print(sigma,result[sigma],flush=True)
    write_json(OUT/'metrics.json',{'sample_count':len(rows),'filter':winner,'unchanged_threshold':threshold,
               'results':result,'reserved_test_evaluated':False,'da_flowcam_evaluated':False})


if __name__ == '__main__':
    main()
