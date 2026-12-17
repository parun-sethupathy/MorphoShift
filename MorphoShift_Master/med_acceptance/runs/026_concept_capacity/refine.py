"""Select concept-predictor capacity and symmetry cues using source days only."""

import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch

OUT = Path(__file__).resolve().parent
PREVIOUS = OUT.parent / '025_full_direct'
sys.path.insert(0, str(PREVIOUS))
from scale import load_inputs, SEEDS, classify, fit_projection, project, metrics, paired_interval, write_json
from extract import SOURCE, digest

OPTIONS = {'baseline': ('mlp',20,False), 'longer': ('mlp',60,False),
           'wider': ('wide',40,False), 'symmetry_cues': ('mlp',20,True)}


def symmetry(image):
    shape = tuple(max(1, round(length * 72 / max(image.size))) for length in image.size)
    gray = np.asarray(image.convert('L').resize(shape, Image.Resampling.BILINEAR), dtype=np.float32)
    background = np.median(np.concatenate((gray[0],gray[-1],gray[:,0],gray[:,-1])))
    weight = np.abs(gray - background)
    total = float(weight.sum())
    if total == 0:
        return np.zeros(4)
    h,w = weight.shape
    cy = float(np.dot(weight.sum(axis=1),np.arange(h)) / total)
    cx = float(np.dot(weight.sum(axis=0),np.arange(w)) / total)
    y = int(np.clip(round(47.5-cy),0,96-h))
    x = int(np.clip(round(47.5-cx),0,96-w))
    support = np.zeros((96,96),dtype=np.float32)
    support[y:y+h,x:x+w] = weight
    return np.array([np.abs(support - transformed).sum() / (2*total) for transformed in
                     (support[::-1,:],support[:,::-1],support[::-1,::-1],np.rot90(support))])


def main():
    index, x, y, train, dev, val, inner, _, head, names, classes = load_inputs()
    if digest(SOURCE,'md5') != '545596d0ec137e70b44cdddf5d28bec5':
        raise ValueError('Image archive MD5 changed')
    with zipfile.ZipFile(SOURCE) as archive:
        cues = []
        for i, path in enumerate(index.archive_path):
            with archive.open(path) as handle, Image.open(handle) as image:
                cues.append(symmetry(image))
            if (i+1) % 10000 == 0:
                print('symmetry cues',i+1,flush=True)
    cues = np.asarray(cues)
    if not np.isfinite(cues).all() or np.any((cues < -1e-6) | (cues > 1 + 1e-6)):
        raise ValueError('Invalid symmetry cue')
    np.savez(OUT / 'symmetry_cues.npz', ROI=index.ROI.to_numpy(dtype='U'), cues=cues)

    def features(kind, fit_mask):
        if not OPTIONS[kind][2]:
            return x
        return np.column_stack((x,(cues-cues[fit_mask].mean(axis=0))/cues[fit_mask].std(axis=0)))

    iqr = np.quantile(y[inner,:16],.75,axis=0) - np.quantile(y[inner,:16],.25,axis=0)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    scores = {}
    for kind, (mode, epochs, _) in OPTIONS.items():
        feat = features(kind, inner)
        scores[kind] = []
        for seed in SEEDS:
            model = fit_projection(feat[inner],y[inner,:16],seed,mode,device,epochs)
            error = np.abs(project(model,feat[val],device) - y[val,:16]) / iqr
            scores[kind].append(float(error.mean()))
        print(kind,scores[kind],flush=True)
        write_json(OUT / 'source_validation_partial.json',scores)
    base = np.array(scores['baseline'])
    eligible = [name for name,r in scores.items() if np.mean(r) <= .97 * base.mean() and np.sum(np.array(r) < base) >= 2]
    winner = min(eligible,key=lambda k:np.mean(scores[k])) if eligible else None
    write_json(OUT / 'frozen_selection.json', {'winner':winner,'source_validation_nmae':scores,'options':OPTIONS,
               'acceptance': '3% lower mean normalized error and 2 of 3 seeds improved',
               'source_validation_days':sorted(index.loc[val,'day_group'].unique()), 'eval_sha256':digest(Path(__file__))})
    if winner is None:
        return
    mode, epochs, has_cues = OPTIONS[winner]
    feat = features(winner,train)
    prior = pd.read_csv(PREVIOUS / 'development_predictions.csv')
    result = {'winner':winner,'seeds':{},'reserved_test_evaluated':False,'da_flowcam_evaluated':False}
    data = []
    labels = index.loc[dev,'class'].to_numpy()
    for seed in SEEDS:
        model = fit_projection(feat[train],y[train,:16],seed,mode,device,epochs)
        vector = np.column_stack((project(model,feat[dev],device),y[dev,16:]))
        rows = index.loc[dev,['ROI','class','day_group']].assign(seed=seed)
        old = prior.loc[prior.seed.eq(seed),['ROI','class','day_group','full','oracle']]
        rows = rows.merge(old,on=['ROI','class','day_group'],validate='one_to_one',how='left')
        if rows.full.isna().any() or rows.ROI.tolist() != index.loc[dev,'ROI'].tolist():
            raise ValueError('Missing or reordered baseline predictions')
        rows['selected'] = classify(head,vector)
        data.append(rows)
        before, after = rows.full.eq(labels), rows.selected.eq(labels)
        measured = rows.oracle.eq(labels)
        norm = np.quantile(y[train,:16],.75,axis=0) - np.quantile(y[train,:16],.25,axis=0)
        result['seeds'][seed] = {**metrics(labels,rows.selected,classes),
                                 'global_nmae':float((np.abs(vector[:,:16]-y[dev,:16])/norm).mean()),
                                 'corrected_vs_baseline':int((~before & after).sum()),'broken_vs_baseline':int((before & ~after).sum()),
                                 'intervention_corrected':int((~after & measured).sum()),'intervention_broken':int((after & ~measured).sum())}
        state = {**model,'network':{k:v.cpu() for k,v in model['network'].state_dict().items()}}
        if has_cues:
            state.update(cue_mean=cues[train].mean(axis=0),cue_std=cues[train].std(axis=0))
        torch.save(state,OUT / f'{winner}_seed{seed}.pt')
        np.savez(OUT / f'concepts_seed{seed}.npz', ROI=rows.ROI.to_numpy(dtype='U'), predicted=vector)
        print(seed,result['seeds'][seed]['macro_f1'],flush=True)
    predictions = pd.concat(data)
    predictions.to_csv(OUT / 'development_predictions.csv',index=False)
    result['macro_f1'] = float(np.mean([r['macro_f1'] for r in result['seeds'].values()]))
    result['paired_gain_95'] = paired_interval(predictions,'selected','full',classes)
    write_json(OUT / 'development_metrics.json',result)


if __name__ == '__main__':
    main()
