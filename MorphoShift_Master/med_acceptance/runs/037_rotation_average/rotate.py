"""Choose rotated-view averaging on source validation before any development score."""

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision.models import Swin_T_Weights
import torch

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
sys.path.insert(0,str(RUNS / '031_capture_stress'))
from stress import SOURCE, SEEDS, load_inputs, live, encoder, restore, classify, metrics, write_json
from grid_models import fit_projection

ROTATIONS = {90:Image.Transpose.ROTATE_90,180:Image.Transpose.ROTATE_180,270:Image.Transpose.ROTATE_270}
VIEWS = {'half_turn':(0,180),'four_views':(0,90,180,270)}


def views(rows, angles, model, verbose=False):
    estimates = {angle:[] for angle in angles}
    with zipfile.ZipFile(SOURCE) as archive:
        for offset in range(0,len(rows),8):
            images = []
            for path in rows.archive_path.iloc[offset:offset+8]:
                with archive.open(path) as handle, Image.open(handle) as image:
                    images.append(image.convert('L'))
            for angle in angles:
                frames = [image.transpose(ROTATIONS[angle]) for image in images] if angle else images
                estimates[angle].append(live(frames,*model,local=False))
            if verbose and (offset+8)%1024 == 0:
                print('development views',offset+8,'/',len(rows),flush=True)
    return {angle:np.concatenate(blocks) for angle,blocks in estimates.items()}


def main():
    idx,x,y,train,dev,val,inner,_,head,names,classes = load_inputs()
    cfg = json.loads((RUNS/'029_concept_ensemble/frozen_selection.json').read_text())
    columns = [names.index(k) for k in cfg['enabled_specialists']]
    with np.load(RUNS/'026_concept_capacity/symmetry_cues.npz',allow_pickle=False) as saved:
        if saved['ROI'].tolist() != idx.ROI.tolist():
            raise ValueError('Cues out of order')
        cues = saved['cues'][inner]
    cue_mean, cue_std = cues.mean(axis=0), cues.std(axis=0)
    with_cues = np.column_stack((x[inner],(cues-cue_mean)/cue_std))
    base = [fit_projection(x[inner],y[inner,:16],seed,'wide','cuda',40) for seed in SEEDS]
    expert = []
    if columns:
        for seed in SEEDS:
            model = fit_projection(with_cues,y[inner][:,columns],seed,'wide','cuda',40)
            model.update(cue_mean=cue_mean,cue_std=cue_std)
            expert.append(model)
    net = encoder().features[:6].eval()
    transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
    rows = idx.loc[val].sample(n=512,random_state=42).sort_index()
    estimates = views(rows,(0,90,180,270),(net,base,expert,columns,transform))
    iqr = np.quantile(y[inner,:16],.75,axis=0)-np.quantile(y[inner,:16],.25,axis=0)
    gold = y[rows.index,:16]
    compare = {'clean':(np.abs(estimates[0]-gold)/iqr).mean(axis=0)}
    for name, angles in VIEWS.items():
        compare[name] = (np.abs(np.mean([estimates[a] for a in angles],axis=0)-gold)/iqr).mean(axis=0)
    original = compare['clean']
    passing = [k for k in VIEWS if compare[k].mean()<=.97*original.mean() and np.all(compare[k]<=1.10*original)]
    winner = min(passing,key=lambda k:compare[k].mean()) if passing else None
    write_json(OUT/'frozen_selection.json',{'winner':winner,'source_rows':len(rows),'angles':VIEWS,
               'mean_nmae':{k:float(v.mean()) for k,v in compare.items()},
               'per_concept_nmae':{k:dict(zip(names[:16],v.tolist())) for k,v in compare.items()},
               'qualification':'mean NMAE improves by 3% and no individual concept worsens by more than 10%'})
    print('source', {k:float(v.mean()) for k,v in compare.items()},'winner',winner,flush=True)
    if winner is None:
        return
    base = [restore(RUNS/f'026_concept_capacity/wider_seed{s}.pt',386,16) for s in SEEDS]
    expert = [restore(RUNS/f'029_concept_ensemble/specialist_seed{s}.pt',390,len(columns)) for s in SEEDS] if columns else []
    rows = idx.loc[dev]
    estimates = views(rows,VIEWS[winner][1:],(net,base,expert,columns,transform),verbose=True)
    with np.load(RUNS/'029_concept_ensemble/development_concepts.npz',allow_pickle=False) as saved:
        if saved['ROI'].tolist() != rows.ROI.tolist():
            raise ValueError('Development order changed')
        clean = saved['predicted']
    averaged = clean.copy()
    averaged[:,:16] = np.mean([clean[:,:16],*estimates.values()],axis=0)
    output = rows[['ROI','day_group','class']].copy()
    actual = output['class'].to_numpy()
    oracle = classify(head,y[dev])
    result = {}
    for name,vector in (('clean',clean),('averaged',averaged)):
        pred = classify(head,vector)
        output[name] = pred
        result[name] = {**metrics(actual,pred,classes), 'replacement_net':int((oracle==actual).sum()-(pred==actual).sum())}
    output.to_csv(OUT/'development_predictions.csv',index=False)
    write_json(OUT/'development_metrics.json',{'winner':winner,'comparison':result,
               'promote':result['averaged']['macro_f1']>=result['clean']['macro_f1']+.005 and
               result['averaged']['replacement_net']>=max(0,result['clean']['replacement_net']),
               'reserved_test_evaluated':False,'da_flowcam_evaluated':False})
    print('development',{k:v['macro_f1'] for k,v in result.items()},flush=True)


if __name__ == '__main__':
    main()
