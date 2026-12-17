"""Probe the frozen direct CBM under simulated image changes."""

import hashlib
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import torch
from torchvision.models import Swin_T_Weights

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
sys.path.insert(0,str(RUNS / '025_full_direct'))
from scale import load_inputs, SEEDS, classify, project, metrics, write_json
from extract import SOURCE, encoder
from grid_measurements import measure
sys.path.insert(0,str(RUNS / '026_concept_capacity'))
from refine import symmetry


def perturb(image, roi, mode):
    if mode == 'clean':
        return image
    if mode == 'blur':
        return image.filter(ImageFilter.GaussianBlur(radius=1))
    x = np.asarray(image).astype(np.float32) / 255
    if mode == 'brightness':
        x += .08
    else:
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(roi.encode()).digest()[:8],'little'))
        x += rng.normal(0,.02,x.shape)
    return Image.fromarray(np.rint(np.clip(x,0,1)*255).astype(np.uint8))


def prepare(image, transform):
    w,h = image.size
    corners = [image.getpixel(p) for p in ((0,0),(w-1,0),(0,h-1),(w-1,h-1))]
    side = math.ceil(max(w,h)*1.12)
    canvas = Image.new('L',(side,side),int(np.median(corners)))
    canvas.paste(image,((side-w)//2,(side-h)//2))
    return transform(canvas.convert('RGB'))


def restore(path, width, outputs):
    state = torch.load(path,weights_only=False,map_location='cpu')
    net = torch.nn.Sequential(torch.nn.Linear(width,256),torch.nn.GELU(),torch.nn.Linear(256,128),
                              torch.nn.GELU(),torch.nn.Linear(128,outputs))
    net.load_state_dict(state['network'])
    state['network'] = net.eval().cuda()
    return state


@torch.inference_mode()
def live(images, net, base, expert, columns, transform, local=True):
    batch = torch.stack([prepare(image,transform) for image in images]).cuda()
    with torch.autocast('cuda',dtype=torch.float16):
        grid = net(batch)
    embeddings = grid.float().mean((1,2)).to(device='cpu',dtype=torch.float16).numpy().astype(np.float32)
    dims = np.log1p([image.size for image in images]).astype(np.float16).astype(np.float32)
    x = np.column_stack((embeddings,dims))
    global_values = np.mean([project(model,x,'cuda') for model in base],axis=0)
    if columns:
        cues = np.stack([symmetry(image) for image in images])
        projections = [project(model,np.column_stack((x,(cues-model['cue_mean'])/model['cue_std'])),'cuda')
                       for model in expert]
        global_values[:,columns] = np.mean(projections,axis=0)
    return np.column_stack((global_values,np.stack([measure(image).image_values for image in images]))) if local else global_values


def main():
    idx, _, y, train, dev, _, _, _, head, names, classes = load_inputs()
    cfg = json.loads((RUNS / '029_concept_ensemble/frozen_selection.json').read_text())
    columns = [names.index(k) for k in cfg['enabled_specialists']]
    selected = idx.loc[dev].groupby('class',sort=True).sample(n=32,random_state=42).sort_index()
    weights = Swin_T_Weights.IMAGENET1K_V1
    net = encoder().features[:6].eval()
    transform = weights.transforms()
    base = [restore(RUNS / f'026_concept_capacity/wider_seed{s}.pt',386,16) for s in SEEDS]
    expert = [restore(RUNS / f'029_concept_ensemble/specialist_seed{s}.pt',390,len(columns)) for s in SEEDS] if columns else []
    truth = y[selected.index]
    iqr = np.quantile(y[train],.75,axis=0)-np.quantile(y[train],.25,axis=0)
    with np.load(RUNS / '029_concept_ensemble/development_concepts.npz',allow_pickle=False) as cached:
        order = {roi:i for i,roi in enumerate(cached['ROI'])}
        reference = classify(head,cached['predicted'][[order[roi] for roi in selected.ROI]])
    results = {}
    predicted = selected[['ROI','day_group','class']].copy()
    with zipfile.ZipFile(SOURCE) as archive:
        for mode in ('clean','brightness','noise','blur'):
            batches = []
            for start in range(0,len(selected),8):
                images = []
                for row in selected.iloc[start:start+8].itertuples(index=False):
                    with archive.open(row.archive_path) as handle, Image.open(handle) as img:
                        images.append(perturb(img.convert('L'),row.ROI,mode))
                batches.append(live(images,net,base,expert,columns,transform))
            vector = np.concatenate(batches)
            pred = classify(head,vector)
            if mode == 'clean':
                agreement = float((pred == reference).mean())
                if agreement < .99:
                    raise ValueError(f'Live clean predictions agree with only {agreement:.1%} of cached predictions')
            predicted[mode] = pred
            nmae = (np.abs(vector-truth)/iqr).mean(axis=0)
            results[mode] = {**metrics(selected['class'],pred,classes),'global_nmae':float(nmae[:16].mean()),
                             'local_nmae':float(nmae[16:].mean()),'concept_nmae':dict(zip(names,nmae.tolist()))}
            print(mode,{k:results[mode][k] for k in ('macro_f1','global_nmae','local_nmae')},flush=True)
    predicted.to_csv(OUT / 'paired_predictions.csv',index=False)
    write_json(OUT / 'metrics.json',{'n':len(selected),'sampling':'32 development ROIs per class, seed 42',
               'clean_cached_label_agreement':agreement,
               'perturbations':{'brightness':'add .08 on [0,1]','noise':'Gaussian SD .02 on [0,1]', 'blur':'PIL radius 1 px'},
               'results':results,'purpose':'synthetic sensitivity diagnostic, no configuration selection',
               'reserved_test_evaluated':False,'da_flowcam_evaluated':False})


if __name__ == '__main__':
    main()
