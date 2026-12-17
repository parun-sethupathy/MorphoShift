"""Run the provisional Med CBM and show its exact additive score contributions."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from torchvision.models import Swin_T_Weights

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
sys.path.insert(0,str(RUNS / '031_capture_stress'))
from stress import SEEDS, encoder, live, measure, restore
from concept_repair import LOG_FEATURES
from extract import digest
sys.path.insert(0,str(RUNS / '033_noise_filter'))
from filter import FILTERS, noise_estimate


def load_model():
    root = RUNS.parents[1]
    manifest = json.loads((HERE / 'model_manifest.json').read_text())
    for relative, expected in manifest['sha256'].items():
        artifact = (root / relative).resolve()
        if not artifact.is_relative_to(root) or digest(artifact) != expected:
            raise ValueError(f'Frozen inference artifact changed: {relative}')
    head = joblib.load(RUNS / '022_additive_tuning/selected_ebm.joblib')
    names = list(head.feature_names_in_)
    if head.interactions != 0 or len(names) != 19 or len(head.classes_) != 15:
        raise ValueError('Unexpected frozen concept head')
    cfg = json.loads((RUNS / '029_concept_ensemble/frozen_selection.json').read_text())
    columns = [names.index(k) for k in cfg['enabled_specialists']]
    net = encoder().features[:6].eval()
    transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
    base = [restore(RUNS / f'026_concept_capacity/wider_seed{s}.pt',386,16) for s in SEEDS]
    expert = [restore(RUNS / f'029_concept_ensemble/specialist_seed{s}.pt',390,len(columns)) for s in SEEDS] if columns else []
    return head,names,net,base,expert,columns,transform


def explain(head, names, vector):
    probs = head.predict_proba(vector)[0]
    logits = head.decision_function(vector)[0]
    terms = head.eval_terms(vector)[0]
    np.testing.assert_allclose(np.asarray(head.intercept_)+terms.sum(axis=0),logits,atol=1e-8)
    np.testing.assert_allclose(probs.sum(),1.,atol=1e-8)
    order = np.argsort(-probs)
    top = order[0]
    entries = []
    for k,name in enumerate(names):
        value = float(vector[0,k])
        entries.append({'concept':name, 'model_value':value, 'value':float(np.expm1(value)) if name in LOG_FEATURES else value,
                        'transform':'log1p' if name in LOG_FEATURES else 'identity',
                        'source':'estimated' if k<16 else 'calculated', 'class_logit_contribution':float(terms[k,top])})
    return {'class':str(head.classes_[top]), 'class_probability':float(probs[top]),
            'class_logit':float(logits[top]), 'class_intercept':float(head.intercept_[top]),
            'top_three':[{'class':str(head.classes_[k]),'probability':float(probs[k])} for k in order[:3]],
            'concepts':entries}


def predict_image(image, model, edit=None, denoise=False):
    head,names,net,base,expert,columns,transform = model
    gray = image.convert('L')
    global_values = live([gray],net,base,expert,columns,transform,local=False)
    grid_image = gray
    filter_applied = False
    if denoise:
        spec = json.loads((RUNS / '033_noise_filter/frozen_selection.json').read_text())
        if spec['winner'] in FILTERS and noise_estimate(gray) > spec['threshold']:
            grid_image = gray.filter(FILTERS[spec['winner']])
            filter_applied = True
    grid = measure(grid_image)
    vector = np.column_stack((global_values,grid.image_values[None]))
    original = explain(head,names,vector)
    original['grid_384'] = [{'y':int(y),'x':int(x),'valid_pixels':int(grid.areas[p,c]),
                             'local_values':dict(zip(names[16:],grid.fine_values[p,c].tolist()))}
                            for p in range(4) for c,(y,x) in enumerate(grid.coordinates[p]) if grid.areas[p,c]>0]
    result = {'status':'provisional MedPlanktonSet model', 'local_noise_filter_applied':filter_applied,
              'prediction':original}
    if edit is not None:
        key, raw = edit
        if key not in names or not np.isfinite(raw) or (key in LOG_FEATURES and raw < 0):
            raise ValueError('Invalid concept name or edit value')
        k = names.index(key)
        if k>=16 and not 0<=raw<=1:
            raise ValueError('Grid measurement edit must be in [0,1]')
        edited = vector.copy()
        edited[0,k] = np.log1p(raw) if key in LOG_FEATURES else raw
        revised = explain(head,names,edited)
        revised['concepts'][k]['source'] = 'user_edit'
        result['edit'] = {'concept':key,'value':raw,'prediction':revised}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('image',type=Path)
    parser.add_argument('--set',nargs=2,metavar=('CONCEPT','VALUE'))
    parser.add_argument('--denoise-local',action='store_true',help='Use the optional synthetic-noise pilot filter')
    args = parser.parse_args()
    edit = (args.set[0],float(args.set[1])) if args.set else None
    with Image.open(args.image) as image:
        print(json.dumps(predict_image(image,load_model(),edit,args.denoise_local),indent=2,allow_nan=False))
