"""Run the provisional 23-concept candidate on a local image."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
sys.path.insert(0,str(RUNS/'034_inference'))
spec=importlib.util.spec_from_file_location('frozen_baseline_inference',RUNS/'034_inference/predict.py')
baseline=importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)
from stress import symmetry


def predict(image):
    _,names,*pipeline=baseline.load_model()
    head=joblib.load(HERE/'selected_ebm.joblib')
    declared=json.loads((HERE/'config.json').read_text())['schema']
    if list(head.feature_names_in_)!=declared or names!=declared[:19]:
        raise ValueError('Candidate and baseline concept schemas do not match')
    gray=image.convert('L')
    vector=np.column_stack((baseline.live([gray],*pipeline),symmetry(gray)[None]))
    if vector.shape!=(1,23) or not np.isfinite(vector).all():
        raise ValueError('Invalid concept vector')
    logits=head.decision_function(vector)[0]
    term_scores=head.eval_terms(vector)[0]
    np.testing.assert_allclose(term_scores.sum(axis=0)+head.intercept_,logits,atol=1e-8)
    best=int(logits.argmax())
    return {'status':'provisional Med development candidate','prediction':str(head.classes_[best]),
            'concept_values_model_units':dict(zip(declared,vector[0].tolist())),
            'logit':float(logits[best]),'intercept':float(head.intercept_[best]),
            'terms_for_predicted_class':dict(zip(head.term_names_,term_scores[:,best].tolist()))}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('image',type=Path)
    args=parser.parse_args()
    with Image.open(args.image) as image:
        print(json.dumps(predict(image),indent=2,allow_nan=False))
