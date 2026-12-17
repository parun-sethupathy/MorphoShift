"""Explain the exact five-class linear margins in the Finnish comparison."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from audit import digest

OUT=Path(__file__).resolve().parent
PRIOR=OUT.parent/'044_noise_robustness'


def contrast(head, x, target, rival, center):
    scale, affine=head.steps[0][1],head.steps[1][1]
    raw=head.decision_function(x)
    weights=(affine.coef_[target]-affine.coef_[rival])/scale.scale_
    terms=(x-center)*weights
    anchor=affine.intercept_[target]-affine.intercept_[rival]+np.sum((center-scale.mean_)*weights,axis=1)
    margin=raw[:,target]-raw[np.arange(len(x)),rival]
    np.testing.assert_allclose(terms.sum(1)+anchor,margin,atol=1e-7,rtol=1e-7)
    return margin,terms,anchor


def main():
    frozen=json.loads((OUT/'frozen.json').read_text())
    assert digest(OUT/'class_heads.joblib')==frozen['heads_sha256']
    names=json.loads((PRIOR/'config.json').read_text())['schema']
    model=joblib.load(OUT/'class_heads.joblib')
    rows=pd.read_csv(OUT/'predictions.csv')
    single=rows.folder.eq('Chaetoceros_spp_single')
    with np.load(OUT/'features.npz',allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['ROI'],rows.ROI)
        concept=saved['concept'].astype(np.float64)
    x=concept[single]
    center=np.median(concept,axis=0)
    classes=np.asarray(frozen['output_groups'])
    c=np.flatnonzero(classes=='Chaetoceros_spp').item()
    others=np.flatnonzero(classes!='Chaetoceros_spp')
    changes=[]
    for seed in range(42,47):
        med,mixed=(model[f'concept_{arm}_{seed}'] for arm in ('med','mixed'))
        assert np.array_equal(med.classes_,classes) and np.array_equal(mixed.classes_,classes)
        rivals=others[med.decision_function(x)[:,others].argmax(1)]
        before,med_terms,med_anchor=contrast(med,x,c,rivals,center)
        after,mixed_terms,mixed_anchor=contrast(mixed,x,c,rivals,center)
        delta=mixed_terms-med_terms
        anchor=mixed_anchor-med_anchor
        np.testing.assert_allclose(delta.sum(1)+anchor,after-before,atol=1e-7,rtol=1e-7)
        changes.append(pd.DataFrame(delta,columns=names).assign(ROI=rows.loc[single,'ROI'].to_numpy(),seed=seed,
                       rival=classes[rivals], margin_before=before, margin_after=after, reference_shift=anchor))
    detail=pd.concat(changes,ignore_index=True)
    detail.to_csv(OUT/'single_chaetoceros_margin_terms.csv',index=False)
    head=pd.Series(detail[names].mean()).sort_values(ascending=False)
    p=rows.loc[single]
    fixed=int((p.concept_med.ne(p.label)&p.concept_mixed.eq(p.label)).sum())
    broken=int((p.concept_med.eq(p.label)&p.concept_mixed.ne(p.label)).sum())
    answer={'pairs':len(detail),'fixed':fixed,'broken':broken,'mean_margin_delta':float((detail.margin_after-detail.margin_before).mean()),
            'mean_at_reference':float(detail.reference_shift.mean()),'mean_named_terms':head.to_dict(),
            'reference':'Median on the 892 SYKE images, used only to center the post-hoc explanation.'}
    (OUT/'head_trace.json').write_text(json.dumps(answer,indent=2,allow_nan=False),encoding='utf-8')
    print({k:v for k,v in answer.items() if k!='mean_named_terms'},flush=True)
    print(head.head(5),flush=True)


if __name__=='__main__':
    main()
