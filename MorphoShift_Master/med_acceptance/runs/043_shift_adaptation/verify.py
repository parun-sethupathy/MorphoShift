"""Verify the saved split and scores, then locate damage under each simulated shift."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HERE=Path(__file__).resolve().parent


def main():
    manifest=pd.read_csv(HERE/'manifest.csv')
    split=pd.read_csv(HERE.parent/'007_day_group_baseline/split_manifest.csv',usecols=['ROI','role','day_group'])
    merged=manifest.merge(split,on=['ROI','day_group'],validate='one_to_one',suffixes=('_pilot','_original'))
    assert len(merged)==len(manifest)==9598 and merged.role_original.eq('development').all()
    assert manifest.groupby('day_group').role.nunique().eq(1).all() and manifest.ROI.is_unique
    expected={role:manifest.loc[manifest.role.eq(role),'ROI'].tolist() for role in ('calibration','scoring')}
    assert not set(expected['calibration']) & set(expected['scoring'])
    with np.load(HERE/'clean_scoring_unlabeled.npz',allow_pickle=False) as saved:
        assert saved['ROI'].tolist()==expected['scoring']
        clean=saved['raw']
    report=json.loads((HERE/'metrics.json').read_text())
    head=joblib.load(HERE.parent/'042_adaptive_cbm/selected_ebm.joblib')
    diagnostic={}
    for mode,entry in report['modes'].items():
        for role in expected:
            with np.load(HERE/f'{mode}_{role}_unlabeled.npz',allow_pickle=False) as saved:
                assert set(saved.files)=={'ROI','raw','filtered','flagged'} and saved['ROI'].tolist()==expected[role]
        assert json.loads((HERE/f'{mode}_frozen_offsets.json').read_text())['scoring_rows_used_for_adaptation']==0
        result=pd.read_csv(HERE/f'{mode}_scoring_predictions.csv')
        assert result.ROI.tolist()==expected['scoring'] and result['class'].nunique()==15
        for name,metrics in entry['scores'].items():
            assert abs(f1_score(result['class'],result[name],average='macro')-metrics['macro_f1'])<1e-12
        if mode=='clean':
            continue
        with np.load(HERE/f'{mode}_scoring_unlabeled.npz',allow_pickle=False) as saved:
            shifted=saved['filtered']
        variants={'shifted':shifted,
                  'restore_clean_estimated_16':np.column_stack((clean[:,:16],shifted[:,16:])),
                  'restore_clean_calculated_7':np.column_stack((shifted[:,:16],clean[:,16:]))}
        diagnostic[mode]={k:float(f1_score(result['class'],head.predict(v),average='macro')) for k,v in variants.items()}
    (HERE/'block_restoration_diagnostic.json').write_text(json.dumps({'purpose':'privileged paired diagnostic only','macro_f1':diagnostic},indent=2),encoding='utf-8')
    print('PASS: split, absence of calibration labels, exact saved metrics. Block restoration',diagnostic)


if __name__=='__main__':
    main()
