"""Check source isolation, the inactive gate identity, and the saved scores."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

HERE=Path(__file__).resolve().parent


def main():
    m=pd.read_csv(HERE/'manifest.csv')
    frozen=pd.read_csv(HERE.parent/'007_day_group_baseline/split_manifest.csv',usecols=['ROI','role','day_group'])
    original=m.merge(frozen,on=['ROI','day_group'],validate='one_to_one',suffixes=('_pilot','_original'))
    assert len(original)==len(m)==27385 and original.role_original.eq('train').all()
    assert m.groupby('day_group').role.nunique().eq(1).all()
    c=json.loads((HERE/'config.json').read_text())
    for name,role in (('augmentation_roi','fit'),('threshold_roi','fit'),('calibration_roi','calibration')):
        assert set(c[name])<=set(m.loc[m.role.eq(role),'ROI'])
    assert len(set(c['augmentation_roi']))==5000 and len(set(c['calibration_roi']))==768
    score_ids=m.loc[m.role.eq('scoring'),'ROI'].tolist()
    final=json.loads((HERE/'metrics.json').read_text())
    for mode,record in final['modes'].items():
        p=pd.read_csv(HERE/f'{mode}_predictions.csv')
        assert p.ROI.tolist()==score_ids and len(p)==7790
        with np.load(HERE/f'{mode}_calibration.npz',allow_pickle=False) as cal:
            assert set(cal.files)=={'ROI','features','raw','filtered','flags'}
            assert cal['ROI'].tolist()==c['calibration_roi']
            assert bool(cal['flags'].mean()>=.8)==record['triggered']
        for name,scores in record['scores'].items():
            assert abs(f1_score(p['class'],p[name],average='macro')-scores['macro_f1'])<1e-12
            assert abs(accuracy_score(p['class'],p[name])-scores['accuracy'])<1e-12
        if not record['triggered']:
            assert p.fixed_filter.equals(p.gated_alignment) and p.fixed_filter.equals(p.gated_noise_trained)
    print('PASS: disjoint training-role days, unlabeled calibration, inactive-gate replay and exact scores')


if __name__=='__main__':
    main()
