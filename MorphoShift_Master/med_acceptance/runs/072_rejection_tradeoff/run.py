"""Calculate retrospective threshold trade-offs on the fixed WHOI panel."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent


def curve(k, u, field):
    assert k.ROI.is_unique and u.ROI.is_unique and set(k.ROI).isdisjoint(u.ROI)
    panels = {name:np.sort(part[field].to_numpy()) for name,part in u.groupby('panel')}
    assert len(panels)==2
    values = np.sort(k[field].to_numpy())
    levels = np.r_[np.unique(np.r_[values, *panels.values()]), np.inf]
    frame = pd.DataFrame({'threshold':levels,'known':1-np.searchsorted(values,levels)/len(values)})
    correct = np.sort(k.loc[k.correct,field].to_numpy())
    frame['correct_and_accepted'] = (len(correct)-np.searchsorted(correct,levels))/len(values)
    for panel, a in panels.items():
        frame[panel] = 1-np.searchsorted(a,levels)/len(a)
    frame['worst_panel'] = frame[list(panels)].max(axis=1)
    return frame


def main():
    conf = RUNS/'057_whoi_unknown_groups'
    dist = RUNS/'059_whoi_distance'
    sources = [(conf,key,'confidence') for key in ('concept','image')] + [
        (dist,f'{arm}_{method}','score') for arm in ('concept','image') for method in ('knn','cosine','mahalanobis')]
    report = {}
    base_ids = None
    for folder,key,field in sources:
        k,u = (pd.read_csv(folder/f'{key}_{tag}.csv') for tag in ('known','unknown'))
        assert len(k)==2499 and len(u)==674 and u.panel.value_counts().to_dict()=={'nuisance':354,'neighbor':320}
        ids = (set(k.ROI),set(u.ROI))
        if base_ids is None:
            base_ids = ids
        assert base_ids==ids
        a = curve(k,u,field)
        valid = a.loc[a.worst_panel.le(.20)]
        best = valid.loc[valid.known.idxmax()]
        upper = a.loc[a.known.ge(.90)]
        low = upper.loc[upper.worst_panel.idxmin()]
        a.to_csv(OUT/f'{key}_curve.csv',index=False)
        report[key] = {'best_known_at_20_unknown':float(best.known),
                       'all_known_correct_and_accepted':float(best.correct_and_accepted),
                       'unknown_by_panel':best[['neighbor','nuisance']].to_dict(),
                       'known_by_group':k.assign(kept=k[field].ge(best.threshold)).groupby('label').kept.mean().to_dict(),
                       'best_worst_unknown_at_90_known':float(low.worst_panel)}
        assert report[key]['all_known_correct_and_accepted']<=best.known+1e-10
        assert np.isclose(best.known,k[field].ge(best.threshold).mean())
        for panel,value in report[key]['unknown_by_panel'].items():
            assert np.isclose(value,u.loc[u.panel.eq(panel),field].ge(best.threshold).mean())
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print({k:[round(v['best_known_at_20_unknown'],4),round(v['best_worst_unknown_at_90_known'],4)]
           for k,v in report.items()},flush=True)


if __name__=='__main__':
    main()
