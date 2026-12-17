"""Check whether mixed-training results depend on any one acquisition month."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

OUT = Path(__file__).resolve().parent
PRIOR = OUT.parent/'065_multisite_calibration'


def month_keys(values):
    calendar = values.str.split('|',regex=False).str[0].str.replace('-','',regex=False)
    assert calendar.str.fullmatch(r'\d{8}').all()
    return pd.to_datetime(calendar,format='%Y%m%d',errors='raise').dt.strftime('%Y-%m')


def main():
    old = json.loads((PRIOR/'metrics.json').read_text())
    stats = {}
    for site in ('whoi','smhi','redsea'):
        rows = pd.read_csv(PRIOR/f'{site}_predictions.csv', dtype={'day':str})
        rows['month'] = month_keys(rows.day)
        scores = []
        labels = rows.label.unique()
        for mode in ('concept','image'):
            base = f'{mode}_{"whoi" if site=="whoi" else "med"}'
            test = f'{mode}_mixed'
            original = old[site]['scores'][test]['delta']
            for month in ['none',*sorted(rows.month.unique())]:
                kept = rows.loc[rows.month.ne(month)]
                if kept.label.nunique()!=len(labels):
                    scores.append({'arm':mode,'removed_month':month,'removed_rows':len(rows)-len(kept),'delta':None})
                    continue
                delta = f1_score(kept.label,kept[test],labels=labels,average='macro') - f1_score(
                    kept.label,kept[base],labels=labels,average='macro')
                if month=='none':
                    assert np.isclose(delta,original)
                scores.append({'arm':mode,'removed_month':month,'removed_rows':len(rows)-len(kept),'delta':delta})
        details = pd.DataFrame(scores)
        details.to_csv(OUT/f'{site}_leave_month_out.csv',index=False)
        stats[site] = {'months':int(rows.month.nunique()),'arms':{}}
        for arm, g in details.loc[details.removed_month.ne('none')].groupby('arm'):
            valid = g.dropna(subset=['delta'])
            stats[site]['arms'][arm] = {'min':float(valid.delta.min()),'max':float(valid.delta.max()),
                                        'incomplete':int(len(g)-len(valid)), 'positive':int(valid.delta.gt(0).sum())}
    (OUT/'metrics.json').write_text(json.dumps(stats,indent=2,allow_nan=False),encoding='utf-8')
    print(stats,flush=True)


if __name__=='__main__':
    main()
