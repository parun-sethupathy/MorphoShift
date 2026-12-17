"""Describe WHOI errors and test common support using saved run outputs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
WHOI = RUNS / '052_whoi_confirmation'
RED = RUNS / '045_external_redsea'
MED = RUNS / '048_measurement_workflow'
MEASURES = ['Area', 'Eccentricity', 'Solidity', 'numBlobs', 'MinorAxisLength', 'Extent']
LOG = {'Area', 'numBlobs', 'MinorAxisLength'}
DEVICES = ['IFCB1', 'IFCB5']


def flags(frame, groups):
    return frame.assign(correct=frame.noise.eq(frame.label), outside=~frame.noise.isin(groups))


def summarize(frame, keys):
    return frame.groupby(keys).agg(images=('label', 'size'), days=('day', 'nunique'),
                                   recall=('correct', 'mean'), outside=('outside', 'mean')).reset_index()


def compare_devices(frame, keys):
    rows = summarize(frame, [*keys, 'instrument'])
    counts = rows.pivot(index=keys, columns='instrument', values=['images', 'days'])
    usable = counts['images'].ge(10).all(axis=1) & counts['days'].ge(5).all(axis=1)
    keep = counts.loc[usable].index
    supported = rows.set_index(keys).loc[keep].reset_index()
    if supported.empty:
        return rows, {'cells': 0}
    arrays = supported.pivot(index=keys, columns='instrument', values=['images', 'recall', 'outside'])
    n = arrays['images'][DEVICES].to_numpy()
    common = n.sum(1) / n.sum()
    result = {'cells': len(arrays), 'images': n.sum(0).astype(int).tolist()}
    for metric in ('recall', 'outside'):
        rates = arrays[metric][DEVICES].to_numpy()
        observed = (n * rates).sum(0) / n.sum(0)
        standardized = common @ rates
        result[metric] = {'observed': observed.tolist(), 'standardized': standardized.tolist(),
                          'raw_difference': float(observed[0] - observed[1]),
                          'standardized_difference': float(standardized[0] - standardized[1])}
    return rows, result


def compare_measurements(whoi, red):
    scale = json.loads((MED / 'metrics.json').read_text())['med']['measurements']
    records = []
    for key in sorted(whoi.label.unique()):
        a = whoi.loc[whoi.label.eq(key), MEASURES].dropna()
        b = red.loc[red.label.eq(key), MEASURES].dropna()
        for name in MEASURES:
            x, y = a[name], b[name]
            normalizer = scale[name]['fit_iqr']
            if name in LOG:
                x, y = np.log1p(x), np.log1p(y)
            records.append({'label': key, 'concept': name, 'whoi_n': len(x), 'red_sea_n': len(y),
                            'whoi_p25': x.quantile(.25), 'whoi_median': x.median(), 'whoi_p75': x.quantile(.75),
                            'red_sea_p25': y.quantile(.25), 'red_sea_median': y.median(), 'red_sea_p75': y.quantile(.75),
                            'median_difference_iqr': (x.median()-y.median())/normalizer})
    return pd.DataFrame(records)


def main():
    cohort = pd.read_csv(WHOI / 'manifest.csv')
    predictions = pd.read_csv(WHOI / 'clean_predictions.csv')
    reference = pd.read_csv(WHOI / 'measurements.csv')
    assert len(cohort) == 2500 and cohort.ROI.is_unique and cohort.ROI.equals(reference.ROI)
    keys = ['ROI', 'label', 'day']
    pd.testing.assert_frame_equal(cohort[keys], predictions[keys])
    groups = sorted(cohort.label.unique())
    whoi = flags(cohort.merge(predictions, on=keys, validate='one_to_one').merge(
        reference, on='ROI', validate='one_to_one'), groups)
    red = pd.read_csv(RED / 'audit_manifest.csv')
    for column in ('day', 'label', 'image'):
        assert red[column].equals(pd.read_csv(RED / 'clean_predictions.csv', usecols=[column])[column])
    red['noise'] = pd.read_csv(RED / 'clean_predictions.csv', usecols=['noise']).noise
    red = flags(red, groups)
    assert len(red) == 3111 and red.image.is_unique
    whoi['quarter'] = pd.to_datetime(whoi.day).dt.quarter
    whoi['year'] = pd.to_datetime(whoi.day).dt.year
    main_devices = whoi.loc[whoi.instrument.isin(DEVICES)]
    matched = {}
    for name, fields in [('label', ['classname']), ('season', ['classname', 'quarter']),
                         ('year_season', ['classname', 'year', 'quarter'])]:
        rows, matched[name] = compare_devices(main_devices, fields)
        rows.to_csv(OUT / f'device_{name}_support.csv', index=False)
    outcomes = pd.concat((summarize(whoi, ['label']).assign(collection='WHOI'),
                          summarize(red, ['label']).assign(collection='Red Sea')))
    outcomes.to_csv(OUT / 'collection_recall.csv', index=False)
    summarize(whoi, ['label', 'classname']).to_csv(OUT / 'whoi_publisher_labels.csv', index=False)
    summarize(whoi, ['instrument']).to_csv(OUT / 'whoi_instruments.csv', index=False)
    compare_measurements(whoi, red).to_csv(OUT / 'measurement_shift.csv', index=False)
    confusion = whoi.groupby(['label', 'noise']).size().rename('images').reset_index()
    confusion.to_csv(OUT / 'whoi_confusions.csv', index=False)
    day_sets = [set(main_devices.loc[main_devices.instrument.eq(device), 'day']) for device in DEVICES]
    result = {'devices': DEVICES, 'shared_calendar_dates': len(day_sets[0] & day_sets[1]),
              'matched': matched, 'criteria': {'min_images_per_device_cell': 10, 'min_dates_per_device_cell': 5},
              'whoi_crops': len(whoi), 'red_sea_crops': len(red), 'protected_tests_scored': False}
    (OUT / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
