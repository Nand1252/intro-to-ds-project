"""Source validation, feature construction, and chronological split definitions."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

SEED = 439
MONTHS = {'Feb': 2, 'Mar': 3, 'May': 5, 'June': 6, 'Jul': 7, 'Aug': 8, 'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12}
SOURCE_HASH = 'b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9'
CAT = ['Month', 'OperatingSystems', 'Browser', 'Region', 'TrafficType', 'VisitorType', 'Weekend']
FEATURE_SETS = ['no_pagevalues', 'with_pagevalues', 'conservative']
FOLDS = [('June_July', 5, [6, 7]), ('August_September', 7, [8, 9]), ('October', 9, [10])]

def load_data(path):
    path = Path(path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != SOURCE_HASH:
        raise ValueError('Source checksum differs from the documented UCI file. Verify the dataset before running.')
    raw = pd.read_csv(path)
    if raw.shape != (12330, 18) or raw.isna().any().any():
        raise ValueError('Unexpected dimensions or missing values.')
    if set(raw.Month) != set(MONTHS) or set(raw.Revenue.unique()) != {False, True}:
        raise ValueError('Unexpected month or outcome values.')
    numeric = raw.select_dtypes(include='number')
    if not np.isfinite(numeric.to_numpy()).all() or (numeric < 0).any().any():
        raise ValueError('Nonfinite or negative numeric values.')
    for c in ['BounceRates', 'ExitRates', 'SpecialDay']:
        if not raw[c].between(0, 1).all():
            raise ValueError('Out-of-range rate: ' + c)
    d = raw.copy()
    d.insert(0, 'session_id', np.arange(1, len(d) + 1))
    d['month_number'] = raw.Month.map(MONTHS)
    d['ProductSecondsPerPage'] = np.divide(raw.ProductRelated_Duration, raw.ProductRelated,
                                         out=np.zeros(len(raw)), where=raw.ProductRelated.to_numpy() != 0)
    # Group on the smallest feature set, never on the outcome.
    group_cols = [c for c in raw if c not in ['Revenue', 'PageValues', 'BounceRates', 'ExitRates']]
    d['feature_group'] = pd.util.hash_pandas_object(raw[group_cols], index=False).astype(str)
    d['exact_duplicate'] = raw.duplicated().astype(int)
    quality = {'raw_rows': len(raw), 'raw_columns': len(raw.columns), 'missing_cells': 0,
               'exact_duplicates_beyond_first': int(raw.duplicated().sum()),
               'source_sha256': sha, 'range_checks': 'passed',
               'months': sorted(d.month_number.unique().tolist())}
    return d, quality

def features(d, feature_set):
    exclude = {'Revenue', 'session_id', 'month_number', 'feature_group', 'exact_duplicate'}
    if feature_set != 'with_pagevalues':
        exclude.add('PageValues')
    if feature_set == 'conservative':
        exclude.update(['BounceRates', 'ExitRates'])
    if feature_set not in FEATURE_SETS:
        raise ValueError(feature_set)
    return [c for c in d.columns if c not in exclude]

def split_indices(d, cutoff, validation_months):
    train = np.flatnonzero(d.month_number.to_numpy() <= cutoff)
    valid = np.flatnonzero(d.month_number.isin(validation_months).to_numpy())
    if not len(train) or not len(valid):
        raise ValueError('Empty chronological partition.')
    if d.month_number.iloc[train].max() >= d.month_number.iloc[valid].min():
        raise AssertionError('Time order violated.')
    if not set(d.feature_group.iloc[train]).isdisjoint(d.feature_group.iloc[valid]):
        raise AssertionError('Identical feature groups cross partitions.')
    return train, valid
