"""Fixed candidate grid and training-only preprocessing."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from data_utils import SEED, CAT

CANDIDATES = {
    'logistic': [{'C': .1}, {'C': 1.0}],
    'forest': [{'min_samples_leaf': 3}, {'min_samples_leaf': 10}],
    'boosting': [{'max_leaf_nodes': 7}, {'max_leaf_nodes': 15}],
}
LABELS = {'logistic': 'Logistic regression', 'forest': 'Random forest', 'boosting': 'Gradient boosting'}

def make_pipeline(columns, family, params):
    cat = [c for c in CAT if c in columns]
    num = [c for c in columns if c not in cat]
    prep = ColumnTransformer([
        ('numeric', StandardScaler(), num),
        ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat)])
    if family == 'logistic':
        model = LogisticRegression(max_iter=3000, random_state=SEED, **params)
    elif family == 'forest':
        model = RandomForestClassifier(n_estimators=200, max_features='sqrt', n_jobs=2, random_state=SEED, **params)
    elif family == 'boosting':
        model = HistGradientBoostingClassifier(max_iter=150, learning_rate=.08, l2_regularization=1.,
                                              early_stopping=False, random_state=SEED, **params)
    else:
        raise ValueError(family)
    return Pipeline([('prepare', prep), ('model', model)])

def choose_threshold(y, probability):
    grid = np.round(np.linspace(.05, .95, 91), 2)
    scores = np.array([f1_score(y, probability >= t, zero_division=0) for t in grid])
    # Deterministic tie-break: prefer the higher threshold.
    return float(grid[np.flatnonzero(scores == scores.max())[-1]])
