"""Two-stage final experiment: freeze development choices, then evaluate December."""
from pathlib import Path
from datetime import datetime, timezone
import json, hashlib, sqlite3, platform, time
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.metrics import average_precision_score
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits
from data_utils import load_data, features, split_indices, FEATURE_SETS, FOLDS, SEED
from modeling import CANDIDATES, make_pipeline, choose_threshold
from evaluation import metrics, bootstrap


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2), encoding='utf-8')


def prepare(root, output):
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'frozen_plan.json').exists():
        print('A frozen plan already exists; preparation skipped. Use a new --output folder for an exact reproduction.', flush=True)
        return
    started = time.monotonic()
    d, quality = load_data(root / 'data/online_shoppers_intention.csv')
    train, valid = split_indices(d, 10, [11])
    y = d.Revenue.astype(int)
    model_dir = output / 'models'; model_dir.mkdir(exist_ok=True)
    cv_rows, candidates = [], []
    # 3 feature sets x 3 families x 2 settings x 3 chronological folds = 54 fits.
    with threadpool_limits(limits=2):
        for fs in FEATURE_SETS:
            cols = features(d, fs)
            for family, options in CANDIDATES.items():
                for setting, params in enumerate(options):
                    values = []
                    for fold, cutoff, months in FOLDS:
                        tr, va = split_indices(d, cutoff, months)
                        pipe = make_pipeline(cols, family, params)
                        pipe.fit(d.iloc[tr][cols], y.iloc[tr])
                        ap = float(average_precision_score(y.iloc[va], pipe.predict_proba(d.iloc[va][cols])[:, 1]))
                        values.append(ap)
                        cv_rows.append(dict(feature_set=fs, model=family, setting=setting,
                                            parameters=json.dumps(params), fold=fold, train_n=len(tr),
                                            validation_n=len(va), validation_prevalence=float(y.iloc[va].mean()), ap=ap))
                    mean = float(np.mean(values))
                    candidates.append(dict(feature_set=fs, model=family, setting=setting,
                                           parameters=params, mean_cv_ap=mean))
                    print(f'CV {fs:16} {family:8} setting={setting} mean AP={mean:.4f}', flush=True)
        pd.DataFrame(cv_rows).to_csv(output / 'rolling_validation.csv', index=False)
        write_json(output / 'candidate_scores.json', candidates)
        specifications = []
        for fs in FEATURE_SETS:
            cols = features(d, fs)
            for family in CANDIDATES:
                eligible = [x for x in candidates if x['feature_set'] == fs and x['model'] == family]
                best = sorted(eligible, key=lambda x: (-x['mean_cv_ap'], x['setting']))[0]
                pipe = make_pipeline(cols, family, best['parameters'])
                pipe.fit(d.iloc[train][cols], y.iloc[train])
                vp = pipe.predict_proba(d.iloc[valid][cols])[:, 1]
                threshold = choose_threshold(y.iloc[valid], vp)
                eid = fs + '__' + family
                joblib.dump(pipe, model_dir / (eid + '.joblib'))
                pd.DataFrame({'session_id': d.session_id.iloc[valid], 'probability': vp}).to_csv(output / (eid + '_november.csv'), index=False)
                specifications.append({**best, 'experiment_id': eid, 'features': cols,
                                       'threshold': threshold, 'train_n': len(train), 'validation_n': len(valid),
                                       'validation_metrics': metrics(y.iloc[valid], vp, threshold),
                                       'model_file': str(Path('models') / (eid + '.joblib'))})
        # Choose the primary family without PageValues solely using rolling CV.
        primary = sorted([s for s in specifications if s['feature_set'] == 'no_pagevalues'],
                         key=lambda s: (-s['mean_cv_ap'], s['model']))[0]
        primary_id = primary['experiment_id']
        # Register duplicate-removal sensitivity before seeing December scores.
        tr_unique = train[d.exact_duplicate.iloc[train].to_numpy() == 0]
        va_unique = valid[d.exact_duplicate.iloc[valid].to_numpy() == 0]
        pipe = make_pipeline(primary['features'], primary['model'], primary['parameters'])
        pipe.fit(d.iloc[tr_unique][primary['features']], y.iloc[tr_unique])
        vp = pipe.predict_proba(d.iloc[va_unique][primary['features']])[:, 1]
        threshold = choose_threshold(y.iloc[va_unique], vp)
        eid = 'deduplicated__' + primary['model']
        joblib.dump(pipe, model_dir / (eid + '.joblib'))
        specifications.append({**primary, 'experiment_id': eid, 'feature_set': 'deduplicated_no_pagevalues',
                               'threshold': threshold, 'train_n': len(tr_unique), 'validation_n': len(va_unique),
                               'validation_metrics': metrics(y.iloc[va_unique], vp, threshold),
                               'model_file': str(Path('models') / (eid + '.joblib'))})
        # Interpret primary model on validation only, avoiding test-guided feature selection.
        primary_pipe = joblib.load(model_dir / (primary_id + '.joblib'))
        imp = permutation_importance(primary_pipe, d.iloc[valid][primary['features']], y.iloc[valid],
                                     scoring='average_precision', n_repeats=5, random_state=SEED, n_jobs=1)
        pd.DataFrame({'feature': primary['features'], 'ap_drop_mean': imp.importances_mean,
                      'ap_drop_sd': imp.importances_std}).sort_values('ap_drop_mean', ascending=False).to_csv(output / 'validation_importance.csv', index=False)
    frozen = {'protocol': 'three rolling CV folds through October; November threshold validation; December final test',
              'seed': SEED, 'folds': FOLDS, 'training_cutoff': 10, 'threshold_validation_month': 11, 'test_month': 12,
              'threshold_grid': '0.05 to 0.95 step 0.01; maximize F1; higher cutoff wins ties',
              'source_sha256': quality['source_sha256'], 'primary_experiment': primary_id,
              'primary_family': primary['model'], 'training_prevalence': float(y.iloc[train].mean()),
              'specifications': specifications, 'bootstrap_repetitions': 1000,
              'created_utc': datetime.now(timezone.utc).isoformat(), 'prepare_seconds': time.monotonic() - started,
              'software': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': sklearn.__version__}}
    # Hash the artifacts used to produce final predictions.
    frozen['model_sha256'] = {s['experiment_id']: hashlib.sha256((output / s['model_file']).read_bytes()).hexdigest() for s in specifications}
    write_json(output / 'data_quality.json', quality)
    write_json(output / 'frozen_plan.json', frozen)
    print('FROZEN before December evaluation. Primary model:', primary_id, flush=True)


def create_database(output, d, plan):
    path = output / 'final.sqlite'
    if path.exists():
        path.unlink()  # Generated final database only; original/interim database is untouched.
    conn = sqlite3.connect(path)
    conn.execute('PRAGMA foreign_keys=ON')
    definitions = []
    for col in d:
        dtype = 'INTEGER' if pd.api.types.is_integer_dtype(d[col]) or pd.api.types.is_bool_dtype(d[col]) else ('REAL' if pd.api.types.is_float_dtype(d[col]) else 'TEXT')
        definitions.append('"' + col + '" ' + dtype + (' PRIMARY KEY' if col == 'session_id' else ''))
    conn.execute('CREATE TABLE sessions (' + ','.join(definitions) + ')')
    d.to_sql('sessions', conn, if_exists='append', index=False)
    conn.executescript('''
      CREATE TABLE experiments(experiment_id TEXT PRIMARY KEY, feature_set TEXT, model TEXT,
        parameters TEXT, threshold REAL, cv_ap REAL, ap REAL, precision REAL, recall REAL, f1 REAL,
        accuracy REAL, brier REAL, tn INTEGER, fp INTEGER, fn INTEGER, tp INTEGER);
      CREATE TABLE predictions(experiment_id TEXT REFERENCES experiments(experiment_id),
        session_id INTEGER REFERENCES sessions(session_id), probability REAL, predicted_class INTEGER,
        PRIMARY KEY(experiment_id,session_id));
      CREATE TABLE splits(protocol TEXT, session_id INTEGER REFERENCES sessions(session_id), role TEXT,
        PRIMARY KEY(protocol,session_id));
      CREATE INDEX sessions_month ON sessions(month_number);
      CREATE INDEX splits_role ON splits(protocol,role);
    ''')
    assignments = [('final', int(row.session_id), 'train' if row.month_number <= 10 else ('validation' if row.month_number == 11 else 'test')) for row in d.itertuples()]
    for label, cutoff, months in FOLDS:
        tr, va = split_indices(d, cutoff, months)
        assignments += [(label, int(d.session_id.iloc[i]), role) for role, indices in [('train', tr), ('validation', va)] for i in indices]
    conn.executemany('INSERT INTO splits VALUES(?,?,?)', assignments)
    conn.commit()
    return conn


def evaluate(root, output):
    if (output / 'final_scores.csv').exists():
        print('December already evaluated in this output folder; preserving results. Running verification only.', flush=True)
        return verify(root, output)
    frozen_path = output / 'frozen_plan.json'
    if not frozen_path.exists():
        raise RuntimeError('Run preparation before evaluation.')
    plan = json.loads(frozen_path.read_text())
    plan_hash = hashlib.sha256(frozen_path.read_bytes()).hexdigest()
    d, _ = load_data(root / 'data/online_shoppers_intention.csv')
    test = d[d.month_number == 12].copy()
    y = test.Revenue.to_numpy(dtype=int)
    assert len(test) == 1727
    conn = create_database(output, d, plan)
    records, probabilities, thresholds = [], {}, {}
    specifications = [{'experiment_id': 'baseline', 'feature_set': 'none', 'model': 'baseline',
                       'parameters': {'constant_probability': plan['training_prevalence']},
                       'threshold': .5, 'mean_cv_ap': None}] + plan['specifications']
    with threadpool_limits(limits=2):
        for spec in specifications:
            eid = spec['experiment_id']
            if eid == 'baseline':
                probability = np.full(len(test), plan['training_prevalence'])
            else:
                path = output / spec['model_file']
                if hashlib.sha256(path.read_bytes()).hexdigest() != plan['model_sha256'][eid]:
                    raise RuntimeError('Frozen model hash mismatch: ' + eid)
                pipe = joblib.load(path)
                probability = pipe.predict_proba(test[spec['features']])[:, 1]
            threshold = spec['threshold']
            met = metrics(y, probability, threshold)
            rec = {'experiment_id': eid, 'feature_set': spec['feature_set'], 'model': spec['model'],
                   'threshold': threshold, 'cv_ap': spec['mean_cv_ap'], **met}
            records.append(rec); probabilities[eid] = probability; thresholds[eid] = threshold
            conn.execute('INSERT INTO experiments VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                         (eid, spec['feature_set'], spec['model'], json.dumps(spec['parameters']), threshold,
                          spec['mean_cv_ap'], *[met[k] for k in ['ap','precision','recall','f1','accuracy','brier','tn','fp','fn','tp']]))
            conn.executemany('INSERT INTO predictions VALUES(?,?,?,?)',
                             [(eid, int(sid), float(prob), int(prob >= threshold)) for sid, prob in zip(test.session_id, probability)])
            print(f'December {eid:32} AP={met["ap"]:.4f} P={met["precision"]:.4f} R={met["recall"]:.4f} F1={met["f1"]:.4f}', flush=True)
        conn.commit()
        main = plan['primary_experiment']; family = plan['primary_family']
        paired = 'with_pagevalues__' + family; conservative = 'conservative__' + family
        ci = bootstrap(y, {key: probabilities[key] for key in [main, paired, conservative]},
                       thresholds, test.feature_group, main, paired, plan['bootstrap_repetitions'])
        write_json(output / 'uncertainty.json', ci)
        main_pred = probabilities[main] >= thresholds[main]
        error_rows = []
        for attribute in ['VisitorType', 'Weekend']:
            for value, group in test.groupby(attribute):
                mask = test.index.isin(group.index)
                error_rows.append({'attribute': attribute, 'value': str(value),
                                   **metrics(y[mask], probabilities[main][mask], thresholds[main])})
        pd.DataFrame(error_rows).to_csv(output / 'subgroup_errors.csv', index=False)
        errors = test[['session_id','VisitorType','Weekend','ProductRelated','ProductRelated_Duration','PageValues','Revenue']].copy()
        errors['probability'] = probabilities[main]; errors['prediction'] = main_pred.astype(int)
        errors['outcome'] = np.select([(y==1)&main_pred, (y==0)&main_pred, (y==1)&~main_pred], ['TP','FP','FN'], default='TN')
        errors.to_csv(output / 'primary_session_predictions.csv', index=False)
        # Fixed .5 comparator: diagnostic only, never selects a December-optimal threshold.
        write_json(output / 'threshold_comparison.json', {'selected_on_november': metrics(y,probabilities[main],thresholds[main]),
                                                        'fixed_0_5': metrics(y,probabilities[main],.5)})
    # Descriptive EDA after frozen evaluation; no feedback into model selection.
    for name, query in {
        'monthly_summary': 'SELECT Month,month_number,COUNT(*) AS n,SUM(Revenue) AS purchases,AVG(Revenue) AS purchase_rate FROM sessions GROUP BY Month,month_number ORDER BY month_number',
        'visitor_summary': 'SELECT VisitorType,COUNT(*) AS n,SUM(Revenue) AS purchases,AVG(Revenue) AS purchase_rate FROM sessions WHERE month_number<=10 GROUP BY VisitorType',
        'pagevalues_summary': 'SELECT CASE WHEN PageValues>0 THEN "Positive" ELSE "Zero" END AS value_group,COUNT(*) AS n,SUM(Revenue) AS purchases,AVG(Revenue) AS purchase_rate FROM sessions WHERE month_number<=10 GROUP BY value_group'
    }.items():
        pd.read_sql_query(query, conn).to_csv(output / (name+'.csv'), index=False)
    development=d[d.month_number<=10]
    development.select_dtypes(include='number').describe(percentiles=[.25,.5,.75,.95,.99]).to_csv(output/'development_descriptive_statistics.csv')
    behavior=[]
    for outcome,g in development.groupby('Revenue'):
        for col in ['ProductRelated','ProductRelated_Duration','ProductSecondsPerPage','BounceRates','ExitRates','PageValues']:
            behavior.append({'purchase':int(outcome),'feature':col,'n':len(g),'median':float(g[col].median()),'q25':float(g[col].quantile(.25)),'q75':float(g[col].quantile(.75))})
    pd.DataFrame(behavior).to_csv(output/'behavior_by_outcome.csv',index=False)
    schema = '\n\n'.join(row[0]+';' for row in conn.execute('SELECT sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type DESC,name'))
    (output/'schema.sql').write_text(schema)
    conn.close()
    write_json(output / 'evaluation_provenance.json', {'frozen_plan_sha256': plan_hash,
               'evaluated_utc': datetime.now(timezone.utc).isoformat(), 'n_experiments': len(records),
               'prediction_rows': len(records)*len(test), 'test': 'December',
               'selection_rule': 'primary family chosen by mean rolling CV AP without PageValues; all choices frozen before final prediction'})
    pd.DataFrame(records).to_csv(output / 'final_scores.csv', index=False)
    from plotting import make_figures
    make_figures(root, output, d, plan, pd.DataFrame(records), probabilities)
    verify(root, output)


def verify(root, output):
    """Independent SQL reconstruction validates persisted predictions and declared partitions."""
    conn=sqlite3.connect(output/'final.sqlite')
    assert conn.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
    assert not conn.execute('PRAGMA foreign_key_check').fetchall()
    assert conn.execute('SELECT COUNT(*) FROM sessions').fetchone()[0]==12330
    assert conn.execute('SELECT COUNT(*) FROM predictions WHERE probability<0 OR probability>1').fetchone()[0]==0
    assert conn.execute('SELECT COUNT(*) FROM predictions p JOIN sessions s USING(session_id) WHERE month_number!=12').fetchone()[0]==0
    scores=pd.read_csv(output/'final_scores.csv')
    assert len(scores)==11
    for _,r in scores.iterrows():
        data=pd.read_sql_query('SELECT s.Revenue,p.probability,p.predicted_class FROM predictions p JOIN sessions s USING(session_id) WHERE experiment_id=? ORDER BY session_id',conn,params=[r.experiment_id])
        recalculated=metrics(data.Revenue,data.probability,r.threshold)
        assert len(data)==1727
        for k in ['ap','precision','recall','f1','accuracy','brier','tn','fp','fn','tp']:
            assert np.isclose(recalculated[k],r[k],rtol=0,atol=1e-12), (r.experiment_id,k)
        assert np.array_equal(data.predicted_class,(data.probability>=r.threshold).astype(int))
    duplicates=conn.execute('SELECT protocol,feature_group FROM splits JOIN sessions USING(session_id) GROUP BY protocol,feature_group HAVING COUNT(DISTINCT role)>1').fetchall()
    assert not duplicates
    plan=json.loads((output/'frozen_plan.json').read_text())
    provenance=json.loads((output/'evaluation_provenance.json').read_text())
    assert hashlib.sha256((output/'frozen_plan.json').read_bytes()).hexdigest()==provenance['frozen_plan_sha256']
    for label,cutoff,months in plan['folds']:
        assert max(months)<11 and cutoff<min(months)
    current_hash=hashlib.sha256((root/'data/online_shoppers_intention.csv').read_bytes()).hexdigest()
    assert current_hash==plan['source_sha256']
    report={'status':'PASS','experiments':len(scores),'prediction_rows':int(conn.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]),
            'checks':['SQLite integrity and foreign keys','source checksum','unchanged frozen plan','chronological folds exclude November/December','identical-feature group separation','all predictions are December only','probability bounds','all metrics recomputed from persisted predictions','threshold/predicted-class consistency']}
    write_json(output/'verification.json',report)
    conn.close()
    print('VERIFIED:', json.dumps(report),flush=True)
    return report
