"""Post-hoc rubric audit: no fitting, new thresholds, or model selection.
Run: python audit_project.py --results final_results
"""
from pathlib import Path
import argparse, hashlib, json, sqlite3
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--results',default='final_results')
p.add_argument('--output',default='rubric_audit')
a=p.parse_args()
root=Path(__file__).resolve().parent
r=root/a.results
out=root/a.output
out.mkdir(exist_ok=True,parents=True)
d=pd.read_csv(root/'data/online_shoppers_intention.csv')
m=d.Month.map({'Feb':2,'Mar':3,'May':5,'June':6,'Jul':7,'Aug':8,'Sep':9,'Oct':10,'Nov':11,'Dec':12})
plan=json.loads((r/'frozen_plan.json').read_text())
s=pd.read_csv(r/'final_scores.csv').set_index('experiment_id')
for eid,h in plan['model_sha256'].items():
    assert hashlib.sha256((r/'models'/(eid+'.joblib')).read_bytes()).hexdigest()==h,eid
with sqlite3.connect(r/'final.sqlite') as conn:
    e=pd.read_sql_query('SELECT * FROM experiments',conn).set_index('experiment_id')
    for c in ['threshold','ap','precision','recall','f1','accuracy','brier','tn','fp','fn','tp']:
        np.testing.assert_allclose(e.loc[s.index,c],s[c],rtol=0,atol=1e-12)
    pred=pd.read_sql_query('SELECT session_id,probability,predicted_class FROM predictions WHERE experiment_id=? ORDER BY session_id',conn,params=[plan['primary_experiment']])
# Month is deliberately omitted here. The original fingerprint includes it.
cols=[c for c in d if c not in ['Revenue','Month','PageValues','BounceRates','ExitRates']]
g=pd.util.hash_pandas_object(d[cols],index=False)
rows=[]
for name,cut,months in [('fold1',5,[6,7]),('fold2',7,[8,9]),('fold3',9,[10]),('November',10,[11]),('December',11,[12])]:
    v=m.isin(months)
    hits=g[v].isin(set(g[m<=cut]))
    rows.append(dict(partition=name,reference_through_month=cut,evaluated_rows=int(v.sum()),matching_rows_ignoring_month=int(hits.sum()),matching_groups=int(g[v][hits].nunique())))
pd.DataFrame(rows).to_csv(out/'cross_month_overlap.csv',index=False)
i=pred.session_id.to_numpy()-1
assert (m.iloc[i]==12).all()
keep=~g.iloc[i].isin(set(g[m<=11])).to_numpy()
y=d.Revenue.iloc[i].to_numpy(dtype=int)
prob=pred.probability.to_numpy()
label=pred.predicted_class.to_numpy()
sensitivity=dict(label='Post-hoc descriptive sensitivity; no fitting or threshold selection',excluded_rows=int((~keep).sum()),excluded_purchases=int(y[~keep].sum()),remaining_rows=int(keep.sum()),remaining_purchases=int(y[keep].sum()),ap=float(average_precision_score(y[keep],prob[keep])),precision=float(precision_score(y[keep],label[keep],zero_division=0)),recall=float(recall_score(y[keep],label[keep],zero_division=0)),f1=float(f1_score(y[keep],label[keep],zero_division=0)))
d[m<=10][['ProductRelated','ProductRelated_Duration','BounceRates','ExitRates']].corr(method='spearman').to_csv(out/'development_spearman.csv')
main=s.loc[plan['primary_experiment']]
f=json.loads((r/'threshold_comparison.json').read_text())['fixed_0_5']
report=dict(status='PASS',scope='Post-hoc descriptive audit; all original models and cutoffs preserved',checks=['All ten model hashes match frozen plan','All experiment-table metrics match final_scores.csv'],overlap_sensitivity=sensitivity,cost_tradeoff=dict(definition='Loss = C_FP*FP + C_FN*FN; comparison of fixed thresholds only',selected_fp=int(main.fp),selected_fn=int(main.fn),fixed05_fp=f['fp'],fixed05_fn=f['fn'],selected_better_if_cost_ratio_exceeds=float((main.fp-f['fp'])/(f['fn']-main.fn))),probability_quality=dict(primary_brier=float(main.brier),baseline_brier=float(s.loc['baseline','brier']),note='Lower Brier score alone does not establish calibration'))
(out/'audit_summary.json').write_text(json.dumps(report,indent=2)+chr(10))
print(json.dumps(report,indent=2))
