"""Print SQL summaries without retraining models."""
from pathlib import Path
import argparse, sqlite3
import pandas as pd
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',default='final_results')
a=parser.parse_args()
root=Path(__file__).resolve().parent
folder=Path(a.output)
if not folder.is_absolute():folder=root/folder
path=folder/'final.sqlite'
if not path.exists():raise SystemExit('Database not found. Run run_final.py first.')
with sqlite3.connect(f'file:{path.as_posix()}?mode=ro',uri=True) as c:
    print(pd.read_sql_query('SELECT experiment_id,threshold,ap,precision,recall,f1 FROM experiments ORDER BY ap DESC',c).round(4).to_string(index=False))
    for table in ['sessions','splits','experiments','predictions']:
        print(table,c.execute('SELECT COUNT(*) FROM '+table).fetchone()[0])
    print(pd.read_sql_query('SELECT e.experiment_id, s.Revenue AS actual, p.predicted_class, COUNT(*) AS n FROM predictions p JOIN sessions s USING(session_id) JOIN experiments e USING(experiment_id) GROUP BY e.experiment_id,s.Revenue,p.predicted_class',c).to_string(index=False))
