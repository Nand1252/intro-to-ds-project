-- Run these queries against final_results/final.sqlite or your reproduced folder's final.sqlite.
SELECT Month,month_number,COUNT(*) AS n,AVG(Revenue) AS purchase_rate
FROM sessions GROUP BY Month,month_number ORDER BY month_number;
SELECT experiment_id,threshold,ap,precision,recall,f1 FROM experiments ORDER BY ap DESC;
SELECT p.experiment_id,s.Revenue AS actual,p.predicted_class,COUNT(*) AS n
FROM predictions p JOIN sessions s USING(session_id)
GROUP BY p.experiment_id,s.Revenue,p.predicted_class;
PRAGMA integrity_check;
PRAGMA foreign_key_check;
