"""Fast invariant tests: run with python -m unittest discover -s code -p 'test_*.py'."""
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from data_utils import load_data, features, split_indices, FOLDS
from evaluation import metrics
from modeling import choose_threshold, make_pipeline
ROOT=Path(__file__).resolve().parents[1]

class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.d,cls.q=load_data(ROOT/'data/online_shoppers_intention.csv')
    def test_source_and_zero_division(self):
        self.assertEqual(len(self.d),12330)
        self.assertTrue(np.isfinite(self.d.ProductSecondsPerPage).all())
        self.assertTrue((self.d.loc[self.d.ProductRelated==0,'ProductSecondsPerPage']==0).all())
    def test_ablation_and_target_exclusion(self):
        for fs in ['no_pagevalues','with_pagevalues','conservative']:
            cols=features(self.d,fs)
            self.assertFalse(set(cols)&{'Revenue','session_id','feature_group','month_number','exact_duplicate'})
        self.assertNotIn('PageValues',features(self.d,'no_pagevalues'))
        self.assertNotIn('BounceRates',features(self.d,'conservative'))
        self.assertNotIn('ExitRates',features(self.d,'conservative'))
    def test_chronology_and_group_separation(self):
        for _,cutoff,months in FOLDS:
            a,b=split_indices(self.d,cutoff,months)
            self.assertLess(self.d.month_number.iloc[a].max(),self.d.month_number.iloc[b].min())
            self.assertLessEqual(self.d.month_number.iloc[b].max(),10)
            self.assertFalse(set(self.d.feature_group.iloc[a])&set(self.d.feature_group.iloc[b]))
    def test_metrics_known_confusion(self):
        m=metrics([0,0,1,1],[.1,.7,.4,.9],.5)
        self.assertEqual([m[k] for k in ['tn','fp','fn','tp']],[1,1,1,1])
        self.assertEqual(m['precision'],.5);self.assertEqual(m['recall'],.5);self.assertEqual(m['f1'],.5)
    def test_threshold_uses_validation_values(self):
        self.assertEqual(choose_threshold([0,0,1,1],np.array([.1,.2,.8,.9])),.8)
    def test_unseen_category_and_scaler(self):
        cols=features(self.d,'no_pagevalues')
        tr,_=split_indices(self.d,5,[6,7]);tr=tr[:2000]
        model=make_pipeline(cols,'logistic',{'C':.1});model.fit(self.d.iloc[tr][cols],self.d.Revenue.iloc[tr])
        row=self.d.iloc[[0]][cols].copy();row['Month']='UnseenMonth'
        prediction=model.predict_proba(row)
        self.assertTrue(np.isfinite(prediction).all())
        scaler=model.named_steps['prepare'].named_transformers_['numeric']
        numeric=[c for c in cols if c not in ['Month','OperatingSystems','Browser','Region','TrafficType','VisitorType','Weekend']]
        np.testing.assert_allclose(scaler.mean_,self.d.iloc[tr][numeric].mean().to_numpy())

if __name__=='__main__':unittest.main()
