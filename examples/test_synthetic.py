"""Generated arrays only. No family outcomes, fitting campaigns or statistics reruns."""
from pathlib import Path
import sys,json,unittest
import numpy as np
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'src/actionability'))
from eligibility import construct,support
from preprocessing import transform_history,transform_predictors
from decision import select,aggregate,CLASSES,SEEDS
from metrics import regret
class SyntheticTests(unittest.TestCase):
 def test_registry(self):
  c=json.loads((R/'config/task_specification.json').read_text(encoding='utf-8'))
  self.assertEqual(len(c),24)
  for v in c.values():self.assertNotIn(v['target'],v['predictors'])
 def test_windows_and_views(self):
  n=1000;t=np.arange(n,dtype=float);valid=np.ones(n,bool)
  result,a=construct(t,valid,valid,lambda ix:ix.astype(float),1.)
  self.assertTrue(result['ARTICLE_DEVELOPMENT_ELIGIBLE'])
  self.assertEqual(len(np.intersect1d(support(a['P_train']),support(a['P_valid']))),0)
  self.assertEqual(len(np.intersect1d(support(a['H']),support(a['F']))),0)
  self.assertGreater(len(np.intersect1d(support(a['R_train']),support(a['R_valid']))),0)
  self.assertTrue(np.array_equal(a['C_valid'],a['P_valid']))
 def test_transform_scope(self):
  x=np.arange(30,dtype=float);train=np.arange(3,15);test=np.arange(18,22)
  xt,yt,xv,p=transform_history({'x':x},{},x,train,test,np.arange(22))
  self.assertEqual(xt.shape,(12,4,1));self.assertEqual(xv.shape,(4,4,1))
  self.assertTrue(np.array_equal(xv,transform_predictors({'x':x},{},p,test)))
  with self.assertRaises(ValueError):transform_history({'x':x},{},x,train,test,np.arange(20))
 def test_prr_and_tie(self):
  self.assertEqual(select(np.ones((5,3)))['selections']['PRR'],'Ridge')
  a=np.array([[0,9,9],[2,2,2],[9,0,9],[9,9,0],[4,4,4]],float)
  r=select(a);self.assertEqual(r['selections']['PRR'],'RF');self.assertEqual(r['selections']['B2'],'HGB');self.assertEqual(r['selections']['B3'],'MLP')
  with self.assertRaises(ValueError):select(np.ones((4,3)))
 def test_seed_completeness(self):
  d={m:{s:1. for s in SEEDS[m]} for m in CLASSES}
  self.assertTrue(np.array_equal(aggregate(d)[0],np.ones(5)))
  del d['RF'][101]
  with self.assertRaises(ValueError):aggregate(d)
 def test_regret_synthetic(self):
  r=regret([1,2,3,4,5],2);self.assertEqual(r['stabilized'],[0,1,2,3,4])
  r=regret([0,1e-6,2e-6,3e-6,4e-6],1);self.assertEqual(r['ordinary'],[None]*5);self.assertAlmostEqual(r['stabilized'][1],1.)
 def test_model_api(self):
  import models,torch
  for kind in ['Ridge','RF','HGB']:self.assertTrue(callable(models.sklearn_factory(kind,101).fit))
  for kind in ['MLP','LSTM']:self.assertEqual(tuple(models.Neural(kind,2)(torch.zeros(5,4,2)).shape),(5,))
  # A tiny synthetic Ridge fit exercises the existing fit/predict interface only.
  x=np.arange(64,dtype=float).reshape(8,4,2)/64;y=np.arange(8,dtype=float)
  self.assertEqual(models.predict(models.fit('Ridge',0,x,y),x).shape,(8,))
if __name__=='__main__':unittest.main()
