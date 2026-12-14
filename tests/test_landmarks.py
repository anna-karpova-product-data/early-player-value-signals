import unittest
import numpy as np
from simulate import simulate
from evaluate import at_k, bootstrap, columns, run

class TestLandmarks(unittest.TestCase):
    def test_landmark_no_future(self):
        self.assertEqual(columns('onboarding'),['actions_onboarding','tutorial_success_onboarding'])
        self.assertNotIn('actions_pvp',columns('onboarding'))
    def test_eligibility(self):
        d=simulate(1000,2)
        self.assertTrue((d.reached_pvp<=d.reached_onboarding).all())
    def test_top_k(self):
        self.assertEqual(at_k(np.array([1,0,1,0]),np.array([.9,.8,.7,.1]),.5),.5)
    def test_bootstrap_reproducible(self):
        y=np.array([1,0,1,0,0,0]);s=np.array([.9,.8,.7,.1,.2,.3])
        self.assertEqual(bootstrap(y,s,repeats=30),bootstrap(y,s,repeats=30))
    def test_duplicate_rejected(self):
        d=simulate(1000);d.loc[1,'player_id']=0
        with self.assertRaises(ValueError):run(d,'onboarding')
    def test_unknown_outcome_rejected(self):
        d=simulate(1000);d.loc[0,'first_purchase_d1_d7']=float('nan')
        with self.assertRaises(ValueError):run(d,'onboarding')
if __name__=='__main__':unittest.main()
