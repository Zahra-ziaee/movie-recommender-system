"""Checks for temporal 3-way split, validation-only tuning, and cold fallback."""
import unittest

import numpy as np
import pandas as pd

from src.validation import (ColdAwareHybridView, split_train_validation_test,
                            tune_warm_weights, weight_grid)
from run_validation import parse_args


class FakeMF:
    def predict(self, user, item):
        return 4.0


class FakeModel:
    def __init__(self):
        self.user_ratings = {1: {10: 5}, 2: {11: 4}}
        self.item_ratings = {10: {1: 5}, 11: {2: 4}, 12: {2: 3}}
        self.mf_model = FakeMF()
        self.cf_calls = 0

    def baseline_predict(self, user, item):
        return 2.0 if user == 1 else 3.0

    def collaborative_filtering_predict(self, user, item):
        self.cf_calls += 1
        return 5.0


class ValidationTests(unittest.TestCase):
    def test_three_way_split_disjoint(self):
        data = pd.DataFrame({"userId": [1,1,1,1,1,1,2,2,2,2],
                             "movieId": [10,11,12,13,14,15,10,11,12,13],
                             "rating": [4]*10, "timestamp": range(10)})
        train,val,test = split_train_validation_test(data)
        self.assertLess(train.timestamp.max(), val.timestamp.min())
        self.assertLess(val.timestamp.max(), test.timestamp.min())
        self.assertEqual(len(train)+len(val)+len(test),len(data))

    def test_tied_timestamps_are_not_split(self):
        data = pd.DataFrame({"userId": [1]*12, "movieId": list(range(12)),
                             "rating": [4]*12,
                             "timestamp": [1,2,2,3,4,4,5,6,7,8,8,9]})
        a,b,c = split_train_validation_test(data)
        self.assertFalse(set(a.timestamp)&set(b.timestamp))
        self.assertFalse(set(b.timestamp)&set(c.timestamp))

    def test_random_reproducible_and_disjoint(self):
        data = pd.DataFrame({"userId": [1]*30, "movieId": range(30), "rating": [4]*30})
        a = split_train_validation_test(data, strategy="random", seed=7)
        b = split_train_validation_test(data, strategy="random", seed=7)
        self.assertTrue(all(set(x.movieId)==set(y.movieId) for x,y in zip(a,b)))
        self.assertEqual(len(set(a[0].movieId)&set(a[2].movieId)), 0)

    def test_invalid_split_fractions(self):
        with self.assertRaises(ValueError):
            split_train_validation_test(pd.DataFrame(), test_fraction=0.7,validation_fraction=0.3)

    def test_weight_grid_simplex(self):
        weights = list(weight_grid(0.5))
        self.assertEqual(len(weights),6)
        self.assertTrue(all(np.isclose(sum(w), 1.0) for w in weights))
        with self.assertRaises(ValueError):
            list(weight_grid(0.3))

    def test_warm_uses_weights_and_cold_baseline_only(self):
        model = FakeModel()
        view = ColdAwareHybridView(model,(0.2,0.3,0.5))
        self.assertAlmostEqual(view.predict_rating(1,12),0.2*2+0.3*5+0.5*4)
        calls = model.cf_calls
        self.assertEqual(view.predict_rating(99,12),3.0)
        self.assertEqual(view.predict_rating(1,999),2.0)
        self.assertEqual(model.cf_calls,calls)

    def test_bad_weights(self):
        for bad in ((1,1,1),(-1,1,1),(0.5,0.5), (np.nan,0.5,0.5)):
            with self.assertRaises(ValueError):
                ColdAwareHybridView(FakeModel(),bad)

    def test_ranking_seen_filter_and_tie_break(self):
        view = ColdAwareHybridView(FakeModel(),(1,0,0))
        self.assertEqual(view.recommend_items(1,n_items=4,candidate_items=[12,11,10,12]),[11,12])
        self.assertEqual(view.recommend_items(999,candidate_items=[12]),[])

    def test_validation_selection_is_warm_only(self):
        model=FakeModel()
        # warm target 4: MF is exact, CF at 5, baseline at 2; add many cold
        # ratings that would instead favor baseline if erroneously included.
        data=pd.DataFrame({"userId":[1]*40+[99]*100,
                           "movieId":[12]*40+[12]*100,
                           "rating":[4.0]*40+[3.0]*100})
        tuned=tune_warm_weights(model,data,step=0.5,min_warm=20)
        self.assertEqual(tuned.validation_warm_count,40)
        self.assertEqual(tuned.weights,(0.,0.,1.))

    def test_not_enough_warm_fallback(self):
        df=pd.DataFrame({"userId":[1,99],"movieId":[12,12],"rating":[4.,3.]})
        tuned=tune_warm_weights(FakeModel(),df,min_warm=10)
        self.assertTrue(tuned.used_fallback)
        self.assertEqual(tuned.weights,(1.,0.,0.))

    def test_cli_rejects_invalid_sampling(self):
        for opts in (["--ranking-users","0"],["--validation-sample-size","0"],
                     ["--rating-sample-size","0"],["--max-epochs","0"]):
            with self.assertRaises(SystemExit):
                parse_args(opts)


if __name__ == "__main__":
    unittest.main()
