"""Checks of the M4 evaluation protocol; run with unittest discovery."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import KFold, cross_validate

from src.data import config_groups, load_raw, split_xy
from src.evaluation import (
    advanced_searches, bootstrap_intervals, errors_by_regime, evaluate_holdout,
    fit_advanced_models, regression_metrics, search_fold_scores,
)
from src.models import standard_models, summarize_cv
from src.preprocessing import get_cv, holdout_split, physics_features


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = load_raw()
        train, test = holdout_split(df)
        cls.Xtr, cls.ytr = split_xy(train)
        cls.Xte, cls.yte = split_xy(test)
        groups = config_groups(df)
        cls.gtr, cls.gte = groups.loc[train.index], groups.loc[test.index]

    def test_metrics_keep_db_units(self):
        scores = regression_metrics([100, 110], [103, 106])
        self.assertAlmostEqual(scores['rmse_db'], np.sqrt(12.5))
        self.assertEqual(scores['mae_db'], 3.5)
        for true, pred in [([], []), ([1], [1, 2]), ([1], [np.nan])]:
            with self.assertRaises(ValueError):
                regression_metrics(true, pred)

    def test_holdout_matches_direct_mean_baseline(self):
        scores, pred = evaluate_holdout({'Mean': DummyRegressor()}, self.Xtr, self.ytr,
                                       self.Xte, self.yte, self.gtr, self.gte)
        expected = regression_metrics(self.yte, np.repeat(self.ytr.mean(), len(self.yte)))
        self.assertAlmostEqual(scores.iloc[0].rmse_db, expected['rmse_db'])
        self.assertEqual(len(pred), 332)
        self.assertEqual(pred.config_id.nunique(), 22)
        np.testing.assert_array_equal(pred.row_id, self.Xte.index)

    def test_overlap_cannot_be_hidden_by_relabelling(self):
        # A training configuration with new row indices and invented disjoint ids.
        rows = self.gtr[self.gtr == self.gtr.iloc[0]].index
        X = self.Xtr.loc[rows].copy().set_axis(range(10000, 10000 + len(rows)))
        y = pd.Series(self.ytr.loc[rows].to_numpy(), index=X.index)
        groups = pd.Series(1000, index=X.index)
        with self.assertRaisesRegex(ValueError, 'Physical configurations overlap'):
            evaluate_holdout({'Mean': DummyRegressor()}, self.Xtr, self.ytr,
                             X, y, self.gtr, groups)

    def test_row_alignment_and_shared_ids_rejected(self):
        with self.assertRaisesRegex(ValueError, 'row index'):
            evaluate_holdout({}, self.Xtr, self.ytr.iloc[::-1], self.Xte,
                             self.yte, self.gtr, self.gte)
        with self.assertRaises(AssertionError):
            evaluate_holdout({}, self.Xtr, self.ytr, self.Xte, self.yte,
                             self.gtr, pd.Series(self.gtr.iloc[0], index=self.Xte.index))

    def test_rowwise_cv_rejected_before_tuning(self):
        with self.assertRaises(AssertionError):
            fit_advanced_models(self.Xtr, self.ytr, self.gtr,
                                cv=KFold(5, shuffle=True, random_state=42))

    def test_scaler_is_fitted_on_each_training_fold(self):
        cv = get_cv()
        result = cross_validate(standard_models()['Linear regression'], self.Xtr,
                                self.ytr, groups=self.gtr, cv=cv, return_estimator=True)
        for (train, _), fitted in zip(cv.split(self.Xtr, self.ytr, self.gtr), result['estimator']):
            scaler = fitted.named_steps['prep'].named_steps['scale']
            expected = physics_features(self.Xtr.iloc[train]).mean().to_numpy()
            np.testing.assert_allclose(scaler.mean_, expected)
            self.assertEqual(scaler.n_samples_seen_, len(train))
        gp = clone(advanced_searches()['Gaussian process'].estimator)
        self.assertIn('scale', gp.named_steps['prep'].named_steps)
        self.assertIsNone(gp.named_steps['reg'].optimizer)

    def test_fold_scores_use_sample_standard_deviation(self):
        search = SimpleNamespace(n_splits_=5, best_index_=0, cv_results_={})
        for i in range(5):
            for metric in ('rmse', 'mae', 'r2'):
                search.cv_results_[f'split{i}_test_{metric}'] = [-(i + 1)]
        folds = search_fold_scores({'Model': search})
        self.assertEqual(folds.rmse_db.tolist(), [1, 2, 3, 4, 5])
        summary = summarize_cv(folds).iloc[0]
        self.assertAlmostEqual(summary.rmse_std_db, np.std([1, 2, 3, 4, 5], ddof=1))
        self.assertNotEqual(summary.rmse_std_db, np.std([1, 2, 3, 4, 5], ddof=0))

    @staticmethod
    def predictions():
        base = pd.DataFrame({
            'row_id': [0, 1, 2, 3], 'config_id': [0, 0, 1, 1],
            'measured_db': [100., 100., 100., 100.], 'predicted_db': [99., 99., 97., 97.],
            'frequency_hz': [500, 2000, 500, 6000], 'angle_of_attack_deg': [0, 0, 12, 12],
            'chord_length_m': [.1, .1, .2, .2], 'velocity_m_s': [40, 40, 70, 70],
            'model': 'Reference',
        })
        return pd.concat([base, base.assign(model='Same')], ignore_index=True)

    def test_regime_counts_and_metrics(self):
        table = errors_by_regime(self.predictions())
        low = table.query("model == 'Reference' and variable == 'frequency_hz' and regime == '<=1000'").iloc[0]
        self.assertEqual(low.rows, 2)
        self.assertEqual(low.configurations, 2)
        self.assertAlmostEqual(low.rmse_db, np.sqrt(5))
        self.assertEqual(low.mae_db, 2.)
        for (_, _), subset in table.groupby(['model', 'variable']):
            self.assertEqual(subset.rows.sum(), 4)

    def test_bootstrap_resamples_whole_groups_and_pairs_models(self):
        predictions = self.predictions()
        result = bootstrap_intervals(predictions, reference='Reference', n_resamples=500)
        pd.testing.assert_frame_equal(result, bootstrap_intervals(
            predictions, reference='Reference', n_resamples=500))
        # Two complete groups with constant errors 1 and 3: endpoint draws are exact.
        self.assertTrue((result.rmse_ci95_low_db == 1.).all())
        self.assertTrue((result.rmse_ci95_high_db == 3.).all())
        self.assertTrue((result.delta_rmse_ci95_low_db == 0.).all())
        self.assertTrue((result.delta_rmse_ci95_high_db == 0.).all())
        predictions.loc[4, 'measured_db'] = 101.
        with self.assertRaisesRegex(ValueError, 'identical test rows'):
            bootstrap_intervals(predictions, reference='Reference')


if __name__ == '__main__':
    unittest.main()
