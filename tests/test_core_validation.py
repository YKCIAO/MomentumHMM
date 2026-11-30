"""Synthetic checks; run from repository root with python -m unittest discover -s tests."""
import unittest
import numpy as np
from src.utils.validation import ensure_3d
from src.symbolic.thresholding import trinarize
from src.symbolic.encoding import pair_to_fixed_category
from src.symbolic.sequence_builder import flatten_subject_roi_as_observation_sequence
from src.preprocessing.differencing import first_difference
from src.preprocessing.downsampling import resample_timeseries
from src.hmm.metrics import compute_subject_level_metrics
from src.hmm.model import fit_categorical_hmm
from src.hmm.decode import decode_hmm, split_sequence_by_lengths
from src.evaluation.score import compute_age_relevance_score

class CoreValidation(unittest.TestCase):
    def test_invalid_signal(self):
        for x in (np.ones((1, 1, 4)), np.array([[[1., np.nan, 2., 3.]]]), np.array([[[1., np.inf, 2., 3.]]])):
            with self.assertRaises(ValueError):
                ensure_3d(x)
        with self.assertRaises(ValueError):
            trinarize(np.array([np.nan]), 1.)

    def test_symbols(self):
        a = np.repeat(np.arange(-1, 2), 3)
        b = np.tile(np.arange(-1, 2), 3)
        np.testing.assert_array_equal(pair_to_fixed_category(a, b), np.arange(9))

    def test_boundaries(self):
        x = np.array([[[0, 0, 1], [1, 1, 0]], [[2, 2, 2], [0, 1, 2]]])
        obs, lengths, subjects, rois = flatten_subject_roi_as_observation_sequence(x)
        np.testing.assert_array_equal(lengths, [3]*4)
        np.testing.assert_array_equal(subjects, [0, 0, 1, 1])
        np.testing.assert_array_equal(rois, [0, 1, 0, 1])
        np.testing.assert_array_equal(np.array(split_sequence_by_lengths(obs.ravel(), lengths)), x.reshape(4, 3))

    def test_metrics(self):
        seqs = [np.array([0, 0, 1, 0]), np.array([0, 0, 0, 1])]
        m = compute_subject_level_metrics(seqs, np.array([0, 0]), np.array([0, 1]), 1, 2, 3)
        np.testing.assert_allclose(m["FO"], [[.75, .25, 0.]])
        np.testing.assert_allclose(m["Visits"], [[3, 2, 0]])
        np.testing.assert_allclose(m["MDT"], [[2., 1., np.nan]], equal_nan=True)
        with self.assertRaises(ValueError):
            compute_subject_level_metrics(seqs, np.array([0, 0]), np.array([0, 0]), 1, 2, 3)

    def test_difference(self):
        x = np.array([[[1., 3., 2.]]])
        np.testing.assert_array_equal(first_difference(x, "drop"), [[[2., -1.]]])

    def test_matched_preprocessing(self):
        from types import SimpleNamespace
        from src.pipeline.preprocessing_pipeline import build_symbolic_representation
        from src.hmm.gaussian_runner import preprocess_continuous_data
        x = np.random.default_rng(9).normal(size=(2, 3, 44))
        settings = dict(standardize_method="zscore", smooth=False, smooth_window=3,
                        center_diff_on_diff_series=True, fill_first_diff="drop",
                        downsample=True, source_tr_seconds=.8, target_tr_seconds=2.2,
                        resample_max_denominator=1000)
        a = build_symbolic_representation(x, deviation_threshold=1., momentum_threshold=1., **settings)
        b, db, meta = preprocess_continuous_data(x, SimpleNamespace(preprocess=SimpleNamespace(**settings)))
        np.testing.assert_allclose(a["x_std"], b)
        np.testing.assert_allclose(a["dx_std"], db)
        self.assertEqual(b.shape[-1], 15)
        self.assertEqual(meta["n_timepoints_observed"], 15)
        self.assertEqual(a["lengths"].sum(), 2*3*15)

    def test_fit(self):
        rng = np.random.default_rng(11)
        obs = rng.integers(0, 4, size=(400, 1))
        lengths = np.array([100]*4)
        model = fit_categorical_hmm(obs, lengths, 2, 50, 1e-3, 188, False)
        d = decode_hmm(model, obs, lengths, save_posterior=False)
        self.assertEqual(model.emissionprob_.shape, (2, 9))
        self.assertNotIn("posterior", d)
        self.assertEqual(len(d["state_sequence"]), 400)
        self.assertGreaterEqual(d["fit_diagnostics"]["observation_log_likelihood"] + 1e-8, d["logprob"])

    def test_age(self):
        age = np.array([20., 30., 40., 50., np.nan])
        fo = np.array([[.1], [.2], [.3], [.4], [.5]])
        mdt = np.array([[1.], [2.], [3.], [4.], [np.nan]])
        s, _ = compute_age_relevance_score(age, fo, mdt)
        self.assertAlmostEqual(s, 1.)

if __name__ == "__main__":
    unittest.main()
