"""Validation 02: synthetic metrics and frozen-protocol integration."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.symbolic.encoding import pair_to_fixed_category
from src.symbolic.thresholding import trinarize
from src.validation.protocol import parse_args, run as prepare
from src.validation.threshold import features, metrics, run, sequence_counts


def fixture(path, seed):
    path.mkdir()
    x = np.random.default_rng(seed).normal(size=(12, 3, 60)).astype("float32")
    x[0, 0] = 0
    ids = np.array([f"{i:03d}" for i in range(len(x))], dtype=object)
    age = np.arange(len(x), dtype=float) + 40
    gender = np.array(["F", "M"] * 6, dtype=object)
    np.save(path/"timeseries.npy", x)
    np.savez_compressed(path/"dataset.npz", timeseries=x, id=ids, age=age, gender=gender)
    pd.DataFrame(dict(ID=ids, Age=age, Gender=gender)).to_csv(path/"metadata.csv", index=False)


class ThresholdTests(unittest.TestCase):
    def test_constant_and_uniform(self):
        c = np.eye(9, dtype=int)[4]*10
        a = metrics(c, 0, 9)
        np.testing.assert_allclose(a, [0, 1, 1, 1, 1, 0, 1, 1, 1])
        b = metrics(np.ones(9, dtype=int), 8, 8)
        np.testing.assert_allclose(b, [1, 9, 1/9, 1/9, 9, 1, 0, 0, 0])

    def test_no_roi_boundary_transitions(self):
        s = np.array([[0, 0, 0], [8, 8, 8]])
        counts, changes = sequence_counts(s)
        np.testing.assert_array_equal(changes, [0, 0])
        self.assertEqual(metrics(counts.sum(0), changes.sum(), 4)[5], 0)
        self.assertEqual(metrics(counts.sum(0), changes.sum(), 4)[6], 0)
        self.assertTrue(np.all(metrics(counts, changes, 2)[:, 6] == 1))

    def test_code_boundaries(self):
        a = trinarize(np.array([-2., -1., 0., 1., 2.]), 1.)
        np.testing.assert_array_equal(a, [-1, 0, 0, 0, 1])
        np.testing.assert_array_equal(pair_to_fixed_category(a, -a), [2, 4, 4, 4, 6])

    def test_axis_collapse(self):
        c = [0, 0, 0, 1, 2, 3, 0, 0, 0]
        a = metrics(c, 2, 5)
        self.assertEqual(a[6], 0)
        self.assertEqual(a[7], 1)
        self.assertEqual(a[8], 0)

    def test_integration(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fixture(base/"hcp", 1)
            fixture(base/"oasis", 2)
            protocol = prepare(parse_args([
                "--hcp-dir", str(base/"hcp"), "--oasis-dir", str(base/"oasis"),
                "--hcp-age-unit", "years", "--oasis-age-unit", "years",
                "--expected-rois", "3", "--assume-independent-ids",
                "--output", str(base/"protocol")]))
            splits = pd.read_csv(protocol/"subject_splits.csv", dtype={"ID": str})
            dev = splits[splits.split=="development"]
            expected = set(zip(dev.cohort, dev.ID))
            with patch("src.validation.threshold.features", wraps=features) as f:
                out = run(protocol, base/"out", local_details=True)
                self.assertEqual(f.call_count, len(dev))
            manifest = json.loads((out/"threshold_assessment.json").read_text())
            self.assertFalse(manifest["selection_performed"])
            self.assertEqual(manifest["hmm_fits"], 0)
            n_grid = manifest["candidate_count"]
            self.assertEqual(manifest["candidate_evaluations"], 2*n_grid)
            self.assertTrue(all(c["decision"]=="not_assessed" for c in manifest["candidates"]))
            subject = pd.read_csv(out/"subject_quality.csv", dtype={"ID": str})
            self.assertEqual(set(zip(subject.cohort, subject.ID)), expected)
            self.assertEqual(len(subject), len(dev)*n_grid)
            local = pd.read_csv(out/"subject_roi_quality.csv.gz", dtype={"ID": str})
            self.assertEqual(len(local), len(dev)*n_grid*3)
            self.assertEqual(set(zip(local.cohort,local.ID)), expected)
            df = pd.read_csv(out/"threshold_grid.csv")
            self.assertEqual(len(df), 2*n_grid)
            np.testing.assert_array_equal(df.total_observations, df.n_recordings*3*df.n_timepoints)
            np.testing.assert_array_equal(df.switching_pairs, df.n_recordings*3*(df.n_timepoints-1))
            frequencies = pd.read_csv(out/"symbol_frequencies.csv")
            for _, group in frequencies.groupby(["cohort","deviation_threshold","momentum_threshold","kind"]):
                self.assertAlmostEqual(group.proportion.sum(), 1)
            self.assertTrue((out/"threshold_heatmaps_HCP.png").exists())
            with self.assertRaises(FileExistsError):
                run(protocol, out)
            with open(protocol/"subject_splits.csv", "a") as f:
                f.write("\n")
            with self.assertRaisesRegex(ValueError, "provenance"):
                run(protocol, base/"tampered")


if __name__ == "__main__":
    unittest.main()
