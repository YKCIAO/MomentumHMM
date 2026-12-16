"""Small deterministic tests for synthetic validation; no real data required."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_experiment_config
from src.validation.simulation import (
    ROOT, add_noise, aligned_truth, generate_signal, interior_mask,
    metrics, observations, parse_args, prepare, run, state_stats, paired_gate,
)


class SimulationTests(unittest.TestCase):
    def test_generators_and_noise(self):
        for scenario in ("gaussian", "autoregressive", "mixed", "null"):
            a, z = generate_signal(scenario, (5, 2, 60), 3, .9, 111)
            b, zz = generate_signal(scenario, a.shape, 3, .9, 111)
            np.testing.assert_array_equal(a, b)
            self.assertTrue(np.isfinite(a).all())
            if scenario == "null":
                self.assertIsNone(z)
            else:
                np.testing.assert_array_equal(z, zz)
                self.assertTrue(np.all((z >= 0) & (z < 3)))
            noise = np.random.default_rng(42).normal(size=a.shape)
            noisy = add_noise(a, noise, 10)
            np.testing.assert_allclose(np.var(a,axis=-1)/np.var(noisy-a,axis=-1),10)
            np.testing.assert_array_equal(add_noise(a,noise,float("inf")),a)

    def test_common_support_and_encoding(self):
        cfg=load_experiment_config(ROOT/"src/configs/experiment_config.json")
        a,z=generate_signal("gaussian",(5,2,60),3,.9,123)
        p=prepare(a,cfg,False)
        y=aligned_truth(z,p,cfg.preprocess.fill_first_diff)
        self.assertEqual(y.shape,p["dx_std"].shape)
        x,dx=p["x_std"],p["dx_std"]
        obs=observations(x,dx,"M4_momentum",.9,1.1)
        self.assertEqual(obs.shape,(y.size,1))
        self.assertTrue(np.all((obs>=0)&(obs<9)))
        self.assertTrue(np.all(observations(x,dx,"M3_categorical_deviation",.9)<3))
        self.assertEqual(observations(x,dx,"M2_gaussian_deviation_momentum").shape,(y.size,2))

    def test_permutation_and_roi_boundaries(self):
        truth=np.array([[[0,0,1,1,2,2],[0,0,1,1,2,2]]])
        pred=(truth+1)%3
        r=metrics(truth,pred,3,2.,interior_mask(truth,0),.01)
        self.assertAlmostEqual(r["ari"],1.)
        self.assertAlmostEqual(r["fo_mae"],0.)
        self.assertAlmostEqual(r["mdt_mae_seconds"],0.)
        self.assertAlmostEqual(r["transition_mae"],0.)
        _,dwell,visits,trans=state_stats(truth,3,2.)
        np.testing.assert_array_equal(visits,[2,2,2])
        np.testing.assert_allclose(dwell,[4,4,4])
        self.assertEqual(trans[2,0],0)  # no fictitious transition between ROIs

    def test_paired_gate_uses_both_controls(self):
        rows=[]
        for rep in range(3):
            for family,ari in [("M1_gaussian_deviation",.8),
                               ("M2_gaussian_deviation_momentum",.9),
                               ("M4_momentum",.82)]:
                rows.append(dict(scenario="gaussian",snr_db="clean",
                    replicate=rep,family=family,
                    deviation_threshold=.9 if family=="M4_momentum" else None,
                    momentum_threshold=.9 if family=="M4_momentum" else None,
                    ari=ari,status="ok",valid_states=3,converged=True))
        args=parse_args(["--repetitions","3","--noninferiority-margin","0.05"])
        gate=paired_gate(pd.DataFrame(rows),args)
        self.assertEqual(set(gate.comparison_status),{"pass","not_established"})
        self.assertTrue(gate.candidate_status.eq("not_established").all())
        args.noninferiority_margin=.1
        self.assertTrue(paired_gate(pd.DataFrame(rows),args).candidate_status.eq("pass_all_conditions").all())
        rows[-1]["converged"]=False
        self.assertTrue(paired_gate(pd.DataFrame(rows),args).candidate_status.eq("not_established").all())

    def test_quick_integration(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"run"
            run(parse_args(["--quick","--output",str(out)]))
            a=pd.read_csv(out/"recovery_metrics.csv")
            b=pd.read_csv(out/"null_process_metrics.csv")
            self.assertEqual(len(a),32)
            self.assertEqual(len(b),16)
            self.assertTrue(a.status.eq("ok").all())
            self.assertTrue(b.status.eq("ok").all())
            self.assertNotIn("ari",b.columns)
            gate=pd.read_csv(out/"validity_gate.csv")
            self.assertTrue(gate.candidate_status.eq("margin_not_set").all())
            with self.assertRaises(FileExistsError):
                run(parse_args(["--quick","--output",str(out)]))


if __name__=="__main__":
    unittest.main()
