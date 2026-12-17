"""Validation 03: budget, group isolation, state quality and fit plumbing."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.validation.model_order import (BASELINES,MOMENTUM,Candidate,candidate_grid,
    grouped_folds,observations,dwell_stats,select_fit,parse_args,run)
from src.validation.protocol import parse_args as protocol_args,run as prepare
from src.validation.threshold import run as assess


def fixture(p,seed):
    p.mkdir()
    x=np.random.default_rng(seed).normal(size=(12,3,60)).astype("float32")
    ids=np.array([f"{i:03d}" for i in range(len(x))],dtype=object)
    age=np.arange(len(x),dtype=float)+40
    gender=np.array(["F","M"]*6,dtype=object)
    np.save(p/"timeseries.npy",x)
    np.savez_compressed(p/"dataset.npz",timeseries=x,id=ids,age=age,gender=gender)
    pd.DataFrame(dict(ID=ids,Age=age,Gender=gender,Family=[f"g{i//2}" for i in range(len(x))])).to_csv(p/"metadata.csv",index=False)


class FakeModel:
    """Deterministic test double; NOT a real HMM."""
    def __init__(self,k,seed,family):
        self.k=k
        self.seed=seed
        self.monitor_=types.SimpleNamespace(history=[-1.,-0.99999],iter=2)
        self.startprob_=np.full(k,1/k)
        self.transmat_=np.full((k,k),1/k)
        self.emissionprob_=np.full((k,9),1/9)
        self.means_=np.zeros((k,1))
        self.covars_=np.ones((k,1,1))
        self.covariance_type="diag"
    def score(self,x,lengths):
        return float(self.seed)-len(x)
    def predict(self,x,lengths):
        return np.arange(len(x),dtype=int)%self.k


def fake_fit(train,lengths,candidate,settings,seed):
    return FakeModel(candidate.k,seed,candidate.family)


class ModelOrderTests(unittest.TestCase):
    def test_grouped_cv(self):
        dev=pd.DataFrame({"group_id":["a","a","b","c","c","d"]})
        folds=grouped_folds(dev,2,188)
        seen=[]
        for train,val in folds:
            self.assertFalse(set(dev.group_id.iloc[train])&set(dev.group_id.iloc[val]))
            seen.extend(val.tolist())
        self.assertEqual(sorted(seen),list(range(len(dev))))

    def test_observation_support(self):
        a=np.arange(12.).reshape(2,2,3)-5
        b=-a
        for c in [Candidate(BASELINES[0],3),Candidate(BASELINES[1],3),Candidate(MOMENTUM,3,1.,1.)]:
            obs,lens=observations(a,b,c)
            self.assertEqual(len(obs),12)
            np.testing.assert_array_equal(lens,[3,3,3,3])
        obs,_=observations(a,b,Candidate(BASELINES[1],3))
        np.testing.assert_array_equal(obs[:,1],b.ravel())

    def test_no_boundary_dwell(self):
        y=np.array([[[0,0,1],[1,1,0]]])
        mdt,seconds,visits,single,switch=dwell_stats(y,2,2.2)
        np.testing.assert_allclose(mdt,[1.5,1.5])
        np.testing.assert_array_equal(visits,[2,2])
        np.testing.assert_allclose(single,[.5,.5])
        self.assertAlmostEqual(switch,.5)

    def test_select_fit_training_only_and_failures(self):
        calls=[]
        def fitter(x,l,c,s,seed):
            calls.append(seed)
            if seed==2:
                raise ValueError("fake failed start")
            return fake_fit(x,l,c,s,seed)
        with patch("src.validation.model_order.fit_one",side_effect=fitter):
            best,rows=select_fit(np.zeros((12,1)),np.array([12]),Candidate(BASELINES[0],3),
                                 {"tol":.001},[1,2,3])
        self.assertEqual(calls,[1,2,3])
        self.assertEqual(best[2],3)
        self.assertEqual([r["status"] for r in rows],["ok","failed","ok"])
        self.assertEqual(sum(r["selected"] for r in rows),1)

    def test_integration_mock_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root/"hcp",1);fixture(root/"oasis",2)
            prot=prepare(protocol_args(["--hcp-dir",str(root/"hcp"),"--oasis-dir",str(root/"oasis"),
                "--hcp-age-unit","years","--oasis-age-unit","years","--hcp-group-column","Family",
                "--oasis-group-column","Family","--expected-rois","3","--confirm-roi-order",
                "--starts","1","--output",str(root/"protocol")]))
            threshold=assess(prot,root/"threshold")
            p=json.loads((prot/"protocol.json").read_text())
            a=json.loads((threshold/"threshold_assessment.json").read_text())
            c,complete=candidate_grid(p,a,[7],[.7],[.7])
            self.assertEqual(len(c),3);self.assertFalse(complete)
            with self.assertRaises(ValueError):
                candidate_grid(p,a,[999],[.7],[.7])
            cli=["--protocol-dir",str(prot),"--threshold-dir",str(threshold),
                 "--output",str(root/"out"),"--k-values","7","--deviation-grid","0.7",
                 "--momentum-grid","0.7","--folds","2"]
            self.assertIsNone(run(parse_args(cli+["--dry-run"])))
            self.assertFalse((root/"out").exists())
            with self.assertRaisesRegex(ValueError,"exceed"):
                run(parse_args(cli+["--max-fits","1"]))
            # Test double only; make the optional import available without hmmlearn.
            fake_module=types.SimpleNamespace(fit_gaussian_hmm=None,fit_categorical_hmm=None)
            with patch.dict(sys.modules,{"src.hmm.model":fake_module}),patch("src.validation.model_order.fit_one",side_effect=fake_fit):
                out=run(parse_args(cli))
            m=json.loads((out/"model_order_manifest.json").read_text())
            self.assertEqual(m["attempted_fits"],12)
            self.assertEqual(m["successful_fold_runs"],12)
            self.assertFalse(m["selection_performed"])
            self.assertFalse(m["complete_frozen_grid"])
            f=pd.read_csv(out/"fold_manifest.csv",dtype={"ID":str,"group_id":str})
            split=pd.read_csv(prot/"subject_splits.csv",dtype={"ID":str})
            expected=set(zip(split[split.split=="development"].cohort,split[split.split=="development"].ID))
            self.assertEqual(set(zip(f.cohort,f.ID)),expected)
            for _,g in f.groupby(["cohort","fold"]):
                self.assertFalse(set(g[g.role=="train"].group_id)&set(g[g.role=="cv_validation"].group_id))
            df=pd.read_csv(out/"cv_fold_metrics.csv")
            self.assertTrue(df.status.eq("ok").all())
            self.assertEqual(len(pd.read_csv(out/"state_quality.csv")),12*7)
            self.assertEqual(len(list((out/"selected_models").glob("*.npz"))),12)
            self.assertEqual(len(pd.read_csv(out/"model_order_summary.csv")),6)
            self.assertEqual(m["cohorts"],["HCP","OASIS"])
            self.assertTrue(m["complete_cohort_scope"])
            # Run only OASIS with exactly the same folds as the dual-cohort run.
            single_cli=cli.copy(); single_cli[single_cli.index("--output")+1]=str(root/"single")
            single_cli += ["--cohorts","OASIS","--max-fits","6"]
            with patch.dict(sys.modules,{"src.hmm.model":fake_module}),patch("src.validation.model_order.fit_one",side_effect=fake_fit) as fitter:
                single=run(parse_args(single_cli))
                self.assertEqual(fitter.call_count,6)
            sm=json.loads((single/"model_order_manifest.json").read_text())
            self.assertEqual(sm["cohorts"],["OASIS"])
            self.assertEqual(sm["planned_fits"],6)
            self.assertFalse(sm["complete_cohort_scope"])
            self.assertFalse(sm["complete_validation_scope"])
            self.assertEqual(sm["validation_scope"],"partial")
            sf=pd.read_csv(single/"fold_manifest.csv",dtype={"ID":str,"group_id":str})
            pd.testing.assert_frame_equal(sf,f.loc[f.cohort=="OASIS"].reset_index(drop=True))
            sdf=pd.read_csv(single/"cv_fold_metrics.csv")
            self.assertEqual(set(sdf.cohort),{"OASIS"})
            self.assertEqual(len(sdf),6)
            with self.assertRaisesRegex(ValueError,"nonempty unique subset"):
                run(parse_args(cli+["--cohorts","OASIS","OASIS","--dry-run"]))

    def test_actual_fit_if_installed(self):
        try:
            import hmmlearn
        except ImportError:
            self.skipTest("hmmlearn not installed; no real HMM fitting verified")
        from src.validation.model_order import fit_one
        r=np.random.default_rng(42)
        x=r.normal(size=(4,2,30));dx=r.normal(size=x.shape)
        settings=dict(n_iter=6,tol=.001,gaussian_covariance_type="diag",gaussian_min_covar=.001)
        for c in [Candidate(BASELINES[0],2),Candidate(BASELINES[1],2),Candidate(MOMENTUM,2,.7,.7)]:
            obs,lens=observations(x,dx,c)
            model=fit_one(obs,lens,c,settings,188)
            self.assertTrue(np.isfinite(model.score(obs,lengths=lens)))
            self.assertEqual(len(model.predict(obs,lengths=lens)),len(obs))


if __name__=="__main__":
    unittest.main()
