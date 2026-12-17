"""Validation 01: common profiles, support, matching and split guards."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.validation.common_state_profiles import (ProfileSpec, build_common_state_profiles,
    build_profiles_from_protocol, compute_state_similarity, evaluate_fixed_matches,
    match_states, run, synthetic_profiles)
from src.validation.protocol import parse_args, run as prepare


def make(x, m, labels, spec=None, groups=None):
    n,r,t = x.shape
    ids=np.array([f"r{i}" for i in range(n)])
    return build_common_state_profiles(x,m,labels.ravel(),recording_ids=ids,
        group_ids=ids if groups is None else groups, sequence_recording_ids=np.repeat(ids,r),
        sequence_roi_ids=np.tile(np.arange(r),n),lengths=np.full(n*r,t),n_states=2,spec=spec)


def fixture(path,seed):
    path.mkdir()
    x=np.random.default_rng(seed).normal(size=(12,3,60)).astype("float32")
    ids=np.array([f"{i:03d}" for i in range(len(x))],dtype=object)
    age=np.arange(len(x),dtype=float)+40
    gender=np.array(["F","M"]*6,dtype=object)
    np.save(path/"timeseries.npy",x)
    np.savez_compressed(path/"dataset.npz",timeseries=x,id=ids,age=age,gender=gender)
    pd.DataFrame(dict(ID=ids,Age=age,Gender=gender,Family=[f"g{i//2}" for i in range(len(x))])).to_csv(path/"metadata.csv",index=False)


class ProfileTests(unittest.TestCase):
    def test_identity_permutation_collapse_and_indistinct(self):
        p,perm = synthetic_profiles(ProfileSpec(),188)
        matrix,r=match_states(p["reference"],p["permuted"])
        self.assertAlmostEqual(r["matched_similarity"],1)
        self.assertEqual(r["valid_matched_count"],3)
        self.assertTrue(all(perm[a["state_a"]]==a["state_b"] for a in r["pairs"]))
        _,r=match_states(p["reference"],p["collapsed"])
        self.assertEqual(r["valid_matched_count"],1)
        self.assertLessEqual(r["matched_similarity"],1/3+1e-12)
        _,r=match_states(p["indistinct"],p["indistinct"])
        self.assertAlmostEqual(r["specificity"],0)

    def test_disjoint_without_smoothing_and_tail_clipping(self):
        spec=ProfileSpec(bins_per_axis=4,probability_smoothing=0)
        x=np.array([[[-10.,-10.,10.,10.]]])
        labels=np.array([[[0,0,1,1]]])
        p=make(x,x,labels,spec)
        np.testing.assert_allclose(compute_state_similarity(p,p),np.eye(2))
        np.testing.assert_allclose(p.clipped_fraction,[1,1])

    def test_monotonic_shift_in_distribution(self):
        spec=ProfileSpec(bins_per_axis=4,probability_smoothing=0)
        labels=np.array([[[0,0,0,0,1,1,1,1]]])
        x=np.array([[[-2.,-2.,-2.,-2.,0.,0.,0.,0.]]])
        p=make(x,x,labels,spec)
        scores=[]
        for moved in range(5):
            shifted=x.copy(); shifted[0,0,:moved]=2.
            q=make(shifted,shifted,labels,spec)
            scores.append(compute_state_similarity(p,q)[0,0])
        self.assertAlmostEqual(scores[0],1)
        self.assertAlmostEqual(scores[-1],0)
        self.assertTrue(np.all(np.diff(scores)<0))

    def test_equal_groups_not_equal_recordings(self):
        # two recordings from one group, one from another; state 0 contributes
        # low/low vs high/high bins, at equal group weight.
        x=np.array([[[-2.,-2.,0.,0.]], [[-2.,-2.,0.,0.]], [[2.,2.,0.,0.]]])
        labels=np.tile(np.array([[[0,0,1,1]]]),(3,1,1))
        p=make(x,x,labels,ProfileSpec(bins_per_axis=4,probability_smoothing=0),["g0","g0","g1"])
        self.assertEqual(p.total_groups,2)
        self.assertEqual(p.observations[0],6)
        np.testing.assert_allclose(sorted(p.probabilities[0][p.probabilities[0]>0]),[.5,.5])

    def test_support_minima(self):
        x=np.array([[[-2.,-2.,2.,2.]], [[-2.,-2.,-2.,-2.]]])
        s=np.array([[[0,0,1,1]],[[0,0,0,0]]])
        p=make(x,x,s,ProfileSpec(min_groups=2))
        np.testing.assert_array_equal(p.valid,[True,False])
        self.assertTrue(np.isnan(p.probabilities[1]).all())

    def test_alignment_rejected(self):
        x=np.zeros((2,2,3))
        opts=dict(recording_ids=["a","b"],group_ids=["a","b"],
                  sequence_recording_ids=["a","a","b","b"],sequence_roi_ids=[0,1,0,1],
                  lengths=[3,3,3,3],n_states=2)
        for key,value in [("sequence_recording_ids",["b","b","a","a"]),
                          ("sequence_roi_ids",[1,0,0,1]),("lengths",[2,4,3,3])]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                build_common_state_profiles(x,x,np.zeros(x.size,dtype=int),**dict(opts,**{key:value}))
        with self.assertRaises(ValueError):
            build_common_state_profiles(x,x,np.zeros(x.size),**opts)

    def test_fixed_pairs_no_rematch(self):
        p,_=synthetic_profiles(ProfileSpec(),188)
        a,b=p["reference"],p["permuted"]
        a.role=b.role="test"
        with self.assertRaisesRegex(ValueError,"development-only"):
            match_states(a,b)
        _,r=evaluate_fixed_matches(a,b,[[0,0],[1,1],[2,2]])
        self.assertLess(r["matched_similarity"],.9)
        with self.assertRaises(ValueError):
            evaluate_fixed_matches(a,b,[[0,0],[1,0],[2,2]])

    def test_protocol_and_split_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root/"hcp",1);fixture(root/"oasis",2)
            prot=prepare(parse_args(["--hcp-dir",str(root/"hcp"),"--oasis-dir",str(root/"oasis"),
                "--hcp-age-unit","years","--oasis-age-unit","years","--hcp-group-column","Family",
                "--oasis-group-column","Family","--expected-rois","3","--confirm-roi-order",
                "--output",str(root/"protocol")]))
            manifest=json.loads((prot/"protocol.json").read_text())
            nt=manifest["temporal_support"]["common_samples_observed"]
            tab=pd.read_csv(prot/"subject_splits.csv",dtype={"ID":str,"group_id":str})
            dev=tab[(tab.cohort=="HCP")&(tab.split=="development")]
            ids=dev.ID.to_numpy()
            labels=np.zeros(len(ids)*3*nt,dtype=int)
            opts=dict(recording_ids=ids,sequence_recording_ids=np.repeat(ids,3),
                      sequence_roi_ids=np.tile(np.arange(3),len(ids)),
                      lengths=np.full(len(ids)*3,nt),n_states=2)
            out=build_profiles_from_protocol(prot,"HCP","development",labels,**opts)
            self.assertEqual(out.observations.sum(),len(ids)*3*nt)
            self.assertEqual(out.total_groups,dev.group_id.nunique())
            self.assertFalse(out.valid[1])
            with self.assertRaisesRegex(ValueError,"outside the frozen split"):
                build_profiles_from_protocol(prot,"HCP","test",labels,**opts)
            with self.assertRaisesRegex(ValueError,"all eligible recordings"):
                build_profiles_from_protocol(prot,"HCP","development",labels[:3*nt],
                    recording_ids=ids[:1],sequence_recording_ids=np.repeat(ids[:1],3),
                    sequence_roi_ids=np.arange(3),lengths=np.full(3,nt),n_states=2)
            # Even with protocol supplied, entry point is synthetic-only.
            result=run(prot,root/"out")
            report=json.loads((result/"profile_specification.json").read_text())
            self.assertEqual(report["real_recordings_processed"],0)
            self.assertEqual(report["hmm_fits"],0)
            self.assertTrue(pd.read_csv(result/"synthetic_checks.csv").passed.all())
            with self.assertRaises(FileExistsError):
                run(prot,result)


if __name__=="__main__":
    unittest.main()
