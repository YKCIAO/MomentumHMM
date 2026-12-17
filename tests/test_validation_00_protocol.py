"""Validation 00 tests using tiny trusted converter-format data."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.validation.protocol import parse_args, read_cohort, run, split_groups


def fixture(path, seed, months=False):
    path.mkdir()
    x=np.random.default_rng(seed).normal(size=(12,3,20)).astype("float32")
    x[0,0]=0  # one objectively excluded recording
    ids=np.array([f"{i:03d}" for i in range(len(x))],dtype=object)
    age=np.array([40+i*3 for i in range(len(x))],dtype=float)*(12 if months else 1)
    gender=np.array(["F","M"]*6,dtype=object)
    family=np.array([f"G{i//2}" for i in range(len(x))])
    np.save(path/"timeseries.npy",x)
    np.savez_compressed(path/"dataset.npz",timeseries=x,id=ids,age=age,gender=gender)
    pd.DataFrame(dict(ID=ids,Age=age,Gender=gender,Family=family)).to_csv(path/"metadata.csv",index=False)


def oasis_fixture(path, seed, months=False, missing=False):
    fixture(path, seed, months=months)
    with np.load(path/"dataset.npz", allow_pickle=True) as data:
        contents = {key: data[key] for key in data.files}
    labels = contents.pop("gender")
    raw = np.where(labels == "F", "Female", "Male").astype(object)
    code = np.where(labels == "F", 0., 1.)
    if missing:
        raw = np.full(len(labels), None, dtype=object)
        code = np.full(len(labels), np.nan)
    np.savez_compressed(path/"dataset.npz", **contents, gender_raw=raw, gender_code=code)
    tab = pd.read_csv(path/"metadata.csv", dtype={"ID": str})
    tab["Gender_raw"] = raw
    tab["Gender_code"] = code
    if missing:
        tab["Gender"] = "Unknown"
    tab.to_csv(path/"metadata.csv", index=False)


class ProtocolTests(unittest.TestCase):
    def test_oasis_gender_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"data"; oasis_fixture(p, 42)
            qc, meta = read_cohort(p, "OASIS", "years", "Family", False, 3, 2.2)
            self.assertEqual(meta["gender_verified_fields"], ["gender_raw", "gender_code"])
            self.assertEqual(qc.gender.iloc[0], "F")

    def test_oasis_all_gender_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"data"; oasis_fixture(p, 42, missing=True)
            qc, meta = read_cohort(p, "OASIS", "years", "Family", False, 3, 2.2)
            self.assertTrue(qc.gender.isna().all())
            self.assertEqual(meta["missing_gender_recordings"], len(qc))
            self.assertEqual(meta["eligible_recordings"], 11)
            self.assertEqual(len(split_groups(qc, .3, 99, 10)), len(qc))

    def test_oasis_gender_raw_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"data"; oasis_fixture(p, 42)
            tab = pd.read_csv(p/"metadata.csv", dtype={"ID": str})
            tab.loc[1, "Gender_raw"] = "Female"
            tab.to_csv(p/"metadata.csv", index=False)
            with self.assertRaisesRegex(ValueError, "Gender_raw metadata disagree"):
                read_cohort(p, "OASIS", "years", "Family", False, 3, 2.2)

    def test_oasis_gender_code_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"data"; oasis_fixture(p, 42)
            tab = pd.read_csv(p/"metadata.csv", dtype={"ID": str})
            tab.loc[1, "Gender_code"] = 0
            tab.to_csv(p/"metadata.csv", index=False)
            with self.assertRaisesRegex(ValueError, "Gender_code metadata disagree"):
                read_cohort(p, "OASIS", "years", "Family", False, 3, 2.2)

    def test_oasis_gender_missing_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"data"; oasis_fixture(p, 42)
            tab = pd.read_csv(p/"metadata.csv", dtype={"ID": str})
            tab.drop(columns="Gender_raw").to_csv(p/"metadata.csv", index=False)
            with self.assertRaisesRegex(ValueError, "requires metadata.csv Gender_raw"):
                read_cohort(p, "OASIS", "years", "Family", False, 3, 2.2)

    def test_grouped_split_and_qc(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"data";fixture(p,42,months=True)
            qc,meta=read_cohort(p,"OASIS","months","Family",False,3,2.2)
            self.assertEqual(meta["excluded_recordings"],1)
            self.assertEqual(qc.age_years.iloc[0],40)
            self.assertEqual(qc.ID.iloc[0],"000")
            self.assertEqual(qc.exclusion_reason.iloc[0],"constant_roi")
            a=split_groups(qc,.3,99,10)
            b=split_groups(qc,.3,99,10)
            pd.testing.assert_frame_equal(a,b)
            self.assertTrue(set(a.loc[a.split=="test","group_id"]).isdisjoint(
                set(a.loc[a.split=="development","group_id"])))
            self.assertEqual(a.split.iloc[0],"excluded")
            self.assertEqual(a.loc[a.split=="test","group_id"].nunique(),2)

    def test_reject_misalignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"data";fixture(p,42)
            tab=pd.read_csv(p/"metadata.csv",dtype={"ID":str})
            tab.iloc[::-1].to_csv(p/"metadata.csv",index=False)
            with self.assertRaisesRegex(ValueError,"IDs/order"):
                read_cohort(p,"HCP","years","Family",False,3,.8)

    def test_reject_changed_array(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"data";fixture(p,42)
            x=np.load(p/"timeseries.npy");x[-1,-1,-1]+=1;np.save(p/"timeseries.npy",x)
            with self.assertRaisesRegex(ValueError,"byte-identical"):
                read_cohort(p,"HCP","years","Family",False,3,.8)

    def test_integration_pending_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);fixture(base/"hcp",1);oasis_fixture(base/"oasis",2,months=True,missing=True)
            out=base/"result"
            args=parse_args(["--hcp-dir",str(base/"hcp"),"--oasis-dir",str(base/"oasis"),
                "--hcp-age-unit","years","--oasis-age-unit","months",
                "--hcp-group-column","Family","--oasis-group-column","Family",
                "--expected-rois","3","--output",str(out)])
            run(args)
            p=json.loads((out/"protocol.json").read_text())
            self.assertEqual(p["status"],"criteria_pending")
            self.assertEqual(p["split_status"],"frozen")
            self.assertEqual(p["rules"]["simulation_policy"],"deferred")
            self.assertEqual(p["settings"]["age_weight"],0)
            self.assertEqual(p["cohorts"][1]["gender_verified_fields"], ["gender_raw", "gender_code"])
            self.assertEqual(p["cohorts"][1]["missing_gender_recordings"], 12)
            s=pd.read_csv(out/"subject_splits.csv",dtype={"ID":str})
            self.assertEqual(len(s),24)
            self.assertEqual((s.split=="excluded").sum(),2)
            self.assertNotIn("age_years",s.columns)
            self.assertEqual(p["temporal_support"]["common_samples_before_differencing"],7)
            self.assertEqual(p["temporal_support"]["common_samples_observed"],6)
            with self.assertRaises(FileExistsError):
                run(args)

    def test_explicit_independent_id_confirmation_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"data";fixture(p,42)
            with self.assertRaisesRegex(ValueError,"confirm"):
                read_cohort(p,"HCP","years",None,False,3,.8)


if __name__=="__main__":
    unittest.main()
