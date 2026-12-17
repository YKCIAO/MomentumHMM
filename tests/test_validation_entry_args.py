"""Checks for local Run/Debug settings and command-line precedence."""
import unittest
from pathlib import Path
from unittest.mock import patch

from src.validation.entry_args import resolve_argv
from src.validation.protocol import parse_args


class EntryArgsTests(unittest.TestCase):
    def test_types_and_spaces(self):
        opts = {"input_file": Path("/tmp/data with spaces"),
                "count": 0, "enabled": True, "disabled": False,
                "unset": None, "grid": [0.7, 1.1], "snr": [float("inf"), 10]}
        self.assertEqual(resolve_argv(opts, []), [
            "--input-file", "/tmp/data with spaces", "--count", "0", "--enabled",
            "--grid", "0.7", "1.1", "--snr", "inf", "10"])

    def test_cli_wins_without_merging(self):
        self.assertEqual(resolve_argv({"quick": True}, ["--help"]), ["--help"])
        with patch("sys.argv", ["script.py", "--starts", "2"]):
            self.assertEqual(resolve_argv({"quick": True}), ["--starts", "2"])

    def test_empty_list_is_not_silently_ignored(self):
        with self.assertRaises(ValueError):
            resolve_argv({"grid": []}, [])

    def test_protocol_uses_existing_parser(self):
        opts = {"hcp_dir": "/tmp/hcp", "oasis_dir": "/tmp/oasis",
                "hcp_age_unit": "months", "oasis_age_unit": "years",
                "hcp_group_column": "FamilyID", "oasis_group_column": "ParticipantID",
                "test_fraction": 0.3}
        args = parse_args(resolve_argv(opts, []))
        self.assertEqual(args.hcp_dir, Path("/tmp/hcp"))
        self.assertEqual(args.hcp_age_unit, "months")
        self.assertEqual(args.hcp_group_column, "FamilyID")
        self.assertFalse(args.assume_independent_ids)
        self.assertFalse(args.confirm_criteria)


if __name__ == "__main__":
    unittest.main()
