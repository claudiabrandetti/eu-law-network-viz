"""Offline regression tests for the Institutional Alignment protocol and corpus."""
import json
import sys
import unittest
from pathlib import Path

import pandas as pd

from scripts import ROOT
from scripts.analysis.institutional_alignment import (MANIFEST_PATH, article_units, build_luna_preflight,
                                     document_profiles, finalize_l4_inventory, quality_report,
                                     read_protocol)


class InstitutionalAlignmentTests(unittest.TestCase):
    def test_protocol_is_balanced_and_hypotheses_are_frozen(self):
        protocol = read_protocol()
        frame = pd.DataFrame(protocol["documents"])
        self.assertEqual(len(frame), 9)
        self.assertEqual(set(frame.groupby("family").size()), {3})
        self.assertEqual(set(frame.groupby("group").size()), {3})
        self.assertEqual(set(protocol["hypotheses"]), {"H1", "H2", "H3", "H4"})
        self.assertTrue(all(protocol["unit_rules"][key] for key in protocol["unit_rules"]))

    def test_legal_parser_separates_annexes_and_preserves_all_words(self):
        source = """Article 1
Scope
1. Establishes the scope.
Article 2
Powers
1. Establishes powers.
Article 3
Duration
1. Establishes duration.
ANNEX I
DETAILS
1. A technical table entry.
"""
        units = article_units(source)
        self.assertEqual([unit["unit_id"] for unit in units], ["art_1", "art_2", "art_3", "annex_i"])
        self.assertEqual(" ".join(unit["text"] for unit in units).split(), source.split())

    def test_official_source_manifest_and_hashes_are_valid(self):
        self.assertTrue(MANIFEST_PATH.is_file())
        quality = quality_report()
        self.assertEqual(len(quality), 9)
        self.assertTrue(quality[["source_hash_ok", "text_hash_ok", "unit_count_ok",
                                "nonempty_units", "no_replacement_char"]].all().all())

    def test_l4_inventory_is_heading_only_and_preclassified(self):
        sections = finalize_l4_inventory()
        eligible = sections.loc[sections.eligible.astype(str).str.lower().eq("true")]
        self.assertEqual(set(eligible.document_id), {"mifid_framework", "mar_framework", "emir_framework"})
        self.assertEqual(len(eligible), 25)
        self.assertFalse(eligible.group.eq("guideline").any())

    def test_profiles_use_equal_unit_means_and_word_weighted_sensitivity(self):
        units = pd.DataFrame([
            {"document_id": "a", "unit_id": "1", "family": "MiFID", "group": "framework",
             "lamf_L1": 100., "lamf_L2": 0., "lamf_L3": 0., "lamf_L4": 0., "n_tokens_labeled": 1},
            {"document_id": "a", "unit_id": "2", "family": "MiFID", "group": "framework",
             "lamf_L1": 0., "lamf_L2": 100., "lamf_L3": 0., "lamf_L4": 0., "n_tokens_labeled": 9},
        ])
        equal = document_profiles(units)
        weighted = document_profiles(units, word_weighted=True)
        self.assertAlmostEqual(equal.iloc[0].lamf_L1, 50.)
        self.assertAlmostEqual(weighted.iloc[0].lamf_L1, 10.)

    def test_preflight_is_offline_and_within_projected_remaining_budget(self):
        report = build_luna_preflight()
        self.assertEqual(report["api_calls_made"], 0)
        self.assertEqual(report["requests"], sum(row["unit_count"] for row in json.loads(
            MANIFEST_PATH.read_text(encoding="utf-8"))["documents"]))
        self.assertLess(report["projected_with_contingency_usd"], report["budget_usd"])


if __name__ == "__main__":
    unittest.main()
