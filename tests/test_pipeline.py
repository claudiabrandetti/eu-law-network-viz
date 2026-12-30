"""Offline unit and regression tests. No API credentials are used."""
import hashlib
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from scripts.analysis.analysis_core import (aggregate_acts, deterministic_partition, diffuse, load_edges,
                           evaluate_partitions, normalized_entropy, provision_token_counts,
                           reaggregate_fragments)
from scripts.classification.classification import (Config, Unit, checkpoint, coded_template, parse_response, prompt_text, request,
                            unassigned_summary)
from scripts.acquisition.corpus import FDI, PROC, INPUTS, targets, inference_units
from scripts.acquisition.normattiva import article_pages
from scripts.analysis.post_split_routing import _article_endpoint, deduplicate_edges, documentary_routes
from scripts.utilities.rebuild_offline import calculate, partitions, route_network, verify_inputs, induced_edges
from scripts.analysis.compare_luna_qwen import word_agreement
from scripts.analysis.sensitivity_analysis import diffusion_sensitivity_data, splitting_sensitivity_data


class CrossModelRobustnessTests(unittest.TestCase):
    def test_word_agreement_counts_abstentions_and_exact_boundaries(self):
        qwen = {"act": [{"id": "1", "txt": "one two three four", "provisions": [
            {"start": 1, "end": 2, "label": "L1"},
            {"start": 3, "end": 4, "label": "unassigned"}]}]}
        luna = {"act": [{"id": "1", "txt": "one two three four", "provisions": [
            {"start": 1, "end": 1, "label": "L1"},
            {"start": 2, "end": 2, "label": "L2"},
            {"start": 3, "end": 4, "label": "unassigned"}]}]}
        result = word_agreement(qwen, luna)
        self.assertEqual(result["word_count_including_abstentions"], 4)
        self.assertEqual(result["jointly_assigned_word_count"], 2)
        self.assertEqual(result["confusion_qwen_rows_luna_columns"][0][1], 1)
        self.assertEqual(result["confusion_qwen_rows_luna_columns"][4][4], 2)
        self.assertAlmostEqual(result["boundary_f1"], 2 / 3)
        self.assertAlmostEqual(result["agreement_pct_among_jointly_assigned"], 50)

    def test_sensitivity_grids_reuse_canonical_functions(self):
        articles = pd.DataFrame([
            {"celex": "a", "articolo_id": str(i), "lamf_L1": 100., "lamf_L2": 0.,
             "lamf_L3": 0., "lamf_L4": 0., "entropy": 0., "dominant_lamf": "L1"}
            for i in range(1, 9)
        ])
        acts = pd.DataFrame([{"celex": "a", "n_articles": 8, "hybridity_score": .5,
                              "lamf_L1": 100., "lamf_L2": 0., "lamf_L3": 0., "lamf_L4": 0.}])
        edges = pd.DataFrame(columns=["src_slug", "dst_slug", "type", "family", "w"])
        self.assertEqual(len(diffusion_sensitivity_data("d", articles, acts, edges,
                                                        model="qwen", sample="matched")), 6)
        grid = splitting_sensitivity_data("d", articles, acts, model="qwen", sample="matched")
        self.assertEqual(len(grid), 81)
        self.assertEqual(int(grid.canonical_thresholds.sum()), 1)

    def test_cached_splitting_grid_matches_reference_evaluator(self):
        profiles = []
        for i in range(12):
            l1 = 90 - i * 5
            l2 = i * 5
            profiles.append({"celex": "a", "articolo_id": str(i + 1), "lamf_L1": float(l1),
                "lamf_L2": float(l2), "lamf_L3": 0., "lamf_L4": 10.,
                "entropy": normalized_entropy([l1, l2, 0, 10]),
                "dominant_lamf": max(("L1", "L2", "L3", "L4"),
                                     key=lambda level: {"L1": l1, "L2": l2, "L3": 0, "L4": 10}[level])})
        articles = pd.DataFrame(profiles)
        acts = aggregate_acts(articles)
        grid = splitting_sensitivity_data("d", articles, acts, model="qwen", sample="matched")
        for row in grid.itertuples(index=False):
            _, _, before, after, reduction = evaluate_partitions(
                articles, acts, row.hybridity_threshold, row.min_articles,
                row.min_block, row.min_improvement)
            self.assertAlmostEqual(row.H_before_paired, before)
            self.assertAlmostEqual(row.H_after_paired, after)
            self.assertAlmostEqual(row.relative_reduction, reduction)


class DocumentaryRoutingTests(unittest.TestCase):
    def setUp(self):
        self.split = {"splits": {
            "a": {"blocks": [{"block_id": "a__L1", "article_ids": ["art9"]}]},
            "l_136_2010": {"blocks": [
                {"block_id": "l_136_2010__L1", "article_ids": ["art1", "art2"]},
                {"block_id": "l_136_2010__L4", "article_ids": ["art1bis"]}]}}}

    def scan(self, text, kind="CITES"):
        edge = SimpleNamespace(src_slug="a", dst_slug="l_136_2010", type=kind, family="ref", w=1)
        routes, evidence = documentary_routes(
            self.split, {"a": [{"id": "art9", "txt": text}]}, [edge])
        for item in evidence.values():
            self.assertEqual(text[item["start_char"]:item["end_char_exclusive"]], item["quote"])
        return deduplicate_edges([r for group in routes.values() for r in group]), evidence

    def test_multiple_locators_and_repeated_mentions(self):
        text = "Articoli 1, comma 5, e 2, comma 4, della legge 13 agosto 2010, n. 136. "
        routes, evidence = self.scan(text * 2)
        self.assertEqual({r["target_article"] for r in evidence.values()}, {"art1", "art2"})
        self.assertEqual(len(routes), 1)
        self.assertEqual(routes[0]["w"], 1)
        self.assertEqual(len(routes[0]["evidence_ids"]), 4)

    def test_exact_suffix_and_relation_type(self):
        text = "Articolo 1-bis della legge n. 136 del 2010"
        routes, _ = self.scan(text)
        self.assertEqual(routes[0]["target"], "l_136_2010__L4")
        for kind in ("AMENDS", "REPEALS", "BASED_ON", "IMPLEMENTED_BY", "DEROGATES"):
            self.assertFalse(self.scan(text, kind)[0])
        self.assertTrue(self.scan("Non si applica l'" + text, "DEROGATES")[0])
        for other in ("articolo 1-ter della legge 136/2010",
                      "articolo 1 del decreto-legge 136/2010",
                      "articolo 1 della legge 136/2011",
                      "articolo 1 del codice. Legge 136/2010"):
            self.assertFalse(self.scan(other)[0])

    def test_whole_act_reference_requires_an_intact_destination(self):
        text = "Legge 13 agosto 2010, n. 136"
        self.assertFalse(self.scan(text)[0])
        del self.split["splits"]["l_136_2010"]
        routes, evidence = self.scan(text)
        self.assertEqual(routes[0]["target"], "l_136_2010")
        self.assertIsNone(next(iter(evidence.values()))["target_article"])



    def test_operator_attachment_and_direction(self):
        ref = "articolo 1, comma 3, della legge 136/2010"
        self.assertTrue(self.scan("Ai sensi dell’" + ref, "BASED_ON")[0])
        self.assertFalse(self.scan("Ai sensi del regolamento. " + ref, "BASED_ON")[0])
        self.assertTrue(self.scan("L'" + ref + " è abrogato", "REPEALS")[0])
        self.assertTrue(self.scan("All'" + ref + " sono apportate le seguenti modificazioni", "AMENDS")[0])
        self.assertFalse(self.scan(ref + ". Un altro articolo è modificato", "AMENDS")[0])
        self.assertFalse(self.scan("Ai sensi dell'" + ref + " è abrogato il decreto", "REPEALS")[0])
        self.assertFalse(self.scan("Il comma è abrogato dalla legge 136/2010", "REPEALS")[0])
        self.assertFalse(self.scan("In deroga all'" + ref, "AMENDS")[0])
        self.assertTrue(self.scan("In deroga all'" + ref, "DEROGATES")[0])

    def test_preamble_requires_intact_source_and_explicit_target(self):
        edge = SimpleNamespace(src_slug="b", dst_slug="32020R0012", type="BASED_ON", family="ref", w=1)
        self.split["splits"][edge.dst_slug] = {"blocks":[{"block_id":edge.dst_slug+"__L1","article_ids":["3"]}]}
        text = "Having regard to Regulation (EU) 2020/12 on trade, and in particular Article 3(1) thereof,"
        def scan(value):
            return documentary_routes(self.split, {}, [edge], preambles={edge.src_slug:value})
        self.assertTrue(scan(text)[0])
        self.assertFalse(scan(text.replace("2020/12", "2020/123"))[0])
        self.assertFalse(scan(text.replace("on trade", "and Regulation (EU) 2020/13"))[0])
        self.assertFalse(scan(text.replace("Article 3", "Article 4"))[0])
        edge.src_slug = "a"
        self.assertFalse(scan(text)[0])

    def test_amending_list_excludes_incidental_references_and_annexes(self):
        edge = SimpleNamespace(src_slug="b", dst_slug="32020R0012", type="AMENDS", family="ref", w=1)
        self.split["splits"][edge.dst_slug] = {"blocks":[{"block_id":edge.dst_slug+"__L1","article_ids":["3","4"]}]}
        def scan(text):
            return documentary_routes(self.split, {"b":[{"id":"7","txt":text}]}, [edge])
        text = "Regulation (EU) 2020/12 is amended as follows: (1) Article 3 is replaced by a reference to Article 4."
        self.assertEqual([x["target_article"] for x in scan(text)[1].values()], ["3"])
        self.assertFalse(scan("Annex I to Regulation (EU) 2020/12 is amended.")[0])


def span(start=1, end=3, label="level_1"):
    return dict(start=start, end=end, label=label, reason="Fixture")


def reply(u, spans):
    return json.dumps(dict(document_name=u.act, classifications={
        u.id: dict(article_id=u.article, comma_id=None, provisions=spans)}))


class Classification(unittest.TestCase):
    def setUp(self):
        self.u = Unit("A", "1", "one\ttwo\nthird", "context")
        self.raw = reply(self.u, [span()])

    def test_unassigned_reason_codes_and_legacy_compatibility(self):
        for reason in ("MULTIPLE_FUNCTIONS: L1 and L4 coexist",
                       "INSUFFICIENT_CONTEXT: Missing antecedent",
                       "UNDETERMINED_FUNCTION: Function unclear",
                       "NO_SUBSTANTIVE_CONTENT: Editorial notice"):
            item = dict(span(label="unassigned"), reason=reason)
            self.assertEqual(parse_response(self.u, reply(self.u, [item]), "stop", reason_codes=True), [item])
        for reason in ("legacy", "MULTIPLE_FUNCTIONS: L1", "NO_SUBSTANTIVE_CONTENT:",
                       "OTHER: Unknown", "TECHNICAL_ERROR: Processing failed"):
            item = dict(span(label="unassigned"), reason=reason)
            with self.assertRaises(ValueError):
                parse_response(self.u, reply(self.u, [item]), "stop", reason_codes=True)
            self.assertEqual(parse_response(self.u, reply(self.u, [item]), "stop"), [item])

    def test_coded_prompt_matches_validator_and_legacy_prompt_is_uncoded(self):
        template = prompt_text()
        self.assertTrue(coded_template(template))
        self.assertFalse(coded_template(prompt_text("gpt41mini_v1")))
        with self.assertRaisesRegex(ValueError, "do not match the validator"):
            coded_template(template.replace("UNDETERMINED_FUNCTION:", "TECHNICAL_ERROR:"))

    def test_reason_summary_preserves_source_and_denominator(self):
        rows = [dict(resolved_words=10, unassigned_words=[
            dict(source="llm", reason="MULTIPLE_FUNCTIONS", words=2),
            dict(source="deterministic", reason="NO_SUBSTANTIVE_CONTENT", words=1)]),
            dict(resolved_words=0, unassigned_words=[])]
        result = unassigned_summary(rows)
        self.assertEqual(result["resolved_words"], 10)
        self.assertEqual(result["unresolved_units"], 1)
        self.assertEqual({(r["source"], r["reason"]): r["share_of_resolved_words"]
                          for r in result["counts"] if r["words"]},
                         {("llm", "MULTIPLE_FUNCTIONS"): .2,
                          ("deterministic", "NO_SUBSTANTIVE_CONTENT"): .1})
        self.assertEqual(len(result["counts"]), 6)

    def test_unassigned_provenance_counts_source_positions(self):
        from scripts.classification.classification import validated_units
        u = replace(self.u, notices=((2, 2, "editorial notice"),))
        spans = [dict(span(1, 1, "unassigned"), reason="MULTIPLE_FUNCTIONS: L1 and L4"),
                 dict(span(2, 2, "unassigned"), reason="editorial notice"),
                 dict(span(3, 3, "unassigned"), reason="structural marker")]
        with patch("scripts.acquisition.corpus.structural_positions", return_value={u.id: {3: "structural marker"}}), \
             patch("scripts.classification.classification.checkpoint", return_value=spans), \
             patch("scripts.classification.classification.resolve_response", return_value=spans):
            row = next(validated_units([u], "test-cache", Config()))[2]
        counts = {(x["source"], x["reason"]): x["words"] for x in row["unassigned_words"]}
        self.assertEqual(counts, {("llm", "MULTIPLE_FUNCTIONS"): 1,
                                  ("deterministic", "NO_SUBSTANTIVE_CONTENT"): 2})

    def test_packed_archive_inventory_and_read_only_members(self):
        from scripts import ROOT
        from scripts.utilities.archive_io import open_archive, ZipPath
        from scripts.utilities.build_provenance_manifest import historical_inventory
        for name in ("luna", "institutional_alignment_luna", "historical"):
            folder = ROOT / "data/archives" / name
            self.assertEqual([p.name for p in folder.iterdir()], ["records.zip"])
            self.assertIsInstance(open_archive(folder), ZipPath)
        expected = json.loads((ROOT / "data/provenance/classifications.json").read_bytes())
        self.assertEqual(historical_inventory(), expected)

    def test_archived_prompt_matches_study_manifest(self):
        from scripts.classification.classification import ROOT
        from scripts.utilities.build_provenance_manifest import text_hash
        manifest = json.loads((ROOT / "data/provenance/study_inputs.json").read_text())
        self.assertEqual(text_hash(ROOT / "prompts/classification_gpt41mini_v1.txt"),
                         manifest["prompts/classification.txt"])
        self.assertNotEqual(prompt_text(), prompt_text("gpt41mini_v1"))

    def test_definitive_archive_manifests(self):
        from scripts.classification.classification import ROOT
        from scripts.utilities.build_provenance_manifest import verify_archive
        for name in ("luna", "institutional_alignment_luna"):
            self.assertTrue(verify_archive(ROOT / "data/archives" / name))

    def test_recovery_keeps_only_unambiguous_positions(self):
        from scripts.classification.classification import normalize_partition
        rows = [span(1,2), span(3,2,"unassigned"), span(2,3)]
        result = normalize_partition(rows, 3, {})
        self.assertEqual(provision_token_counts(result, self.u.text)["L1"], 3)
        self.assertEqual(rows[2]["start"], 2)
        for invalid in ([span(1,2),span(2,3,"level_2")],
                        [span(1,2),span(3,2),span(3,3)],
                        [span(1,4)], [span(2,3)], [span(1,1),span(3,3)]):
            with self.assertRaises(ValueError):
                normalize_partition(invalid, 3, {})
        for raw in (reply(self.u, [span(2,3)]), self.raw):
            spans = parse_response(self.u, raw, "stop", structural={1:"Source number"})
            self.assertEqual(spans[0]["label"], "unassigned")
            self.assertEqual(provision_token_counts(spans, self.u.text)["L1"], 2)
        with self.assertRaises(ValueError):
            parse_response(self.u, self.raw, "length", structural={})

    def test_recovery_preserves_primary_record(self):
        from scripts.classification.classification import resolve_response
        client = Mock()
        def response(raw):
            return SimpleNamespace(model="test", usage=None, choices=[
                SimpleNamespace(message=SimpleNamespace(content=raw),finish_reason="stop")])
        client.chat.completions.create.side_effect = [response(reply(self.u,[span(1,2)])),
                                                      response(self.raw)]
        with tempfile.TemporaryDirectory() as cache:
            c, t = Config(), prompt_text()
            audit = {}
            self.assertIsNone(checkpoint(self.u,c,t,cache,client=client,audit=audit))
            self.assertIsNone(resolve_response(self.u,c,t,cache,None,audit,{}))
            self.assertEqual(audit["resolution"], "needs_retry")
            retry = replace(self.u,retry=True)
            self.assertNotEqual(request(self.u,c,t),request(retry,c,t))
            checkpoint(retry,c,t,cache,client=client)
            self.assertEqual(resolve_response(self.u,c,t,cache,None,audit,{}), [span()])
            self.assertEqual(audit["resolution"], "retry_valid")
            self.assertIsNone(checkpoint(self.u,c,t,cache))
            self.assertEqual(client.chat.completions.create.call_count, 2)

    def test_bounds_and_types(self):
        for spans in [[], [span(0)], [span(2)], [span(end=2)], [span(end=4)],
                      [span(True)], [span(1.0)], [span(label="L1")], [span(label=None)],
                      [span(), span(2, 1)], [span(1,1),span(3,3)], [span(1,2),span(2,3)],
                      [span(1,2),span(3,3),span(4,3)], [{}], [None]]:
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                provision_token_counts(spans, self.u.text)

    def test_envelope_and_finish(self):
        for bad in ["{", "null", self.raw.replace("A__1", "B__1"),
                    self.raw.replace('"A"', '"X"'), self.raw.replace('"1"', '"2"'),
                    self.raw.replace("null", "1"), self.raw.replace("{", '{"a":1,"a":2,', 1)]:
            with self.assertRaises(ValueError):
                parse_response(self.u, bad, "stop")
        for reason in ["length", "content_filter", None]:
            with self.assertRaises(ValueError):
                parse_response(self.u, self.raw, reason)
        with self.assertRaises(ValueError):
            parse_response(self.u, self.raw, "stop", "refused")

    def test_full_target_and_context(self):
        text = request(self.u, Config(context_chars=4), prompt_text())["messages"][0]["content"]
        self.assertIn("N=3\n(1)one (2)two (3)third", text)
        self.assertIn("\ncont\n", text)
        self.assertNotIn("{{", text)

    def test_api_error_diagnostics(self):
        client = Mock()
        error = RuntimeError("private response body")
        error.status_code = 429
        error.code = "insufficient_quota"
        client.chat.completions.create.side_effect = error
        with tempfile.TemporaryDirectory() as cache:
            with self.assertRaisesRegex(RuntimeError, "429, code insufficient_quota"):
                checkpoint(self.u, Config(), prompt_text(), cache, client=client)
            saved = next(Path(cache).rglob("*.json")).read_text(encoding="utf-8")
            self.assertIn("insufficient_quota", saved)
            self.assertNotIn("private response body", saved)
            self.assertIsNone(checkpoint(self.u, Config(), prompt_text(), cache, client=client))
            client.chat.completions.create.assert_called_once()
        body_client = Mock()
        body_error = RuntimeError("private response body")
        body_error.status_code = 401
        body_error.body = {"error": {"code": "ip_not_authorized", "message": "private response body"}}
        body_client.chat.completions.create.side_effect = body_error
        with tempfile.TemporaryDirectory() as cache:
            with self.assertRaisesRegex(RuntimeError, "401, code ip_not_authorized"):
                checkpoint(self.u, Config(), prompt_text(), cache, client=body_client)
            saved = next(Path(cache).rglob("*.json")).read_text(encoding="utf-8")
            self.assertIn("ip_not_authorized", saved)
            self.assertNotIn("private response body", saved)

    def test_checkpoint_and_retry(self):
        client = Mock()
        def response(reason):
            return SimpleNamespace(model="test", usage=None, choices=[
                SimpleNamespace(message=SimpleNamespace(content=self.raw), finish_reason=reason)])
        client.chat.completions.create.side_effect = [response("length"), response("stop")]
        with tempfile.TemporaryDirectory() as cache, patch("scripts.classification.classification.time.sleep"):
            t, c = prompt_text(), Config()
            result = checkpoint(self.u,c,t,cache,client=client,max_attempts=2)
            self.assertEqual(result, [span()])
            self.assertEqual(len(list(Path(cache).rglob("*.json"))), 2)
            self.assertEqual(checkpoint(self.u,c,t,cache,client=client), result)
            self.assertEqual(client.chat.completions.create.call_count, 2)
            for u, cfg, template in [(replace(self.u,text="other"),c,t),
                                      (replace(self.u,context="new"),c,t),
                                      (self.u,replace(c,model="different"),t),
                                      (self.u,c,t+" "), (self.u,replace(c,max_completion_tokens=50),t)]:
                self.assertIsNone(checkpoint(u,cfg,template,cache))

    def test_unassigned_and_fragment_weight(self):
        units = [replace(self.u,fragment="_p1"),replace(self.u,fragment="_p2",text="four"),
                 replace(self.u,article="2"),replace(self.u,article="3")]
        replies = dict(zip([u.id for u in units],[[span()],[span(1,1,"level_2")],
                       [span(1,2,"unassigned"),span(3,3,"level_2")],[span(label="unassigned")]]))
        table = reaggregate_fragments(units,replies)
        self.assertEqual(table.lamf_L1.tolist(),[75,0])
        self.assertEqual(aggregate_acts(table).lamf_L1.iloc[0],37.5)
        del replies[units[1].id]
        with self.assertRaises(ValueError):
            reaggregate_fragments(units,replies)

    def test_resume_after_rejection(self):
        from scripts.classification.classification import run_once, pending_path
        client = Mock()
        error = RuntimeError("rejected")
        error.status_code = 429
        client.chat.completions.create.side_effect = [error, TimeoutError()]
        second = replace(self.u, article="2")
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            args = (client, [self.u, second], 2, Config(), prompt_text(), cache, 1)
            with self.assertRaisesRegex(RuntimeError, "429"):
                run_once(*args)
            client.chat.completions.create.assert_called_once()
            with self.assertRaisesRegex(RuntimeError, "TimeoutError"):
                run_once(*args)
            self.assertTrue(pending_path(cache, second.id).exists())
            with self.assertRaisesRegex(RuntimeError, "Interrupted request"):
                run_once(*args)
            self.assertEqual(client.chat.completions.create.call_count, 2)

    def test_explicit_reopening(self):
        from scripts.classification.classification import archive_rejection, run_once
        client = Mock()
        error = RuntimeError("rejected")
        error.status_code = 429
        client.chat.completions.create.side_effect = [error, TimeoutError()]
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            args = (client, [self.u], 1, Config(), prompt_text(), cache, 1)
            with self.assertRaisesRegex(RuntimeError, "429"):
                run_once(*args)
            archive_rejection(cache, self.u.id)
            self.assertEqual(len(list(cache.rglob("*.json.archived"))), 1)
            with self.assertRaisesRegex(RuntimeError, "TimeoutError"):
                run_once(*args)
            with self.assertRaises(ValueError):
                archive_rejection(cache, self.u.id)
            with self.assertRaisesRegex(RuntimeError, "Interrupted request"):
                run_once(*args)

    def test_editorial_notices(self):
        from scripts.acquisition.corpus import WHOLE_NOTICE, notice_ranges
        self.assertTrue(WHOLE_NOTICE.fullmatch("((ARTICOLO ABROGATO DAL D.LGS. 18 APRILE 2016, N. 50 ))"))
        self.assertFalse(WHOLE_NOTICE.fullmatch("Il presente articolo abroga il decreto."))
        self.assertFalse(notice_ranges("1. Il comma 2 è abrogato."))
        text = "Before 31. COMMA ABROGATO DAL D.LGS. 22 GENNAIO 2016, N. 10 . " \
               "32. ((COMMA SOPPRESSO DALLA L. 5 APRILE 2021, N. 36 )) . After"
        u = replace(self.u, text=text, notices=notice_ranges(text))
        self.assertEqual(len(u.notices), 2)
        self.assertEqual(u.indexed_words()[0], ["Before","After"])
        self.assertIn("(1)Before (2)After", request(u, Config(), prompt_text())["messages"][0]["content"])
        result = parse_response(u, reply(u, [span(1,2)]), "stop")
        self.assertEqual([s["label"] for s in result], ["level_1","unassigned","unassigned","level_1"])
        self.assertEqual(result[-1]["end"], len(text.split()))
        self.assertEqual(provision_token_counts(result, text)["L1"], 2)
        with self.assertRaises(ValueError):
            parse_response(u, reply(u, [span(1,1)]), "stop")
        self.assertNotEqual(u.cache_id, replace(u, notices=()).cache_id)

    def test_structured_boundaries(self):
        from bs4 import BeautifulSoup
        from scripts.acquisition.corpus import split_article
        paragraphs = BeautifulSoup('<p><b class="pointedList-first-akn">a b</b>'
                                   '<b class="pointedList-rest-akn">c d</b></p><p>e</p>',
                                   'html.parser').find_all('p')
        u = replace(self.u, text="Heading a b c d e")
        parts = split_article(u, paragraphs, limit=3)
        self.assertEqual([p.text for p in parts], ["Heading a b", "c d e"])
        self.assertEqual([p.fragment for p in parts], ["_p1", "_p2"])
        with self.assertRaises(ValueError):
            split_article(replace(u, text="Heading a b x d e"), paragraphs, limit=3)

    def test_segmented_rebuild(self):
        from scripts.utilities.rebuild_offline import verified_profiles
        whole = replace(self.u, text="one two three four")
        control = replace(self.u, article="2")
        parts = [replace(whole, text="one two three", fragment="_p1"),
                 replace(whole, text="four", fragment="_p2"), control]
        state = ["valid"]
        def read(unit, *args, audit):
            if unit == parts[1]:
                audit.update(status=state[0])
                return [span(1, 1, "level_2")] if state[0] == "valid" else None
            return [span()]
        with patch("scripts.utilities.rebuild_offline.targets", return_value=[whole, control]), \
                patch("scripts.utilities.rebuild_offline.inference_units", return_value=parts), \
                patch("scripts.classification.classification.checkpoint", side_effect=read):
            articles, maps = verified_profiles(PROC, None, Config())
            self.assertEqual(len(articles), 2)
            self.assertEqual(articles.iloc[0].lamf_L1, 75)
            self.assertEqual(maps["A"][0]["txt"], whole.text)
            self.assertEqual(maps["A"][0]["provisions"][1]["start"], 4)
            state[0] = "invalid"
            articles, maps = verified_profiles(PROC, None, Config())
            self.assertEqual(list(articles.articolo_id), ["2"])
            self.assertEqual(len(articles.attrs["failures"]), 1)
            state[0] = "api_error"
            with self.assertRaises(ValueError):
                verified_profiles(PROC, None, Config())

    def test_long_article_reuse(self):
        from scripts.classification.classification import run_once
        u = replace(self.u, act="l_145_2018", article="art1")
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            model="test", usage=SimpleNamespace(model_dump=lambda: dict(prompt_tokens=250, completion_tokens=100)),
            choices=[SimpleNamespace(message=SimpleNamespace(content=reply(u, [span()])), finish_reason="stop")])
        with tempfile.TemporaryDirectory() as folder:
            args = (client, [u], 1, Config(), prompt_text(), Path(folder), 1)
            run_once(*args)
            run_once(*args)
            client.chat.completions.create.assert_called_once()
            self.assertEqual(client.chat.completions.create.call_args.kwargs["max_completion_tokens"], 32768)
            self.assertEqual(request(self.u, Config(), prompt_text())["max_completion_tokens"], 8000)
            audit = {}
            self.assertEqual(checkpoint(u, Config(), prompt_text(), folder, audit=audit), [span()])
            self.assertEqual(audit["identity"]["config"]["max_completion_tokens"], 32768)

    def test_one_domain_per_run(self):
        from scripts.classification.classification import infer
        for domain in (PROC, FDI):
            with patch("scripts.utilities.rebuild_offline.verify_inputs") as verify, \
                    patch("scripts.acquisition.corpus.targets", return_value=[self.u]) as load, \
                    patch("scripts.classification.classification.infer_units") as run:
                infer(cache=Path("work/test"), limit=1, ceiling=1, domain=domain)
                verify.assert_called_once_with(domain)
                load.assert_called_once_with(domain)
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0], [self.u])
        with self.assertRaises(ValueError):
            infer(cache=Path("work/test"), limit=1, ceiling=1, domain=None)
        with self.assertRaises(TypeError):
            infer(cache=Path("work/test"), limit=1, ceiling=1)

    def test_scoped_manifest(self):
        for domain, other in [(PROC, FDI), (FDI, PROC)]:
            manifest = verify_inputs(domain)
            self.assertTrue(any(domain in path for path in manifest))
            self.assertFalse(any(other in path for path in manifest))
            self.assertEqual("data/snapshots/fdi_screening.csv" in manifest, domain == FDI)

    def test_paid_runner_guard(self):
        from scripts.classification.classification import run_once
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            model="test", usage=SimpleNamespace(model_dump=lambda: dict(prompt_tokens=250, completion_tokens=100)),
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.raw), finish_reason="length")])
        with tempfile.TemporaryDirectory() as folder:
            args = (client,[self.u],1,Config(),prompt_text(),Path(folder))
            run_once(*args, ceiling=.001)
            client.chat.completions.create.assert_not_called()
            run_once(*args, ceiling=1)
            run_once(*args, ceiling=1)
            client.chat.completions.create.assert_called_once()

    def test_failed_response_excluded_but_missing_blocks(self):
        from scripts.utilities.rebuild_offline import verified_profiles
        second = replace(self.u,article="2")
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            model="test", usage=None, choices=[SimpleNamespace(message=SimpleNamespace(content=self.raw),finish_reason="stop")])
        with tempfile.TemporaryDirectory() as folder, patch("scripts.utilities.rebuild_offline.targets",return_value=[self.u,second]):
            checkpoint(self.u,Config(),prompt_text("gpt41mini_v1"),folder,client=client)
            with self.assertRaises(ValueError):
                verified_profiles(FDI,folder,Config())
            checkpoint(second,Config(),prompt_text("gpt41mini_v1"),folder,client=client)
            articles, _ = verified_profiles(FDI,folder,Config())
            self.assertEqual(len(articles),1)
            self.assertEqual(articles.attrs["failures"][0]["article_id"],"2")

    def test_pre_comma_text(self):
        from scripts.acquisition.normattiva import structured_body
        for following in ("", "Second"):
            html = ('<div class="bodyTesto"><div class="article-pre-comma-text-akn">First</div>'
                    f'<div class="art-commi-div-akn">{following}</div>'
                    '<div class="art_aggiornamento-akn">Editorial note</div></div>')
            self.assertEqual(structured_body(html)[1], ("First " + following).strip())

    def test_navigation(self):
        html = "".join(f"""<a class="numero_articolo" onclick="showArticle('/atto/caricaArticolo?art.flagTipoArticolo=0&art.idArticolo=1&art.idSottoArticolo={sub}&art.versione={v}&art.progressivo={part}')">{label}</a>"""
                       for sub,v,part,label in [(1,3,1,"1 (commi 1-100)"),(1,3,2,"1 (commi 101-200)"),
                                                 (1,2,1,"old"), (2,1,0,"1 bis")])
        groups = list(article_pages(html))
        self.assertEqual([len(g) for g in groups],[2,1])
        self.assertEqual(len({p.filename("example") for g in groups for p in g}),3)
        self.assertEqual(groups[1][0].article,"art1bis")


class Measurements(unittest.TestCase):
    def test_entropy(self):
        for values in [[0]*4,[1,-1,0,0],[1,np.nan,0,1],[1,1]]:
            with self.assertRaises(ValueError):
                normalized_entropy(values)
        self.assertEqual(normalized_entropy([1,0,0,0]),0)
        self.assertAlmostEqual(normalized_entropy([1]*4),1)

    def test_graph(self):
        nodes = pd.DataFrame(dict(celex=["a","b","c"],lamf_L1=[1,0,1],lamf_L2=[0,1,0],
                                  lamf_L3=[0]*3,lamf_L4=[0]*3))
        edges = pd.DataFrame([["b","a","I","recep",2],["a","c","C","ref",1],["a","d","C","ref",1]],
                             columns=["src_slug","dst_slug","type","family","w"])
        keep, excluded = induced_edges(edges,nodes)
        self.assertEqual(len(excluded),1)
        scores, w = diffuse(nodes,keep)
        np.testing.assert_allclose(w[0],[0,2/3,1/3])
        self.assertEqual(scores.H_global[1],0)
        self.assertGreater(scores.H_global[0],0)
        with self.assertRaises(ValueError):
            diffuse(nodes,pd.concat([keep,keep]))

    def test_partition(self):
        articles = pd.DataFrame(dict(celex=["a"]*8,articolo_id=list("12345678"),
                                     lamf_L1=[100]*4+[0]*4,lamf_L2=[0]*4+[100]*4,
                                     lamf_L3=[0]*8,lamf_L4=[0]*8))
        split = deterministic_partition(articles)
        self.assertEqual(split["n_blocks"],2)
        self.assertEqual(split["H_after"],0)
        self.assertIsNone(deterministic_partition(articles.iloc[:7]))

    def test_fragment_inventory(self):
        for d, n, k in [(PROC, 1271, 1322), (FDI, 164, 164)]:
            articles = targets(d)
            units = inference_units(articles)
            self.assertEqual(len(articles), n)
            self.assertEqual(len(units), k)
            self.assertTrue(all(len(u.text.split()) <= 3200 for u in units))
            self.assertEqual(sum(len(u.text.split()) for u in articles),
                             sum(len(u.text.split()) for u in units))

    def test_missing_archive(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            calculate(FDI, cache=folder)

    def test_deduplication(self):
        edge = dict(source="a", target="b", type="CITES", family="ref", w=1,
                    resolved_by="documentary_match", evidence_ids=["q"])
        routes = deduplicate_edges([edge, dict(edge, evidence_ids=["r"])])
        self.assertEqual(len(routes), 1)
        self.assertEqual(set(routes[0]["evidence_ids"]), {"q", "r"})
        self.assertEqual(routes[0]["w"], 1)


class StudyRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.utilities.rebuild_offline import rebuild
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.stage = Path(temp.name)
        cls.results = rebuild(cls.stage, figures=False)
        cls.output = cls.stage / "data/output"
        cls.splits = {d: json.loads((cls.output / d / "splits.json").read_bytes()) for d in cls.results}

    def test_study_results(self):
        expected = json.loads(Path(__file__).with_name("expected_results.json").read_bytes())
        for domain, metrics in expected.items():
            actual = self.results[domain]
            for key, value in metrics.items():
                if isinstance(value, float):
                    self.assertAlmostEqual(actual[key], value, places=13, msg=f"{domain} {key}")
                else:
                    self.assertEqual(actual[key], value)
            edges = pd.read_csv(self.output / domain / "diffusion_edges.csv")
            self.assertEqual(len(edges.drop_duplicates(["src_slug","dst_slug"])), 61 if domain == PROC else 17)

    def test_coverage_and_endpoints(self):
        from scripts.analysis.post_split_routing import act_of
        for domain, split in self.splits.items():
            ids = {x["celex"] for x in split["post_scores"]}
            links = split["edges_after"]
            self.assertTrue(all({e["source"], e["target"]} <= ids for e in links))
            represented = {(act_of(e["source"]), act_of(e["target"]), e["type"]) for e in links}
            missing = {(r["source_act"], r["target_act"], r["type"]) for r in split["unresolved_edges"]}
            self.assertFalse(represented & missing)
            typed = load_edges(INPUTS / domain, typed_focal=True)
            acts = pd.read_csv(self.output / domain / "nodes_hybridity.csv")
            eligible, _ = induced_edges(typed, acts)
            self.assertEqual(represented | missing, set(zip(eligible.src_slug, eligible.dst_slug, eligible.type)))

    def test_documentary_offsets(self):
        for d, split in self.splits.items():
            maps = json.loads((self.output / d / "heatmaps.json").read_bytes())
            texts = {(a, h["id"]): h["txt"] for a, entries in maps.items() for h in entries}
            preambles = pd.read_csv(INPUTS / "fdi_screening.csv").set_index("Id").preamble
            for record in split["documentary_evidence"].values():
                act = record["source_act"]
                text = (preambles[act] if record["source_section"] == "preamble"
                        else texts[act, record["source_article"]])
                self.assertEqual(text[record["start_char"]:record["end_char_exclusive"]], record["quote"])

    def test_threshold_grid(self):
        grid = pd.read_csv(self.output / "robustness/splitting_sensitivity.csv")
        diff = pd.read_csv(self.output / "robustness/diffusion_sensitivity.csv")
        for d, bounds in [(PROC, [0.1526, 0.2465, 0.3136]), (FDI, [0.1192, 0.1453, 0.2039])]:
            sub = grid[grid.domain == d]
            self.assertEqual(len(sub.drop_duplicates()), 81)
            self.assertEqual(len(diff[diff.domain == d]), 6)
            values = sub.relative_reduction
            np.testing.assert_allclose([values.min(), values.median(), values.max()], bounds, atol=5e-5)
            self.assertAlmostEqual(sub.loc[sub.canonical_thresholds, "relative_reduction"].item(),
                                   self.results[d]["H_local_improvement"])

    def test_public_profiles(self):
        site = self.stage / "public"
        for name in ("heatmaps.json", "splits.json"):
            self.assertEqual((site / name).read_bytes(), (self.output / PROC / name).read_bytes())
        maps = json.loads((site / "heatmaps.json").read_bytes())
        self.assertTrue(any("bis" in h["id"] for entries in maps.values() for h in entries))
        for entries in maps.values():
            for h in entries:
                spans = [dict(s, label=s["label"].replace("L", "level_")) for s in h["provisions"]]
                counts = provision_token_counts(spans, h["txt"])
                values = np.array([counts[f"L{i}"] for i in range(1,5)])
                np.testing.assert_allclose(h["vals"], values * 100 / values.sum())
        html = (site / "index.html").read_text(encoding="utf-8")
        self.assertIn("sm-coverage", html)
        self.assertNotIn("const NODES  = [];", html)


if __name__ == "__main__":
    unittest.main()
