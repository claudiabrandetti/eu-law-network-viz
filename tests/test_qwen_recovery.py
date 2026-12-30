"""Offline checks for local recovery and checkpoint continuity."""
import json
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.classification.classification import ( Unit, LocalConfig, LunaConfig, ROOT, RequestBlocked, checkpoint, digest, prompt_text, request, retryable_local_error, parse_response, reason_review_issues, recovery_error_kind, corpus_recovery_summary, write_corpus_recovery_summary)
from scripts.classification.qwen import (procurement_plan, summarize_local_batch, infer_local_pilot, prepare_procurement_recovery_test, run_corpus_recovery, prepare_corpus_recovery)
from scripts.classification.qwen import consolidate_domain
from scripts.analysis.compare_luna_qwen import word_overlap
from scripts.utilities.build_provenance_manifest import sha256
from scripts.classification.luna import execute_prepared_domain, recovery_context_bound, request_preflight
from scripts.classification.luna import SpendLedger, usage_charge
from filelock import FileLock, Timeout
from scripts.acquisition.corpus import ordered_fragments


class LocalRecoveryTests(unittest.TestCase):
    def test_matched_word_overlap_handles_different_boundaries_and_abstentions(self):
        def maps(spans):
            provisions = [dict(start=start, end=end, label=label) for start, end, label in spans]
            return {"act": [dict(id="1", txt="one two three four five", provisions=provisions)]}

        qwen = maps([(1, 2, "L1"), (3, 5, "unassigned")])
        luna = maps([(1, 1, "L1"), (2, 2, "unassigned"), (3, 4, "L2"), (5, 5, "unassigned")])
        self.assertEqual(word_overlap(qwen, luna), dict(source_words=5, assigned_by_both=1,
                         same_label_among_jointly_assigned=1, assigned_only_by_qwen=1,
                         assigned_only_by_luna=2, unassigned_by_both=1))

    def test_recovery_manifest_detects_changes_to_original_checkpoint(self):
        unit = Unit("act", "1", "one two", "context")
        template = prompt_text()
        row = dict(unit=unit.id, original_status="invalid", resolution="reason_retry_invalid",
                   structural_positions=[], resolved_words=0, unassigned_words=[])
        def baseline(*args, **kwargs):
            yield unit, None, dict(row), "Invalid unassigned reason code or missing explanation"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source"
            checkpoint_file = source / "hash" / "attempt.json"
            checkpoint_file.parent.mkdir(parents=True)
            checkpoint_file.write_text('{"status":"invalid"}', encoding="utf-8")
            with patch("scripts.classification.qwen.ROOT", root), \
                 patch("scripts.classification.qwen.prompt_text", return_value=template), \
                 patch("scripts.classification.classification.prompt_text", return_value=template), \
                 patch("scripts.classification.qwen.corpus_recovery_units", return_value=([unit], source)), \
                 patch("scripts.classification.classification.validated_units", side_effect=baseline):
                plan, _, _, _ = prepare_corpus_recovery("appalti_it")
                self.assertEqual(len(plan["candidates"]), 1)
                self.assertEqual(plan["original_checkpoint_count"], 1)
                checkpoint_file.write_text('{"status":"changed"}', encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "inventory changed"):
                    prepare_corpus_recovery("appalti_it")

    def test_recovery_summary_excludes_entire_article_if_a_fragment_fails(self):
        first = Unit("act", "1", "one two", "context", fragment="_p1")
        second = Unit("act", "1", "three four", "context", fragment="_p2")
        third = Unit("act", "2", "five six", "context")
        valid = [{"start": 1, "end": 2, "label": "level_1", "reason": "A rule."}]
        unassigned = [{"start": 1, "end": 2, "label": "unassigned",
                       "reason": "NO_SUBSTANTIVE_CONTENT: Heading."}]
        def row(u, spans):
            return dict(unit=u.id, original_status="valid" if spans else "invalid", resolution="valid" if spans else "invalid",
                        structural_positions=[], resolved_words=2 if spans else 0,
                        unassigned_words=[dict(source="llm", reason="NO_SUBSTANTIVE_CONTENT", words=2)] if u is third else [])
        def effective(*args, **kwargs):
            yield first, valid, row(first, valid), None
            yield second, None, row(second, None), "gap"
            yield third, unassigned, row(third, unassigned), None
        with tempfile.TemporaryDirectory() as folder, patch("scripts.classification.classification.validated_units_with_corpus_recovery", side_effect=effective):
            summary, _ = write_corpus_recovery_summary("appalti_it", [first, second, third], Path(folder),
                                                       LocalConfig(), {"candidates": []}, Path(folder))
            self.assertEqual(summary["counts"]["source_words"], 6)
            self.assertEqual(summary["counts"]["unresolved_article_words"], 4)
            self.assertEqual(summary["counts"]["unassigned_words"], 2)
            self.assertEqual(summary["counts"]["fully_unassigned_articles"], 1)

    def test_general_recovery_routes_only_supported_errors(self):
        self.assertEqual(recovery_error_kind("Invalid unassigned reason code or missing explanation"), "unassigned_reason")
        self.assertEqual(recovery_error_kind("non_contiguous, overlap"), "partition")
        self.assertIsNone(recovery_error_kind("refusal"))

    def test_consolidation_checks_each_audit_row_and_marks_failed_articles(self):
        valid_unit = Unit("act", "1", "one two", "context", fragment="_p1")
        failed_unit = Unit("act", "1", "three four", "context", fragment="_p2")
        spans = [dict(start=1, end=2, label="level_1", reason="A rule.")]
        rows = [(valid_unit, spans, dict(unit=valid_unit.id, resolved_words=2, unassigned_words=[]), None),
                (failed_unit, None, dict(unit=failed_unit.id, resolved_words=0, unassigned_words=[]), "gap")]
        config = LocalConfig()
        plan = dict(config=asdict(config), prompt_sha256="prompt", original_checkpoint_count=2,
                    original_checkpoints_sha256="checkpoints")
        domain = "appalti_it"
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            recovery = work / "phase0f2-qwen-corpus-recovery" / domain
            recovery.mkdir(parents=True)
            (recovery / "manifest-v2.json").write_text(json.dumps(plan), encoding="utf-8")
            reference = recovery / "summary.json"
            summary = corpus_recovery_summary(domain, rows, plan)
            reference.write_text(json.dumps(summary), encoding="utf-8")
            units = [valid_unit, failed_unit]
            with patch("scripts.classification.qwen.prepare_corpus_recovery", return_value=(plan, units, work, recovery)), \
                 patch("scripts.classification.qwen.validated_units_with_corpus_recovery", return_value=rows):
                consolidate_domain(domain, work, work)
                output = work / domain / "classifications.jsonl"
                first, second = map(json.loads, output.read_text(encoding="utf-8").splitlines())
                self.assertEqual(first["spans"], spans)
                self.assertIsNone(second["spans"])
                self.assertTrue(first["article_excluded"] and second["article_excluded"])
                summary["rows"][1]["error"] = "different recorded failure"
                reference.write_text(json.dumps(summary), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "replay differs from saved recovery summary"):
                    consolidate_domain(domain, work, work)

    def test_prepared_luna_protocol_reuses_validation_recovery_and_checkpoints(self):
        unit = Unit("act", "1", "one two", "context")
        template = prompt_text()
        config = LunaConfig()
        primary = request(unit, config, template)
        qwen = request(unit, LocalConfig(), template)
        self.assertEqual(primary["messages"], qwen["messages"])
        self.assertEqual(primary["response_format"], qwen["response_format"])
        self.assertEqual(primary["reasoning_effort"], "none")
        self.assertEqual(primary["service_tier"], "default")
        self.assertIs(primary["store"], False)
        self.assertNotIn("tools", primary)
        raw = json.dumps({"document_name": unit.act, "classifications": {unit.id: {
            "article_id": unit.article, "comma_id": None, "provisions": [
                dict(start=1, end=1, label="unassigned", reason="Heading."),
                dict(start=2, end=2, label="level_2", reason="Procedure.")]}}})
        review = json.dumps({"unit_id": unit.id, "reviews": [
            dict(start=1, end=1, decision="NO_SUBSTANTIVE_CONTENT", explanation="Heading.")]})
        responses = iter([raw, raw, raw, review])
        calls = []

        def create(**payload):
            calls.append(payload)
            choice = SimpleNamespace(message=SimpleNamespace(content=next(responses), refusal=None),
                                     finish_reason="stop")
            return SimpleNamespace(model=config.model, usage=None, choices=[choice])

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        domain = "appalti_it"
        manifest = dict(version="luna-phase0f2-plan-v1", config=asdict(config),
                        prompt_sha256=sha256(ROOT / "prompts/classification.txt"),
                        domains={domain: [dict(unit_id=unit.id, batch=1, request_sha256=digest(primary))]})
        with tempfile.TemporaryDirectory() as temp, patch("scripts.classification.luna.plan_units", return_value=[unit]), \
             patch("scripts.classification.luna.structural_positions", return_value={}), \
             patch("scripts.acquisition.corpus.structural_positions", return_value={}):
            stage = Path(temp)
            (stage / "protocol.json").write_text(json.dumps(manifest), encoding="utf-8")
            result = execute_prepared_domain(stage, domain, client)
            self.assertEqual(execute_prepared_domain(stage, domain, client), result)
        self.assertEqual(len(calls), 4)
        self.assertEqual(result["rows"][0]["resolution"], "reason_review_v1")
        self.assertEqual(result["counts"]["assigned_words"], 1)
        self.assertEqual(result["counts"]["unassigned_words"], 1)
        self.assertEqual(result["pending_recovery_units"], 0)

    def test_luna_spend_reservation_survives_resume_and_blocks_before_sending(self):
        unit = Unit("act", "1", "one two", "context")
        payload = request(unit, LunaConfig(), prompt_text())
        usage = dict(prompt_tokens=10_000, completion_tokens=500,
                     prompt_tokens_details=dict(cached_tokens=8000, cache_write_tokens=1500))
        response = SimpleNamespace(service_tier="default", model="gpt-6-luna",
                                   usage=SimpleNamespace(model_dump=lambda: usage))
        attempts = []

        def create(**kwargs):
            attempts.append(kwargs)
            return response

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        budget = (len(json.dumps(payload, ensure_ascii=False).encode()) + 1024) * 550 + 8000 * 825
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "spend"
            SpendLedger(directory, budget).create(client, "appalti_it", payload)
            resumed = SpendLedger(directory, budget)
            self.assertEqual(resumed.settled, usage_charge(usage))
            self.assertEqual(resumed.settled, 567_500)
            with self.assertRaises(RequestBlocked):
                resumed.create(client, "fdi_screening", payload)
        self.assertEqual(len(attempts), 1)
        self.assertFalse(retryable_local_error(dict(status="api_error", http_status=429,
                                                   api_code="insufficient_quota")))

    def test_luna_recovery_checks_long_review_against_measured_primary_prompt(self):
        unit = Unit("act", "1", "one two", "context")
        primary = request(unit, LunaConfig(), prompt_text())
        primary["messages"][0]["content"] = "p" * 87_000
        review = dict(primary, messages=[dict(role="user", content="p" * 87_000 + "r" * 6000)])
        with self.assertRaisesRegex(ValueError, "local proxy"):
            request_preflight(review)
        bound = recovery_context_bound(review, primary, 29_226)
        self.assertGreater(bound, 35_226)
        self.assertLess(bound, 40_000)
        with self.assertRaisesRegex(ValueError, "unchanged primary prompt"):
            recovery_context_bound(review, primary, None)

    def test_corpus_recovery_reviews_and_resumes_without_modifying_source(self):
        unit = Unit("act", "1", "one two", "context")
        template = prompt_text()
        classification = json.dumps({"document_name": "act", "classifications": {unit.id: {
            "article_id": "1", "comma_id": None, "provisions": [
                {"start": 1, "end": 1, "label": "unassigned", "reason": "heading"},
                {"start": 2, "end": 2, "label": "level_2", "reason": "Procedure."}]}}})
        review = json.dumps({"unit_id": unit.id, "reviews": [{"start": 1, "end": 1,
                            "decision": "NO_SUBSTANTIVE_CONTENT", "explanation": "Heading."}]})
        def result(raw):
            choice = SimpleNamespace(message=SimpleNamespace(content=raw, refusal=None), finish_reason="stop")
            return SimpleNamespace(model="test", system_fingerprint=None, usage=None, choices=[choice])
        outcomes = iter([result(classification), result(review)])
        calls = []
        def create(**kwargs):
            calls.append(kwargs)
            return next(outcomes)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        class FakeResponse:
            def __init__(self, value): self.value = value
            def raise_for_status(self): pass
            def json(self): return self.value
        class FakeHttp:
            def __init__(self, **kwargs): pass
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def get(self, *args, **kwargs):
                return FakeResponse({"data": [{"id": LocalConfig().model, "loaded": True,
                                               "quant": "UD-Q4_K_S", "context_length": 100000}]})
            def post(self, *args, **kwargs):
                return FakeResponse({"input_tokens": 100, "context_length": 100000, "fits_context": True})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source"
            source.mkdir()
            sentinel = source / "original.txt"
            sentinel.write_text("unchanged", encoding="utf-8")
            recovery = root / "recovery"
            recovery.mkdir()
            plan = {"candidates": [{"unit_id": unit.id, "kind": "unassigned_reason"}], "unsupported": []}
            row = dict(unit=unit.id, original_status="invalid", resolution="reason_retry_invalid",
                       structural_positions=[], resolved_words=0, unassigned_words=[])
            def baseline(*args, **kwargs):
                yield unit, None, dict(row), "Invalid unassigned reason code or missing explanation"
            with patch("scripts.classification.qwen.ROOT", root), \
                 patch("scripts.classification.qwen.prompt_text", return_value=template), \
                 patch("scripts.classification.classification.prompt_text", return_value=template), \
                 patch("scripts.classification.qwen.prepare_corpus_recovery", return_value=(plan, [unit], source, recovery)), \
                 patch("scripts.classification.classification.validated_units", side_effect=baseline), \
                 patch("scripts.acquisition.corpus.structural_positions", return_value={}), \
                 patch("dotenv.dotenv_values", return_value={"UNSLOTH_API_KEY": "test"}), \
                 patch("httpx.Client", FakeHttp), \
                 patch("openai.OpenAI", return_value=client):
                first = run_corpus_recovery("appalti_it")
                second = run_corpus_recovery("appalti_it")
            self.assertEqual(len(calls), 2)
            self.assertEqual(first["counts"]["evaluable_articles"], 1)
            self.assertEqual(second["rows"][0]["corpus_recovery"]["stage"], "reason_review_v1")
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "unchanged")

    def test_reason_review_preserves_partition_and_fails_closed(self):
        unit = Unit("act", "1", "one two three", "context")
        source = json.dumps({"document_name": "act", "classifications": {unit.id: {
            "article_id": "1", "comma_id": None, "provisions": [
                {"start": 1, "end": 1, "label": "unassigned", "reason": "heading"},
                {"start": 2, "end": 3, "label": "level_2", "reason": "Procedure."}]}}})
        reviewed = Unit("act", "1", "one two three", "context", reason_review_source=source)
        self.assertEqual(len(reason_review_issues(reviewed)), 1)
        response = {"unit_id": unit.id, "reviews": [{"start": 1, "end": 1,
                    "decision": "NO_SUBSTANTIVE_CONTENT", "explanation": "Heading."}]}
        spans = parse_response(reviewed, json.dumps(response), "stop", reason_codes=True)
        self.assertEqual([(s["start"], s["end"], s["label"]) for s in spans],
                         [(1, 1, "unassigned"), (2, 3, "level_2")])
        self.assertEqual(spans[1]["reason"], "Procedure.")
        response["reviews"][0]["decision"] = "RECLASSIFY"
        with self.assertRaisesRegex(ValueError, "requires reclassification"):
            parse_response(reviewed, json.dumps(response), "stop", reason_codes=True)
        response["reviews"][0]["decision"] = "MULTIPLE_FUNCTIONS"
        with self.assertRaisesRegex(ValueError, "candidate levels"):
            parse_response(reviewed, json.dumps(response), "stop", reason_codes=True)
        response["reviews"][0]["decision"] = "UNDETERMINED_FUNCTION"
        spans = parse_response(reviewed, json.dumps(response), "stop", reason_codes=True)
        self.assertTrue(spans[0]["reason"].startswith("UNDETERMINED_FUNCTION:"))
        response["reviews"][0]["decision"] = "TECHNICAL_ERROR"
        with self.assertRaisesRegex(ValueError, "Invalid reason review decision"):
            parse_response(reviewed, json.dumps(response), "stop", reason_codes=True)
        response["reviews"][0].update(decision="NO_SUBSTANTIVE_CONTENT", start=2)
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            parse_response(reviewed, json.dumps(response), "stop", reason_codes=True)

    def test_reason_review_checkpoint_reconstructs_without_mutating_source(self):
        unit = Unit("act", "1", "one two", "context")
        original = json.dumps({"document_name": "act", "classifications": {unit.id: {
            "article_id": "1", "comma_id": None, "provisions": [
                {"start": 1, "end": 1, "label": "unassigned", "reason": "heading"},
                {"start": 2, "end": 2, "label": "level_2", "reason": "Procedure."}]}}})
        review_unit = Unit("act", "1", "one two", "context", reason_review_source=original)
        raw = json.dumps({"unit_id": unit.id, "reviews": [{"start": 1, "end": 1,
                          "decision": "NO_SUBSTANTIVE_CONTENT", "explanation": "Heading."}]})
        choice = SimpleNamespace(message=SimpleNamespace(content=raw, refusal=None), finish_reason="stop")
        response = SimpleNamespace(model="test", system_fingerprint=None, usage=None, choices=[choice])
        calls = []
        def create(**kwargs):
            calls.append(kwargs)
            return response
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with tempfile.TemporaryDirectory() as folder:
            first = checkpoint(review_unit, LocalConfig(), prompt_text(), folder, client=client)
            second = checkpoint(review_unit, LocalConfig(), prompt_text(), folder, client=client)
            self.assertEqual(first, second)
            self.assertEqual(len(calls), 1)
            self.assertEqual(json.loads(original)["classifications"][unit.id]["provisions"][0]["reason"], "heading")
            self.assertEqual(first[0]["reason"], "NO_SUBSTANTIVE_CONTENT: Heading.")

    def test_isolated_recovery_run_preserves_old_cache_and_resumes(self):
        unit = Unit("act", "1", "one two", "context", retry=True, retry_feedback_v2=True)
        template = prompt_text()
        raw = json.dumps({"document_name": "act", "classifications": {unit.id: {
            "article_id": unit.article, "comma_id": None, "provisions": [
                {"start": 1, "end": 2, "label": "unassigned",
                 "reason": "NO_SUBSTANTIVE_CONTENT: Heading."}]}}})
        choice = SimpleNamespace(message=SimpleNamespace(content=raw, refusal=None), finish_reason="stop")
        answer = SimpleNamespace(model="test", system_fingerprint=None, usage=None, choices=[choice])
        calls = []
        def create(**kwargs):
            calls.append(kwargs)
            return answer
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        class FakeResponse:
            def __init__(self, value): self.value = value
            def raise_for_status(self): pass
            def json(self): return self.value
        class FakeHttp:
            def __init__(self, **kwargs): pass
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def get(self, *args, **kwargs):
                return FakeResponse({"data": [{"id": LocalConfig().model, "loaded": True,
                                               "quant": "UD-Q4_K_S", "context_length": 100000}]})
            def post(self, *args, **kwargs):
                return FakeResponse({"input_tokens": 100, "context_length": 100000, "fits_context": True})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            experiment = root / "work/recovery-test"
            old = root / "work/phase0f2-qwen-final/checkpoints/original.json"
            old.parent.mkdir(parents=True)
            old.write_text("original", encoding="utf-8")
            with patch("scripts.classification.qwen.ROOT", root), \
                 patch("scripts.classification.qwen.prompt_text", return_value=template), \
                 patch("scripts.classification.classification.prompt_text", return_value=template), \
                 patch("scripts.classification.qwen.prepare_procurement_recovery_test", return_value=([unit], experiment)), \
                 patch("dotenv.dotenv_values", return_value={"UNSLOTH_API_KEY": "test"}), \
                 patch("httpx.Client", FakeHttp), \
                 patch("openai.OpenAI", return_value=client):
                infer_local_pilot(phase="proc-recovery-test", recovery_article="act__1")
                infer_local_pilot(phase="proc-recovery-test", recovery_article="act__1")
            self.assertEqual(len(calls), 1)
            self.assertEqual(old.read_text(encoding="utf-8"), "original")
            self.assertTrue(json.loads((experiment / "summary.json").read_text(encoding="utf-8"))[0]["valid"])

    def test_recovery_test_selects_only_unresolved_format_failures(self):
        units = [Unit("act", "1", "one two", "context", fragment=f"_p{i}") for i in range(1, 4)]
        plan = {"batches": [{"batch": 1, "units": [{"article_id": "act__1"}]}]}
        template = prompt_text()
        def fake_validation(*args, **kwargs):
            yield units[0], None, {}, "Invalid unassigned reason code or missing explanation"
            yield units[1], [{"label": "level_1"}], {}, None
            yield units[2], None, {}, "gap"
        with tempfile.TemporaryDirectory() as folder, \
             patch("scripts.classification.qwen.ROOT", Path(folder)), \
             patch("scripts.classification.qwen.prompt_text", return_value=template), \
                 patch("scripts.classification.classification.prompt_text", return_value=template), \
             patch("scripts.classification.qwen.prepare_procurement_plan", return_value=plan), \
             patch("scripts.classification.qwen.procurement_batch_units", return_value=units), \
             patch("scripts.classification.qwen.validated_units", side_effect=fake_validation):
            (Path(folder) / "work/phase0f2-qwen-final/checkpoints").mkdir(parents=True)
            selected, directory = prepare_procurement_recovery_test("act__1")
            self.assertEqual([u.id for u in selected], [units[0].id])
            self.assertTrue(selected[0].retry_feedback_v2)
            self.assertEqual(len(json.loads((directory / "manifest.json").read_text(encoding="utf-8"))["units"]), 1)

    def test_fdi_run_uses_separate_cache_and_resumes(self):
        unit = Unit("32000R0001", "1", "one two", "context")
        template = prompt_text()
        raw = json.dumps({"document_name": unit.act, "classifications": {unit.id: {
            "article_id": unit.article, "comma_id": None, "provisions": [
                {"start": 1, "end": 2, "label": "level_2", "reason": "Operational procedure."}]}}})
        choice = SimpleNamespace(message=SimpleNamespace(content=raw, refusal=None), finish_reason="stop")
        answer = SimpleNamespace(model="test", system_fingerprint=None, usage=None, choices=[choice])
        calls = []
        def create(**kwargs):
            calls.append(kwargs)
            return answer
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        class FakeResponse:
            def __init__(self, value): self.value = value
            def raise_for_status(self): pass
            def json(self): return self.value
        class FakeHttp:
            def __init__(self, **kwargs): pass
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def get(self, *args, **kwargs):
                return FakeResponse({"data": [{"id": LocalConfig().model, "loaded": True,
                                               "quant": "UD-Q4_K_S", "context_length": 100000}]})
            def post(self, *args, **kwargs):
                return FakeResponse({"input_tokens": 100, "context_length": 100000, "fits_context": True})
        with tempfile.TemporaryDirectory() as folder, \
             patch("scripts.classification.qwen.ROOT", Path(folder)), \
             patch("scripts.classification.qwen.prompt_text", return_value=template), \
                 patch("scripts.classification.classification.prompt_text", return_value=template), \
             patch("scripts.classification.qwen.fdi_plan_units", return_value=[unit]), \
             patch("dotenv.dotenv_values", return_value={"UNSLOTH_API_KEY": "test"}), \
             patch("httpx.Client", FakeHttp), \
             patch("openai.OpenAI", return_value=client):
            infer_local_pilot(phase="fdi")
            infer_local_pilot(phase="fdi")
            self.assertEqual(len(calls), 1)
            report = Path(folder) / "work/phase0f2-qwen-fdi/fdi-summary.json"
            self.assertEqual(json.loads(report.read_text(encoding="utf-8"))["resolved_articles"], 1)
            self.assertFalse((Path(folder) / "work/phase0f2-qwen-final/checkpoints").exists())

    def test_fragments_sort_numerically_and_reject_missing_fragments(self):
        units = [Unit("act", "1", "text", "context", fragment=f"_p{i}") for i in range(1, 13)]
        scrambled = sorted(units, key=lambda u: u.fragment)
        self.assertEqual([u.fragment for u in ordered_fragments(scrambled)],
                         [f"_p{i}" for i in range(1, 13)])
        with self.assertRaises(ValueError):
            ordered_fragments([u for u in units if u.fragment != "_p2"])

    def test_batch_end_to_end_and_resume_without_generating_twice(self):
        unit = Unit("act", "1", "one two", "context")
        template = prompt_text()
        plan = {"batches": [{"units": [{"unit_id": unit.id}]}]}
        def result(reason):
            raw = json.dumps({"document_name": "act", "classifications": {unit.id: {
                "article_id": "1", "comma_id": None, "provisions": [
                    {"start": 1, "end": 2, "label": "unassigned", "reason": reason}]}}})
            choice = SimpleNamespace(message=SimpleNamespace(content=raw, refusal=None), finish_reason="stop")
            return SimpleNamespace(model="test", system_fingerprint=None, usage=None, choices=[choice])
        outcomes = iter([result("Heading"), result("NO_SUBSTANTIVE_CONTENT: Heading")])
        calls = []
        def create(**kwargs):
            calls.append(kwargs)
            return next(outcomes)
        fake_openai = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        class FakeResponse:
            def __init__(self, value): self.value = value
            def raise_for_status(self): pass
            def json(self): return self.value
        class FakeHttp:
            def __init__(self, **kwargs): pass
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def get(self, *args, **kwargs):
                return FakeResponse({"data": [{"id": LocalConfig().model, "loaded": True,
                                               "quant": "UD-Q4_K_S", "context_length": 100000}]})
            def post(self, *args, **kwargs):
                return FakeResponse({"input_tokens": 100, "context_length": 100000, "fits_context": True})
        with tempfile.TemporaryDirectory() as folder, \
             patch("scripts.classification.qwen.ROOT", Path(folder)), \
             patch("scripts.classification.qwen.prompt_text", return_value=template), \
                 patch("scripts.classification.classification.prompt_text", return_value=template), \
             patch("scripts.classification.qwen.prepare_procurement_plan", return_value=plan), \
             patch("scripts.acquisition.corpus.targets", return_value=[unit]), \
             patch("scripts.acquisition.corpus.inference_units", return_value=[unit]), \
             patch("scripts.acquisition.corpus.structural_positions", return_value={}), \
             patch("dotenv.dotenv_values", return_value={"UNSLOTH_API_KEY": "test"}), \
             patch("httpx.Client", FakeHttp), \
             patch("openai.OpenAI", return_value=fake_openai):
            infer_local_pilot(phase="proc-1")
            infer_local_pilot(phase="proc-1")
            self.assertEqual(len(calls), 2)
            path = Path(folder) / "work/phase0f2-qwen-final/proc-1-summary.json"
            report = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(report["resolved_articles"], 1)
            self.assertEqual(report["rows"][0]["resolution"], "reason_retry_valid")

    def test_partition_is_reproducible_complete_and_keeps_acts_together(self):
        articles = [Unit(act, str(i), "text " * (i + 2), "context")
                    for act in ("a", "b", "c", "d") for i in range(1, 4)]
        plan = procurement_plan(articles, articles)
        self.assertEqual(plan, procurement_plan(list(reversed(articles)), list(reversed(articles))))
        acts = [act for batch in plan["batches"] for act in batch["acts"]]
        ids = [row["unit_id"] for batch in plan["batches"] for row in batch["units"]]
        self.assertEqual(len(acts), len(set(acts)))
        self.assertEqual(set(ids), {u.id for u in articles})
        self.assertEqual(len(ids), len(set(ids)))

    def test_targeted_recovery_is_used_in_batch_summary(self):
        unit = Unit("act", "1", "one two", "context")
        def response(reason):
            raw = json.dumps({"document_name": "act", "classifications": {unit.id: {
                "article_id": "1", "comma_id": None, "provisions": [
                    {"start": 1, "end": 2, "label": "unassigned", "reason": reason}]}}})
            return SimpleNamespace(model="test", system_fingerprint=None, usage=None, choices=[
                SimpleNamespace(message=SimpleNamespace(content=raw, refusal=None), finish_reason="stop")])
        values = iter([response("Heading"), response("NO_SUBSTANTIVE_CONTENT: Heading")])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: next(values))))
        with tempfile.TemporaryDirectory() as folder, patch("scripts.acquisition.corpus.structural_positions", return_value={}):
            checkpoint(unit, LocalConfig(), prompt_text(), folder, client=client)
            retry = Unit("act", "1", "one two", "context", retry=True, retry_feedback=True)
            checkpoint(retry, LocalConfig(), prompt_text(), folder, client=client)
            report = summarize_local_batch([unit], folder, LocalConfig())
            self.assertEqual(report["resolved_articles"], 1)
            self.assertEqual(report["rows"][0]["resolution"], "reason_retry_valid")
            self.assertEqual(report["rows"][0]["unassigned"], 2)

    def test_incomplete_fragment_keeps_article_unresolved(self):
        first = Unit("act", "1", "one two", "context", fragment="_p1")
        second = Unit("act", "1", "three four", "context", fragment="_p2")
        raw = json.dumps({"document_name": "act", "classifications": {first.id: {
            "article_id": "1", "comma_id": None, "provisions": [
                {"start": 1, "end": 2, "label": "level_1", "reason": "A rule."}]}}})
        response = SimpleNamespace(model="test", system_fingerprint=None, usage=None, choices=[
            SimpleNamespace(message=SimpleNamespace(content=raw, refusal=None), finish_reason="stop")])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: response)))
        with tempfile.TemporaryDirectory() as folder, patch("scripts.acquisition.corpus.structural_positions", return_value={}):
            checkpoint(first, LocalConfig(), prompt_text(), folder, client=client)
            report = summarize_local_batch([first, second], folder, LocalConfig())
            self.assertEqual(report["articles"], 1)
            self.assertEqual(report["resolved_articles"], 0)
            self.assertEqual(report["unresolved_articles"], 1)

    def test_format_feedback_has_distinct_identity_and_request(self):
        unit = Unit("act", "1", "one two", "context", retry=True)
        feedback = Unit("act", "1", "one two", "context", retry=True, retry_feedback=True)
        self.assertNotEqual(unit.cache_id, feedback.cache_id)
        self.assertIn("previous response failed validation",
                      request(feedback, LocalConfig(), prompt_text())["messages"][0]["content"])
        self.assertNotEqual(request(unit, LocalConfig(), prompt_text()),
                            request(feedback, LocalConfig(), prompt_text()))

    def test_transient_error_is_archived_then_valid_checkpoint_reused(self):
        unit = Unit("act", "1", "one two", "context")
        raw = json.dumps({"document_name": "act", "classifications": {unit.id: {
            "article_id": "1", "comma_id": None, "provisions": [
                {"start": 1, "end": 2, "label": "level_1", "reason": "A rule."}]}}})
        choice = SimpleNamespace(message=SimpleNamespace(content=raw, refusal=None), finish_reason="stop")
        response = SimpleNamespace(model="test", system_fingerprint=None, usage=None, choices=[choice])
        calls = []
        def create(**kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise TimeoutError("transient")
            return response
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with tempfile.TemporaryDirectory() as folder, patch("scripts.classification.classification.time.sleep"):
            result = checkpoint(unit, LocalConfig(), prompt_text(), folder, client=client,
                                max_attempts=3, retry_api_errors=True)
            self.assertEqual(len(result), 1)
            self.assertEqual(len(list(Path(folder).glob("*/*.json"))), 2)
            self.assertEqual(checkpoint(unit, LocalConfig(), prompt_text(), folder, client=client), result)
            self.assertEqual(len(calls), 2)

    def test_os_lock_is_released_after_abrupt_exit(self):
        with tempfile.TemporaryDirectory() as folder:
            lock_path = Path(folder) / "run.lock"
            ready = Path(folder) / "ready"
            code = ("from filelock import FileLock; from pathlib import Path; import sys,time; "
                    "lock=FileLock(sys.argv[1]); lock.acquire(); Path(sys.argv[2]).touch(); time.sleep(60)")
            child = subprocess.Popen([sys.executable, "-c", code, str(lock_path), str(ready)])
            try:
                deadline = time.monotonic() + 10
                while not ready.exists() and time.monotonic() < deadline:
                    time.sleep(.05)
                self.assertTrue(ready.exists())
                with self.assertRaises(Timeout):
                    FileLock(str(lock_path), timeout=0).acquire()
                child.terminate()
                child.wait(timeout=10)
                with FileLock(str(lock_path), timeout=2):
                    pass
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait(timeout=10)

    def test_resume_after_recorded_timeout(self):
        unit = Unit("act", "1", "one two", "context")
        raw = json.dumps({"document_name": "act", "classifications": {unit.id: {
            "article_id": "1", "comma_id": None, "provisions": [
                {"start": 1, "end": 2, "label": "level_1", "reason": "A rule."}]}}})
        choice = SimpleNamespace(message=SimpleNamespace(content=raw, refusal=None), finish_reason="stop")
        response = SimpleNamespace(model="test", system_fingerprint=None, usage=None, choices=[choice])
        calls = []
        def create(**kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise TimeoutError("interrupted")
            return response
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with tempfile.TemporaryDirectory() as folder, patch("scripts.classification.classification.time.sleep"):
            with self.assertRaises(RuntimeError):
                checkpoint(unit, LocalConfig(), prompt_text(), folder, client=client,
                           max_attempts=1, retry_api_errors=True)
            result = checkpoint(unit, LocalConfig(), prompt_text(), folder, client=client,
                                max_attempts=3, retry_api_errors=True)
            self.assertEqual(len(result), 1)
            self.assertEqual(len(list(Path(folder).glob("*/*.json"))), 2)


if __name__ == "__main__":
    unittest.main()
