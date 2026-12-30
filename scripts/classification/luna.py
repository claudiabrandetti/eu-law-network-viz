"""GPT-6 Luna protocol preparation, checkpoint replay and budget-guarded inference."""
from __future__ import annotations

import argparse
import os
from decimal import Decimal
from threading import Condition
from types import SimpleNamespace
from uuid import uuid4
from dotenv import dotenv_values
from openai import OpenAI
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import groupby
from pathlib import Path
from zipfile import ZipFile

from filelock import FileLock

from scripts.utilities.build_provenance_manifest import sha256
from scripts.classification.classification import (ROOT, LunaConfig, build_corpus_recovery_plan, checkpoint,
                            corpus_recovery_result, digest, freeze_plan, initial_recovery_candidate,
                            RequestBlocked, corpus_recovery_summary, validated_units_with_corpus_recovery,
                            prompt_text, request, retryable_local_error, write_corpus_recovery_summary)
from scripts.classification.qwen import CHECKPOINT_ARCHIVE
from scripts.acquisition.corpus import FDI, PROC, inference_units, structural_positions, targets
from scripts.utilities.rebuild_offline import verify_inputs, write_json


CONFIG = LunaConfig()
PRICE_SOURCE = "https://developers.openai.com/api/docs/models/gpt-6-luna"
STANDARD_USD_PER_MILLION = {"input": 0.10, "cached_input": 0.01, "output": 0.50}
PRICING_DATE = "2026-12-29"
STUDY_CONTEXT_TOKENS = 100_000
CONTEXT_MARGIN = 1024
BASELINE_FOLDERS = {PROC: "phase0f2-qwen-final", FDI: "phase0f2-qwen-fdi"}


def reference_archive(bundle):
    archive = bundle / CHECKPOINT_ARCHIVE
    manifest = json.loads((bundle / "provenance.json").read_bytes())
    if sha256(archive) != manifest["files"][CHECKPOINT_ARCHIVE]:
        raise ValueError("Qwen reference archive changed")
    return archive, manifest["files"][CHECKPOINT_ARCHIVE]


def read_reference(archive, domain):
    baseline = BASELINE_FOLDERS[domain]
    plan_name = "procurement_plan.json" if domain == PROC else "fdi_plan.json"
    plan = json.loads(archive.read(f"{baseline}/{plan_name}"))
    recovery = f"phase0f2-qwen-corpus-recovery/{domain}"
    recovery_plan = json.loads(archive.read(f"{recovery}/manifest-v2.json"))
    reuse = {row[key] for row in recovery_plan["candidates"]
             for key in ("experimental_attempt_sha256", "experimental_review_sha256") if row[key]}
    totals = defaultdict(Counter)
    found = set()
    for member in archive.namelist():
        if "/checkpoints/" not in member or not member.endswith(".json"):
            continue
        experimental = member.startswith("phase0f2-qwen-recovery-test/")
        if not (experimental or member.startswith((f"{baseline}/", f"{recovery}/"))):
            continue
        record = json.loads(archive.read(member))
        if experimental:
            record_hash = digest(record)
            if record_hash not in reuse:
                continue
            found.add(record_hash)
        unit = record["identity"]["unit_id"]
        if "__reason_review_v1_" in unit:
            stage = "reason_review"
        elif unit.endswith(("__reason_format_v2", "__index_feedback_v2")):
            stage = "corpus_recovery"
        elif "__recovery_v1" in unit:
            stage = "initial_retry"
        else:
            stage = "primary"
        usage = record.get("usage") or {}
        totals[stage].update(attempts=1, attempts_without_usage=int(not usage),
                             input_tokens=usage.get("prompt_tokens", 0),
                             output_tokens=usage.get("completion_tokens", 0))
    if found != reuse:
        raise ValueError(f"{domain}: missing checkpoint for a reused recovery response")
    return plan, totals


def estimate_cost(token_usage):
    total = sum(token_usage.values(), Counter())
    usd = (total["input_tokens"] * STANDARD_USD_PER_MILLION["input"] +
           total["output_tokens"] * STANDARD_USD_PER_MILLION["output"]) / 1_000_000
    return dict(observed=dict(total), standard_usd=round(usd, 6),
                standard_usd_with_25pct_contingency=round(usd * 1.25, 6))


def request_preflight(payload):
    # The UTF-8 payload size is a conservative proxy for text tokens. Retain
    # a margin for provider framing until actual Luna token usage is available.
    estimate = len(json.dumps(payload, ensure_ascii=False).encode())
    if estimate + payload["max_completion_tokens"] + CONTEXT_MARGIN > STUDY_CONTEXT_TOKENS:
        raise ValueError("Request exceeds the study context budget using the local proxy")
    return estimate


def recovery_context_bound(payload, baseline, baseline_input_tokens):
    """Use measured usage for the unchanged indexed prompt, with a bound for added text."""
    text = payload["messages"][0]["content"]
    prefix = baseline["messages"][0]["content"]
    if type(baseline_input_tokens) is not int or baseline_input_tokens <= 0 or not text.startswith(prefix):
        raise ValueError("An unchanged primary prompt with measured usage is required for recovery preflight")
    suffix_bytes = len(text[len(prefix):].encode())
    schema_bytes = len(json.dumps(payload["response_format"], ensure_ascii=False).encode())
    bound = baseline_input_tokens + suffix_bytes + schema_bytes
    if bound + payload["max_completion_tokens"] + CONTEXT_MARGIN > STUDY_CONTEXT_TOKENS:
        raise ValueError("Recovery exceeds the study context budget using measured primary usage")
    return bound


def plan_units(domain, batches):
    verify_inputs(domain)
    articles = targets(domain)
    units = sorted(inference_units(articles), key=lambda u: (batches[u.id], u.act, u.article,
                   int(u.fragment[2:]) if u.fragment else 0))
    if {u.id for u in units} != set(batches):
        raise ValueError(f"{domain}: primary units differ from the frozen batch inventory")
    return units


def prepare(stage, qwen_bundle):
    archive, archive_hash = reference_archive(qwen_bundle)
    template = prompt_text()
    plan = dict(version="luna-phase0f2-plan-v1", config=asdict(CONFIG),
                endpoint="/v1/chat/completions", prompt_sha256=sha256(ROOT / "prompts/classification.txt"),
                context_budget_tokens=STUDY_CONTEXT_TOKENS, domains={})
    usage = {}
    with ZipFile(archive) as source:
        for domain in (PROC, FDI):
            reference, stages = read_reference(source, domain)
            if reference["prompt_sha256"] != plan["prompt_sha256"]:
                raise ValueError(f"{domain}: primary plan refers to a different prompt")
            batches = reference["batches"] if domain == PROC else [{"batch": 1, "units": reference["units"]}]
            assignment = {row["unit_id"]: batch["batch"] for batch in batches for row in batch["units"]}
            units = plan_units(domain, assignment)
            rows = []
            for unit in units:
                payload = request(unit, CONFIG, template)
                rows.append(dict(unit_id=unit.id, batch=assignment[unit.id], request_sha256=digest(payload),
                                 input_utf8_bytes=request_preflight(payload), source_words=len(unit.text.split())))
            plan["domains"][domain] = rows
            usage[domain] = stages
    freeze_plan(stage / "protocol.json", plan, require_existing=False, mismatch="Prepared Luna protocol changed")
    observed = sum((sum(stages.values(), Counter()) for stages in usage.values()), Counter())
    report = dict(model=CONFIG.model, pricing_source=PRICE_SOURCE, prices_checked=PRICING_DATE,
                  standard_usd_per_million=STANDARD_USD_PER_MILLION, qwen_archive_sha256=archive_hash,
                  assumption="Qwen recorded input and output tokens including recovery are a workload proxy. "
                             "All input is billed at the uncached Standard rate and usage-free attempts add no tokens.",
                  domains={domain: dict(**estimate_cost(stages), by_stage=stages) for domain, stages in usage.items()},
                  total=estimate_cost({"combined": observed}))
    write_json(stage / "cost_estimate.json", report)
    return report


def verified_luna_units(stage, domain):
    """Recover the frozen order and verify each primary request without inference."""
    manifest = json.loads((stage / "protocol.json").read_bytes())
    template = prompt_text()
    if (manifest["version"] != "luna-phase0f2-plan-v1" or manifest["config"] != asdict(CONFIG)
            or manifest["prompt_sha256"] != sha256(ROOT / "prompts/classification.txt")):
        raise ValueError("Prepared Luna protocol no longer matches the request configuration")
    rows = manifest["domains"][domain]
    units = plan_units(domain, {row["unit_id"]: row["batch"] for row in rows})
    if any((row["unit_id"], row["request_sha256"]) != (unit.id, digest(request(unit, CONFIG, template)))
           for unit, row in zip(units, rows, strict=True)):
        raise ValueError("Prepared Luna requests no longer match the unit inventory")
    return units, rows


def execute_prepared_domain(stage, domain, client, *, workers=1):
    """Replay or execute a prepared domain with an explicitly supplied Chat Completions client."""
    if client is None or getattr(client, "max_retries", 0) != 0:
        raise ValueError("Supply an explicit Chat Completions client with SDK retries disabled")
    units, rows = verified_luna_units(stage, domain)
    template = prompt_text()
    folder = stage / domain
    folder.mkdir(exist_ok=True)
    primary = folder / "primary"
    recovery = folder / "recovery"
    by_id = {unit.id: unit for unit in units}

    def submit(unit, cache):
        audit = {}
        checkpoint(unit, CONFIG, template, cache, audit=audit)
        if not audit or (retryable_local_error(audit) and audit["attempt"] < 3):
            payload = request(unit, CONFIG, template)
            try:
                request_preflight(payload)
            except ValueError:
                if cache == primary:
                    raise
                base = by_id[unit.id]
                original = {}
                checkpoint(base, CONFIG, template, primary, audit=original)
                measured = (original.get("usage") or {}).get("prompt_tokens")
                bound = recovery_context_bound(payload, request(base, CONFIG, template), measured)
                preflight = dict(input_bound=bound, baseline_input_tokens=measured,
                                 context_tokens=STUDY_CONTEXT_TOKENS, safety_margin=CONTEXT_MARGIN)
            else:
                preflight = None
            checkpoint(unit, CONFIG, template, cache, client=client, audit=audit,
                       max_attempts=3, retry_api_errors=True, metadata=preflight)
        return audit

    def classify(unit):
        attempt = submit(unit, primary)
        if (attempt.get("status") == "invalid" and not attempt.get("refusal")
                and attempt.get("finish_reason") != "content_filter"):
            retry = initial_recovery_candidate(unit, attempt.get("error"), reason_feedback=True)
            submit(retry, primary)

    with FileLock(str(folder / "inference.lock"), timeout=0):
        if workers == 1:
            for unit in units:
                classify(unit)
        else:
            assignment = {row["unit_id"]: row["batch"] for row in rows}
            pool = ThreadPoolExecutor(max_workers=workers)
            try:
                for batch, members in groupby(units, key=lambda unit: assignment[unit.id]):
                    for _ in pool.map(classify, members):
                        pass
                    print(f"{domain}: primary batch {batch} complete", flush=True)
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
        recovery.mkdir(exist_ok=True)
        plan = build_corpus_recovery_plan(domain, units, primary, CONFIG, work=stage,
                                          version="luna-corpus-recovery-v2")
        freeze_plan(recovery / "manifest-v2.json", plan, require_existing=False,
                    mismatch="Prepared Luna recovery inventory changed")
        markers = structural_positions(units)
        for candidate in plan["candidates"]:
            unit = by_id[candidate["unit_id"]]
            for _ in range(3):
                _, detail = corpus_recovery_result(domain, unit, candidate["kind"], CONFIG, template, recovery,
                                                   markers.get(unit.id, {}), work=stage)
                if detail["state"] not in ("needs_attempt", "needs_review"):
                    break
                submit(detail["unit"], recovery / "checkpoints")
            else:
                raise RuntimeError(f"Unexpected recovery state for {unit.id}")
        summary, _ = write_corpus_recovery_summary(domain, units, primary, CONFIG, plan, recovery, work=stage)
    return summary


NANOS_PER_DOLLAR = 1_000_000_000
INPUT, CACHED, WRITE, OUTPUT = 100, 10, 125, 500
TERMINAL_CODES = {"insufficient_quota", "billing_hard_limit_reached", "organization_spend_limit_exceeded",
                  "project_spend_limit_exceeded", "api_key_spend_limit_exceeded", "balance_depleted"}
REJECTED_STATUS = {400, 401, 403, 404, 405, 413, 422, 429}


def usage_charge(usage):
    """Return the Standard charge from the billed token categories, in nanodollars."""
    prompt = usage["prompt_tokens"]
    completion = usage["completion_tokens"]
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens") or 0
    writes = details.get("cache_write_tokens") or 0
    if not (0 <= cached + writes <= prompt and min(cached, writes, completion) >= 0):
        raise ValueError("Invalid OpenAI usage breakdown")
    input_charge = (prompt - cached - writes) * INPUT + cached * CACHED + writes * WRITE
    output_charge = completion * OUTPUT
    return input_charge * 2 + output_charge * 3 // 2 if prompt > 272_000 else input_charge + output_charge


def atomic_json(path, data):
    temporary = path.with_suffix(".tmp")
    write_json(temporary, data)
    temporary.replace(path)


class SpendLedger:
    def __init__(self, path, limit):
        self.path = path
        self.path.mkdir(exist_ok=True)
        self.limit = limit
        self.condition = Condition()
        self.entries = {entry: json.loads(entry.read_bytes()) for entry in path.glob("*.json")}
        self.settled = sum(row["charge_nanos"] for row in self.entries.values() if "charge_nanos" in row)
        self.unresolved = sum(row["reserve_nanos"] for row in self.entries.values() if "charge_nanos" not in row)
        self.inflight = 0
        self.blocker = None

    def client(self, openai, domain):
        def create(**payload):
            return self.create(openai, domain, payload)
        return SimpleNamespace(max_retries=0, chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    def create(self, openai, domain, payload):
        if (payload.get("model"), payload.get("service_tier")) != (CONFIG.model, "default"):
            raise RequestBlocked("The request does not match the authorized Luna model and pricing tier")
        # A plain UTF-8 request and framing margin bound the billed prompt. Also
        # reserve the higher long-context, extended-write and regional prices.
        input_bound = len(json.dumps(payload, ensure_ascii=False).encode()) + CONTEXT_MARGIN
        reserve = input_bound * 550 + payload["max_completion_tokens"] * 825
        with self.condition:
            while True:
                if self.blocker:
                    raise RequestBlocked(self.blocker)
                room = self.limit - self.settled - self.unresolved
                if reserve > room:
                    self.blocker = "USD budget reached before reserving another complete request"
                    raise RequestBlocked(self.blocker)
                if reserve + self.inflight <= room:
                    break
                self.condition.wait()
            path = self.path / f"{uuid4().hex}.json"
            row = dict(domain=domain, request_sha256=digest(payload), reserve_nanos=reserve)
            atomic_json(path, row)
            self.inflight += reserve
        try:
            response = openai.chat.completions.create(**payload)
        except Exception as error:
            status, code = getattr(error, "status_code", None), getattr(error, "code", None)
            row.update(status="api_error", http_status=status, api_code=code, error=type(error).__name__)
            if status in REJECTED_STATUS:
                row["charge_nanos"] = 0
            terminal = status in REJECTED_STATUS - {429} or code in TERMINAL_CODES
            if terminal:
                self.stop(f"OpenAI rejected Luna requests (HTTP {status}, code {code or 'not supplied'})")
            raise
        else:
            tier = response.service_tier
            usage = response.usage.model_dump() if response.usage else None
            row.update(status="response", usage=usage, model=response.model, service_tier=tier,
                       request_id=getattr(response, "_request_id", None))
            if usage is None or tier not in (None, "default", "standard"):
                self.stop("OpenAI returned missing usage or an unexpected pricing tier")
            else:
                try:
                    row["charge_nanos"] = usage_charge(usage)
                except (KeyError, TypeError, ValueError):
                    self.stop("OpenAI returned an unusable token breakdown")
                if row.get("charge_nanos", 0) > reserve:
                    self.stop("The billed request exceeded its reservation")
            return response
        finally:
            with self.condition:
                atomic_json(path, row)
                self.entries[path] = row
                self.inflight -= reserve
                if "charge_nanos" in row:
                    self.settled += row["charge_nanos"]
                else:
                    self.unresolved += reserve
                if len(self.entries) % 25 == 0:
                    print(f"{len(self.entries)} requests recorded, ${self.settled / NANOS_PER_DOLLAR:.4f} metered",
                          flush=True)
                self.condition.notify_all()

    def stop(self, reason):
        with self.condition:
            if self.blocker is None:
                self.blocker = reason
            self.condition.notify_all()

    def report(self, status, coverage):
        domains = {}
        for domain in (PROC, FDI):
            entries = [row for row in self.entries.values() if row["domain"] == domain]
            tokens = Counter()
            for row in entries:
                usage = row.get("usage") or {}
                details = usage.get("prompt_tokens_details") or {}
                tokens.update(input=usage.get("prompt_tokens", 0), output=usage.get("completion_tokens", 0),
                              cached=details.get("cached_tokens") or 0, writes=details.get("cache_write_tokens") or 0)
            domains[domain] = dict(requests=len(entries), tokens=dict(tokens),
                                   standard_usage_usd=sum(r.get("charge_nanos", 0) for r in entries) / NANOS_PER_DOLLAR,
                                   coverage=coverage.get(domain))
        return dict(status=status, blocker=self.blocker, budget_usd=self.limit / NANOS_PER_DOLLAR,
                    standard_usage_usd=self.settled / NANOS_PER_DOLLAR,
                    unsettled_reserved_usd=self.unresolved / NANOS_PER_DOLLAR, domains=domains)


def coverage_for(stage, domain):
    folder = stage / domain
    recovery = folder / "recovery"
    saved = recovery / "summary.json"
    if saved.is_file():
        result = json.loads(saved.read_bytes())
    else:
        specs = json.loads((stage / "protocol.json").read_bytes())["domains"][domain]
        units = plan_units(domain, {row["unit_id"]: row["batch"] for row in specs})
        manifest = recovery / "manifest-v2.json"
        plan = json.loads(manifest.read_bytes()) if manifest.is_file() else {"candidates": []}
        resolved = validated_units_with_corpus_recovery(domain, units, folder / "primary", CONFIG,
                                                         plan, recovery, work=stage)
        result = corpus_recovery_summary(domain, resolved, plan)
    return dict(final=saved.is_file(), counts=result["counts"], units=result["units"],
                articles=result["articles"], pending_recovery_units=result["pending_recovery_units"],
                units_without_primary_checkpoint=sum(row["original_status"] is None for row in result["rows"]))


def run(stage, limit, workers):
    key = os.getenv("OPENAI_API_KEY") or dotenv_values(ROOT / ".env", encoding="utf-8-sig").get("OPENAI_API_KEY")
    if not key:
        raise ValueError("No OpenAI API credential is available")
    with FileLock(str(stage / "live.lock"), timeout=0):
        policy = dict(model=CONFIG.model, endpoint="https://api.openai.com/v1", budget_nanodollars=limit,
                      input=INPUT, cached=CACHED, write=WRITE, output=OUTPUT)
        freeze_plan(stage / "budget.json", policy, require_existing=False, mismatch="Existing Luna budget changed")
        ledger = SpendLedger(stage / "spend", limit)
        status = "stopped"
        try:
            with OpenAI(api_key=key, base_url=policy["endpoint"], max_retries=0, timeout=180) as client:
                for domain in (FDI, PROC):
                    print(f"{domain}: starting frozen Luna protocol", flush=True)
                    execute_prepared_domain(stage, domain, ledger.client(client, domain), workers=workers)
                    print(f"{domain}: classification and recovery finished", flush=True)
            if ledger.blocker is None:
                status = "complete"
        except (RequestBlocked, RuntimeError) as error:
            ledger.stop(str(error))
        finally:
            coverage = {domain: coverage_for(stage, domain) for domain in (PROC, FDI)}
            report = ledger.report(status, coverage)
            atomic_json(stage / "live_summary.json", report)
            print(json.dumps(report, ensure_ascii=False), flush=True)
        return status == "complete"


def prepare_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--qwen-bundle", type=Path, default=ROOT / "data/archives/qwen4")
    args = parser.parse_args()
    report = prepare(args.stage, args.qwen_bundle)
    print(json.dumps(report["total"], indent=2))


def run_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--max-usd", type=Decimal, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if (not args.max_usd.is_finite() or args.max_usd <= 0 or args.workers < 1
            or not (args.stage / "protocol.json").is_file()):
        parser.error("Use a prepared stage, a positive USD limit and at least one worker")
    raise SystemExit(0 if run(args.stage, int(args.max_usd * NANOS_PER_DOLLAR), args.workers) else 1)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2 or sys.argv[1] not in {"prepare", "run"}:
        raise SystemExit("Usage: python -m scripts.classification.luna {prepare,run} --help")
    command = sys.argv.pop(1)
    (prepare_cli if command == "prepare" else run_cli)()
