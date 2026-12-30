"""Qwen-specific planning, local inference, recovery orchestration and archival replay."""
from __future__ import annotations

import argparse
import hashlib
import re
from dataclasses import asdict, replace
import json
import shutil
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts.utilities.build_provenance_manifest import sha256
from scripts.utilities.archive_io import ZipPath, archive_members
from scripts.classification.classification import (ROOT, LocalConfig, checkpoint, digest, request,
                            prompt_text, freeze_plan, validated_units, inspect_spans, unassigned_summary,
                            reason_review_issues, initial_recovery_candidate, retryable_local_error,
                            build_corpus_recovery_plan, corpus_recovery_result, write_corpus_recovery_summary,
                            corpus_recovery_summary, validated_units_with_corpus_recovery)
from scripts.acquisition.corpus import PROC, FDI
from scripts.utilities.rebuild_offline import write_json


CHECKPOINT_ARCHIVE = "checkpoint_sources.zip"
SOURCE_FOLDERS = {"phase0f2-qwen-final", "phase0f2-qwen-fdi", "phase0f2-qwen-corpus-recovery",
                  "phase0f2-qwen-recovery-test"}
SOURCE_SUFFIXES = {".json", ".jsonl"}


def archive_sources(work, destination):
    """Keep the original file bytes, with stable member order and metadata."""
    files = sorted((path.relative_to(work).as_posix(), path)
                   for folder in SOURCE_FOLDERS for path in (work / folder).rglob("*")
                   if path.is_file() and path.suffix in SOURCE_SUFFIXES)
    with ZipFile(destination, "w") as archive:
        for name, path in files:
            archive.writestr(ZipInfo(name), path.read_bytes(), compress_type=ZIP_DEFLATED)


def verify_source_members(archive):
    for name in archive_members(archive):
        path = PurePosixPath(name)
        if (len(path.parts) < 2 or path.parts[0] not in SOURCE_FOLDERS
                or path.suffix not in SOURCE_SUFFIXES):
            raise ValueError(f"Unexpected checkpoint archive member: {name}")


def consolidate_domain(domain, work, destination):
    recovery = work / "phase0f2-qwen-corpus-recovery" / domain
    manifest_path = recovery / "manifest-v2.json"
    reference_path = recovery / "summary.json"
    config = LocalConfig(**json.loads(manifest_path.read_text(encoding="utf-8"))["config"])
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    plan, units, source, folder = prepare_corpus_recovery(domain, config, work=work, require_existing=True)
    resolved = list(validated_units_with_corpus_recovery(domain, units, source, config, plan, folder, work=work))
    summary = corpus_recovery_summary(domain, resolved, plan)
    if not summary["recovery_requests_complete"]:
        raise ValueError(f"{domain}: recovery still has pending units")
    if summary != reference:
        raise ValueError(f"{domain}: replay differs from saved recovery summary")

    rows = summary.pop("rows")
    excluded = {row["article_id"] for row in rows if not row["resolved_words"]}
    counts = summary["counts"]
    word_categories = ("assigned_words", "unassigned_words", "unresolved_article_words")
    if sum(counts.get(key, 0) for key in word_categories) != counts["source_words"]:
        raise ValueError(f"{domain}: word totals do not reconcile")
    summary["shares_of_source_words"] = {key: counts.get(key, 0) / counts["source_words"]
                                         for key in word_categories}

    folder = destination / domain
    folder.mkdir()
    with (folder / "classifications.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for row, (_, spans, _, _) in zip(rows, resolved, strict=True):
            record = dict(row, article_excluded=row["article_id"] in excluded, spans=spans)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    write_json(folder / "summary.json", summary)
    return dict(config=plan["config"], prompt_sha256=plan["prompt_sha256"],
                original_checkpoint_count=plan["original_checkpoint_count"],
                original_checkpoints_sha256=plan["original_checkpoints_sha256"],
                recovery_manifest_sha256=sha256(manifest_path), recovery_summary_sha256=sha256(reference_path))


def consolidate(destination, *, work=ROOT / "work", source_archive=None):
    """Publish both corpora together after verifying the frozen inputs and replay."""
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f"Use a new consolidation directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="qwen-", dir=destination.parent) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        archive = stage / CHECKPOINT_ARCHIVE
        if source_archive is None:
            archive_sources(Path(work), archive)
        else:
            shutil.copyfile(source_archive, archive)
        with ZipFile(archive) as source:
            verify_source_members(source)
            snapshot = ZipPath(source)
            domains = {domain: consolidate_domain(domain, snapshot, stage) for domain in (PROC, FDI)}
        write_json(stage / "provenance.json", dict(
            version="qwen-phase0f2-consolidation-v1", domains=domains,
            files={path.relative_to(stage).as_posix(): sha256(path)
                   for path in sorted(stage.rglob("*")) if path.is_file()}))
        stage.rename(destination)


def pilot_sample(corpora):
    """Select 20 whole articles deterministically, without using model predictions.

    Length thirds are calculated within each corpus. Keyword matches are only
    candidates for an L3 boundary review, not labels or validation examples.
    """
    terms = re.compile(r"\b(?:guidance|guidelines?|interpretation|convergence|"
                       r"consistent application|orientamenti|linee guida|"
                       r"interpretazione|convergenza|applicazione uniforme)\b", re.I)
    pools = {}
    for domain, articles in sorted(corpora.items()):
        ordered = sorted(articles, key=lambda u: (len(u.text.split()), u.id))
        if len(ordered) < 15 or len({u.id for u in ordered}) != len(ordered):
            raise ValueError(f"Insufficient or duplicate articles in {domain}")
        pools[domain] = {
            "short": ordered[:len(ordered)//3],
            "medium": ordered[len(ordered)//3:2*len(ordered)//3],
            "long": ordered[2*len(ordered)//3:],
            "l3_candidate": [u for u in ordered if terms.search(u.text)],
        }
    if len(pools) != 2:
        raise ValueError("Exactly two corpora are required")
    domains = sorted(pools)
    seen, result = set(), []
    for category_index, category in enumerate(("l3_candidate", "short", "medium", "long")):
        for i in range(5):
            domain = domains[(category_index + i) % 2]
            candidates = [u for u in pools[domain][category] if (domain, u.id) not in seen]
            if not candidates:
                raise ValueError(f"Insufficient {category} candidates in {domain}")
            unit = min(candidates, key=lambda u: digest(["phase0f2-pilot-v1", domain, category, u.id]))
            seen.add((domain, unit.id))
            result.append(dict(domain=domain, article_id=unit.id, category=category,
                               words=len(unit.text.split()),
                               text_sha256=hashlib.sha256(unit.text.encode()).hexdigest()))
    return result

def l3_boundary_sample(corpora, previous_sample):
    """Select three new keyword-matched articles per corpus for a boundary check."""
    pattern = re.compile(r"\b(?:guidance|guidelines?|linee guida|orientamenti|cooperation|"
                         r"consultation|consistent|supervision|cooperazione|consultazione|vigilanza)\b", re.I)
    previous = {(r["domain"], r["article_id"]) for r in previous_sample}
    rows = []
    for domain, articles in sorted(corpora.items()):
        eligible = [u for u in articles if (domain, u.id) not in previous and
                    75 <= len(u.text.split()) <= 1000 and pattern.search(u.text)]
        eligible.sort(key=lambda u: digest(["phase0f2-l3-boundary-v1", domain, u.id]))
        if len(eligible) < 3:
            raise ValueError(f"Insufficient L3 boundary candidates in {domain}")
        for u in eligible[:3]:
            rows.append(dict(domain=domain, article_id=u.id, words=len(u.text.split()),
                             matched_term=pattern.search(u.text).group(0),
                             text_sha256=hashlib.sha256(u.text.encode()).hexdigest()))
    return rows

def local_checkpoint_request(unit, config, template, cache, http, client, headers):
    """Count the actual local request and submit only if the complete budget fits."""
    payload = request(unit, config, template)
    count_body = {"model": config.model, "messages": payload["messages"],
                  "enable_thinking": config.enable_thinking, "enable_tools": False,
                  "context_overflow": "error", "reserve_output_tokens": config.max_completion_tokens}
    counted = http.post("http://127.0.0.1:8888/v1/chat/count_tokens", headers=headers, json=count_body)
    counted.raise_for_status()
    info = counted.json()
    n, window = info.get("input_tokens"), info.get("context_length")
    if type(n) is not int or window != config.context_tokens:
        raise ValueError("Token count or context length could not be verified")
    if n + config.max_completion_tokens + 1024 > window or info.get("fits_context") is not True:
        event = dict(unit_id=unit.cache_id, status="context_budget_exceeded",
                     request_sha256=digest(payload), input_tokens=n, context_tokens=window,
                     output_reserve=config.max_completion_tokens, safety_margin=1024)
        failures = Path(cache) / "preflight_failures.jsonl"
        existing = ([json.loads(line) for line in failures.read_text(encoding="utf-8").splitlines()]
                    if failures.exists() else [])
        if event not in existing:
            with failures.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        return None, event
    audit = {}
    spans = checkpoint(unit, config, template, cache, client=client, audit=audit,
                       metadata={"input_tokens": n, "context_tokens": window,
                                 "output_reserve": config.max_completion_tokens,
                                 "safety_margin": 1024, "thinking": config.enable_thinking},
                       max_attempts=3, retry_api_errors=True)
    return spans, audit

def verify_local_model(http, config, headers):
    """Require the selected local model, quantization and effective context."""
    response = http.get("http://127.0.0.1:8888/v1/models", headers=headers)
    response.raise_for_status()
    models = [m for m in response.json()["data"] if m["id"] == config.model and m.get("loaded")]
    if len(models) != 1:
        raise ValueError("Expected Qwen model is not loaded")
    model = models[0]
    if model.get("quant") != config.quantization or model.get("context_length") != config.context_tokens:
        raise ValueError("Loaded quantization or context differs from configuration")

def procurement_plan(articles, units, config=LocalConfig()):
    """Partition complete acts by a fixed, pilot-calibrated runtime proxy."""
    articles, units = list(articles), list(units)
    if not articles or len({u.id for u in articles}) != len(articles):
        raise ValueError("Missing or duplicate articles")
    if len({u.id for u in units}) != len(units):
        raise ValueError("Duplicate inference units")
    template = prompt_text()
    groups = {}
    for unit in sorted(units, key=lambda u: u.id):
        payload = request(unit, config, template)
        chars = len(payload["messages"][0]["content"])
        words = len(unit.text.split())
        seconds = 0.001797513524849723 * chars + 0.063345563536985 * words
        group = groups.setdefault(unit.act, {"seconds": 0.0, "units": []})
        group["seconds"] += seconds
        group["units"].append(dict(unit_id=unit.id, article_id=f"{unit.act}__{unit.article}",
                                   words=words, text_sha256=hashlib.sha256(unit.text.encode()).hexdigest(),
                                   request_sha256=digest(payload)))
    expected = {u.id for u in articles}
    found = {row["article_id"] for group in groups.values() for row in group["units"]}
    if expected != found:
        raise ValueError("Partition does not cover exactly the source articles")
    batches = [dict(batch=i, acts=[], units=[], estimated_seconds=0.0) for i in range(1, 4)]
    for act, group in sorted(groups.items(), key=lambda item: (-item[1]["seconds"], item[0])):
        batch = min(batches, key=lambda b: (b["estimated_seconds"], b["batch"]))
        batch["acts"].append(act)
        batch["units"].extend(group["units"])
        batch["estimated_seconds"] += group["seconds"]
    for batch in batches:
        batch["acts"].sort()
        batch["units"].sort(key=lambda row: row["unit_id"])
        batch["estimated_seconds"] = round(batch["estimated_seconds"], 2)
        batch["article_count"] = len({row["article_id"] for row in batch["units"]})
    return dict(version="qwen-procurement-plan-v1", domain="appalti_it",
                description="Greedy balancing of whole acts using a runtime proxy fitted to 12 pilot requests; estimates exclude recovery and interruptions.",
                config=asdict(config), prompt_sha256=hashlib.sha256(template.encode()).hexdigest(),
                article_count=len(articles), unit_count=len(units), act_count=len(groups), batches=batches)

def prepare_procurement_plan(config=LocalConfig(), *, work=None, require_existing=False):
    """Write an immutable plan for review without making inference requests."""
    from scripts.acquisition.corpus import PROC, inference_units, targets
    from scripts.utilities.rebuild_offline import verify_inputs
    verify_inputs(PROC)
    articles = targets(PROC)
    plan = procurement_plan(articles, inference_units(articles), config)
    path = (work or ROOT / "work") / "phase0f2-qwen-final" / "procurement_plan.json"
    freeze_plan(path, plan, require_existing=require_existing,
                mismatch="Existing plan differs from current inputs or configuration; preserve and inspect it")
    return plan

def procurement_batch_units(number, config=LocalConfig()):
    """Rebuild and verify exactly the units assigned to one planned batch."""
    from scripts.acquisition.corpus import PROC, inference_units, targets
    if number not in (1, 2, 3):
        raise ValueError("Invalid procurement batch")
    plan = prepare_procurement_plan(config)
    selected = {row["unit_id"] for row in plan["batches"][number - 1]["units"]}
    units = [u for u in inference_units(targets(PROC)) if u.id in selected]
    if {u.id for u in units} != selected:
        raise ValueError("Batch no longer matches the verified plan")
    return units

def prepare_fdi_plan(config=LocalConfig(), *, work=None, require_existing=False):
    """Verify and freeze the FDI target inventory without making model calls."""
    from scripts.acquisition.corpus import FDI, inference_units, targets
    from scripts.utilities.rebuild_offline import verify_inputs
    verify_inputs(FDI)
    articles = targets(FDI)
    units = inference_units(articles)
    if not units or len({u.id for u in units}) != len(units):
        raise ValueError("Missing or duplicate FDI units")
    if {u.id for u in articles} != {f"{u.act}__{u.article}" for u in units}:
        raise ValueError("FDI units do not cover the source articles")
    template = prompt_text()
    rows = [dict(unit_id=u.id, article_id=f"{u.act}__{u.article}",
                 words=len(u.text.split()), text_sha256=hashlib.sha256(u.text.encode()).hexdigest(),
                 request_sha256=digest(request(u, config, template)))
            for u in sorted(units, key=lambda x: x.id)]
    plan = dict(version="qwen-fdi-plan-v1", domain=FDI, config=asdict(config),
                prompt_sha256=hashlib.sha256(template.encode()).hexdigest(),
                article_count=len(articles), unit_count=len(units),
                act_count=len({u.act for u in units}), units=rows)
    path = (work or ROOT / "work") / "phase0f2-qwen-fdi" / "fdi_plan.json"
    freeze_plan(path, plan, require_existing=require_existing,
                mismatch="Existing FDI plan differs from current inputs or configuration")
    return plan

def fdi_plan_units(config=LocalConfig(), *, work=None, require_existing=False):
    from scripts.acquisition.corpus import FDI, inference_units, targets
    plan = prepare_fdi_plan(config, work=work, require_existing=require_existing)
    expected = {row["unit_id"] for row in plan["units"]}
    units = inference_units(targets(FDI))
    if {u.id for u in units} != expected:
        raise ValueError("FDI units do not match the verified plan")
    return units

def write_batch_summary(number, units, cache, config):
    """Atomically write a summary derived only from existing checkpoints."""
    summary = summarize_local_batch(units, cache, config)
    destination = Path(cache).parent / ("fdi-summary.json" if number == "fdi" else f"proc-{number}-summary.json")
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    print("Batch summary:", destination, "resolved articles:", summary["resolved_articles"],
          "unresolved articles:", summary["unresolved_articles"], flush=True)
    return summary

def summarize_procurement_batch(number, config=LocalConfig()):
    """Summarize an existing batch offline without creating an inference client."""
    from filelock import FileLock
    units = procurement_batch_units(number, config)
    cache = ROOT / "work" / "phase0f2-qwen-final" / "checkpoints"
    if not cache.is_dir():
        raise ValueError("No local checkpoint directory exists")
    with FileLock(str(cache / "inference.lock"), timeout=0):
        return write_batch_summary(number, units, cache, config)

def corpus_recovery_units(domain, config=LocalConfig(), *, work=None, require_existing=False):
    """Rebuild one verified corpus and identify its original checkpoint directory."""
    from scripts.acquisition.corpus import PROC, FDI, inference_units, targets
    work = work or ROOT / "work"
    if domain == PROC:
        plan = prepare_procurement_plan(config, work=work, require_existing=require_existing)
        units = inference_units(targets(PROC))
        expected = {r["unit_id"] for b in plan["batches"] for r in b["units"]}
        cache = work / "phase0f2-qwen-final" / "checkpoints"
    elif domain == FDI:
        units = fdi_plan_units(config, work=work, require_existing=require_existing)
        expected = {u.id for u in units}
        cache = work / "phase0f2-qwen-fdi" / "checkpoints"
    else:
        raise ValueError("Select exactly one study corpus")
    if len(units) != len(expected) or {u.id for u in units} != expected or not cache.is_dir():
        raise ValueError("Corpus inventory or original checkpoints do not match the verified plan")
    return units, cache

def prepare_corpus_recovery(domain, config=LocalConfig(), *, work=None, require_existing=False):
    """Freeze an objective recovery inventory for one corpus without inference."""
    work = work or ROOT / "work"
    units, source = corpus_recovery_units(domain, config, work=work, require_existing=require_existing)
    plan = build_corpus_recovery_plan(domain, units, source, config, work=work)
    folder = work / "phase0f2-qwen-corpus-recovery" / domain
    freeze_plan(folder / "manifest-v2.json", plan, require_existing=require_existing,
                mismatch="Recovery inventory changed; preserve and inspect the existing manifest")
    return plan, units, source, folder

def run_corpus_recovery(domain, config=LocalConfig()):
    """Run the frozen recovery policy for one local corpus and save an audited view."""
    import httpx
    from dotenv import dotenv_values
    from filelock import FileLock
    from openai import OpenAI
    from scripts.acquisition.corpus import structural_positions
    print("Preparing and checking the offline recovery inventory for", domain, flush=True)
    plan, units, source, folder = prepare_corpus_recovery(domain, config)
    print("Eligible units:", len(plan["candidates"]), "unsupported:", len(plan["unsupported"]),
          "matching experimental attempts:", sum(bool(x.get("experimental_attempt_sha256")) for x in plan["candidates"]), flush=True)
    key = dotenv_values(ROOT / ".env.qwen", encoding="utf-8-sig").get("UNSLOTH_API_KEY")
    if not key:
        raise ValueError("Missing UNSLOTH_API_KEY in .env.qwen")
    headers = {"Authorization": f"Bearer {key}"}
    cache = folder / "checkpoints"
    cache.mkdir(parents=True, exist_ok=True)
    template = prompt_text()
    lookup = {u.id: u for u in units}
    markers = structural_positions(units)
    candidates = sorted(plan["candidates"], key=lambda r: (lookup[r["unit_id"]].act,
                        lookup[r["unit_id"]].article,
                        int(lookup[r["unit_id"]].fragment[2:]) if lookup[r["unit_id"]].fragment else 0))
    global_lock = ROOT / "work" / "phase0f2-qwen-corpus-recovery" / "inference.lock"
    global_lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(global_lock), timeout=0), FileLock(str(source / "inference.lock"), timeout=0), FileLock(str(cache / "inference.lock"), timeout=0):
        # Verify the original checkpoint snapshot again after acquiring the lock.
        print("Rechecking original checkpoints under lock; this can take a few minutes.", flush=True)
        plan, _, _, _ = prepare_corpus_recovery(domain, config)
        with httpx.Client(timeout=60, trust_env=False) as http:
            verify_local_model(http, config, headers)
            print("Local model and context verified; starting eligible units.", flush=True)
            client = OpenAI(api_key=key, base_url="http://127.0.0.1:8888/v1", max_retries=0,
                            timeout=1800, http_client=http)
            for number, item in enumerate(candidates, 1):
                unit = lookup[item["unit_id"]]
                for _ in range(3):
                    spans, detail = corpus_recovery_result(domain, unit, item["kind"], config,
                                                            template, folder, structural=markers.get(unit.id, {}))
                    if detail["state"] not in ("needs_attempt", "needs_review"):
                        print(f"[{number}/{len(candidates)}]", unit.id, detail["state"],
                              detail.get("stage", ""), detail.get("origin", ""),
                              detail.get("error", ""), flush=True)
                        break
                    task = detail["unit"]
                    print(f"[{number}/{len(candidates)}]", unit.id, detail["state"], flush=True)
                    _, audit = local_checkpoint_request(task, config, template, cache, http, client, headers)
                    if audit.get("status") in ("context_budget_exceeded", "api_error"):
                        print(unit.id, audit["status"], "left unresolved", flush=True)
                        break
                else:
                    raise RuntimeError(f"Unexpected recovery state for {unit.id}")
        summary, path = write_corpus_recovery_summary(domain, units, source, config, plan, folder)
        print("Recovery summary:", path, json.dumps(summary["counts"], ensure_ascii=False), flush=True)
    return summary

def summarize_corpus_recovery(domain, config=LocalConfig()):
    """Regenerate a corpus recovery report offline from verified checkpoints."""
    from filelock import FileLock
    plan, units, source, folder = prepare_corpus_recovery(domain, config)
    cache = folder / "checkpoints"
    cache.mkdir(parents=True, exist_ok=True)
    global_lock = ROOT / "work" / "phase0f2-qwen-corpus-recovery" / "inference.lock"
    global_lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(global_lock), timeout=0), FileLock(str(source / "inference.lock"), timeout=0), FileLock(str(cache / "inference.lock"), timeout=0):
        plan, units, source, folder = prepare_corpus_recovery(domain, config)
        summary, path = write_corpus_recovery_summary(domain, units, source, config, plan, folder)
        print("Recovery summary:", path, json.dumps(summary["counts"], ensure_ascii=False))
        return summary

def prepare_procurement_recovery_test(article_id, config=LocalConfig()):
    """Select unresolved reason-format failures within one complete article."""
    plan = prepare_procurement_plan(config)
    batches = [b["batch"] for b in plan["batches"]
               if any(r["article_id"] == article_id for r in b["units"])]
    if len(batches) != 1:
        raise ValueError("Article must belong to exactly one procurement batch")
    units = [u for u in procurement_batch_units(batches[0], config)
             if f"{u.act}__{u.article}" == article_id]
    source = ROOT / "work" / "phase0f2-qwen-final" / "checkpoints"
    if not source.is_dir():
        raise ValueError("Procurement checkpoint directory is missing")
    candidates = []
    for unit, spans, row, error in validated_units(units, source, config, prompt_version="current"):
        if spans is None and error == "Invalid unassigned reason code or missing explanation":
            candidates.append(replace(unit, retry=True, retry_feedback_v2=True))
    candidates.sort(key=lambda u: int(u.fragment[2:]) if u.fragment else 0)
    if not candidates:
        raise ValueError("No eligible unresolved reason-format failures for this article")
    template = prompt_text()
    manifest = dict(version="qwen-reason-format-test-v2", domain="appalti_it", article_id=article_id,
                    config=asdict(config), prompt_sha256=hashlib.sha256(template.encode()).hexdigest(),
                    selection="Unresolved units whose last recovery failed the unassigned reason format check.",
                    units=[dict(unit_id=u.id, cache_id=u.cache_id,
                                text_sha256=hashlib.sha256(u.text.encode()).hexdigest(),
                                request_sha256=digest(request(u, config, template))) for u in candidates])
    folder = ROOT / "work" / "phase0f2-qwen-recovery-test" / digest(["appalti_it", article_id])[:16]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "manifest.json"
    content = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != content:
        raise ValueError("Recovery test selection or configuration changed; preserve and inspect the manifest")
    if not path.exists():
        path.write_text(content, encoding="utf-8")
    return candidates, folder

def prepare_procurement_reason_review(article_id, config=LocalConfig()):
    """Select failed format-test responses for an isolated model reason review."""
    candidates, test_folder = prepare_procurement_recovery_test(article_id, config)
    source_cache = test_folder / "checkpoints"
    template = prompt_text()
    units, sources = [], []
    for candidate in candidates:
        audit = {}
        checkpoint(candidate, config, template, source_cache, audit=audit)
        if audit.get("status") != "invalid" or audit.get("error") != "Invalid unassigned reason code or missing explanation":
            continue
        unit = replace(candidate, retry=False, retry_feedback_v2=False,
                       reason_review_source=audit["raw"])
        issues = reason_review_issues(unit)
        units.append(unit)
        sources.append(dict(unit_id=unit.id, source_cache_id=candidate.cache_id,
                            source_response_sha256=hashlib.sha256(audit["raw"].encode()).hexdigest(),
                            request_sha256=digest(request(unit, config, template)),
                            spans=[dict(start=x["start"], end=x["end"]) for x in issues]))
    if not units:
        raise ValueError("No eligible failed recovery responses for reason review")
    folder = test_folder / "reason-review-v1"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = dict(version="qwen-unassigned-reason-review-v1", domain="appalti_it",
                    article_id=article_id, config=asdict(config),
                    prompt_sha256=hashlib.sha256(template.encode()).hexdigest(), sources=sources,
                    policy="The model reviews invalid unassigned reasons or requests reclassification; original labels and indices are preserved. Results are experimental and not merged automatically.")
    path = folder / "manifest.json"
    content = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != content:
        raise ValueError("Reason review selection changed; preserve and inspect the manifest")
    if not path.exists():
        path.write_text(content, encoding="utf-8")
    return units, folder

def infer_local_pilot(*, phase, config=LocalConfig(), recovery_article=None):
    """Run a local pilot, diagnostic, or one verified procurement batch."""
    import httpx
    from dotenv import dotenv_values
    from filelock import FileLock
    from openai import OpenAI
    from scripts.acquisition.corpus import PROC, FDI, inference_units, targets
    from scripts.utilities.rebuild_offline import verify_inputs
    if phase not in ("smoke", "pilot", "reason-test", "proc-1", "proc-2", "proc-3", "fdi", "proc-recovery-test", "proc-reason-review"):
        raise ValueError("Unknown local inference phase")
    production = phase in ("proc-1", "proc-2", "proc-3", "fdi")
    key = dotenv_values(ROOT / ".env.qwen", encoding="utf-8-sig").get("UNSLOTH_API_KEY")
    if not key:
        raise ValueError("Missing UNSLOTH_API_KEY in .env.qwen")
    base = "http://127.0.0.1:8888/v1"
    headers = {"Authorization": f"Bearer {key}"}
    with httpx.Client(timeout=60, trust_env=False) as http:
        verify_local_model(http, config, headers)
        if production:
            units = fdi_plan_units(config) if phase == "fdi" else procurement_batch_units(int(phase[-1]), config)
            cache = ROOT / "work" / ("phase0f2-qwen-fdi" if phase == "fdi" else "phase0f2-qwen-final") / "checkpoints"
        elif phase == "proc-recovery-test":
            if not recovery_article:
                raise ValueError("Specify the procurement article for the recovery test")
            units, recovery_folder = prepare_procurement_recovery_test(recovery_article, config)
            cache = recovery_folder / "checkpoints"
        elif phase == "proc-reason-review":
            if not recovery_article:
                raise ValueError("Specify the procurement article for the reason review")
            units, recovery_folder = prepare_procurement_reason_review(recovery_article, config)
            cache = recovery_folder / "checkpoints"
        else:
            for domain in (PROC, FDI):
                verify_inputs(domain)
            articles = {domain: targets(domain) for domain in (PROC, FDI)}
            sample = pilot_sample(articles)
            cache = ROOT / "work" / ("phase0f2-qwen-reason-test" if phase == "reason-test"
                                     else "phase0f2-qwen-100k")
            cache.mkdir(parents=True, exist_ok=True)
            manifest = cache / "pilot_sample.json"
            selection = json.dumps(sample, ensure_ascii=False, indent=2) + "\n"
            if manifest.exists() and manifest.read_text(encoding="utf-8") != selection:
                raise ValueError("Pilot sample changed; preserve and inspect the existing manifest")
            if not manifest.exists():
                manifest.write_text(selection, encoding="utf-8")
            selected = {(row["domain"], row["article_id"]) for row in sample}
            target_ids = {"32023R1441__22", "32023R1441__5"}
            if phase == "reason-test":
                boundary = l3_boundary_sample(articles, sample)
                boundary_manifest = cache / "l3_boundary_sample.json"
                content = json.dumps(boundary, ensure_ascii=False, indent=2) + "\n"
                if boundary_manifest.exists() and boundary_manifest.read_text(encoding="utf-8") != content:
                    raise ValueError("L3 boundary sample changed; preserve and inspect its manifest")
                if not boundary_manifest.exists():
                    boundary_manifest.write_text(content, encoding="utf-8")
                selected = {(r["domain"], r["article_id"]) for r in boundary}
                selected.update((r["domain"], r["article_id"]) for r in sample if r["article_id"] in target_ids)
            units = []
            for domain in (PROC, FDI):
                chosen = [u for u in articles[domain] if (domain, u.id) in selected]
                units.extend(inference_units(chosen))
            if phase == "reason-test":
                if not target_ids.issubset({u.id for u in units}) or len(units) != 8:
                    raise ValueError("Reason-format test units do not match the pilot")
                units = [replace(u, retry=True, retry_feedback=True) if u.id in target_ids else u for u in units]
        cache.mkdir(parents=True, exist_ok=True)
        # A short unit is used for the smoke test and reused during the pilot.
        smoke = min(units, key=lambda u: (len(u.text.split()), u.id))
        units.sort(key=(lambda u: (u.act, u.article, int(u.fragment[2:]) if u.fragment else 0)) if production else
                   (lambda u: (u is not smoke, u.act, u.article, u.fragment)))
        template = prompt_text()
        if phase == "pilot":
            smoke_audit = {}
            checkpoint(units[0], config, template, cache, audit=smoke_audit)
            if smoke_audit.get("status") != "valid":
                raise ValueError("A valid smoke test is required before the pilot")
        if phase == "smoke":
            units = units[:1]
        client = OpenAI(api_key=key, base_url=base, max_retries=0, timeout=1800,
                        http_client=http)
        # OS locks are released if the process exits, including an abrupt termination.
        lock = FileLock(str(cache / "inference.lock"), timeout=0)
        lock.acquire()
        try:
            from collections import deque
            queue = deque(units)
            while queue:
                unit = queue.popleft()
                audit = {}
                checkpoint(unit, config, template, cache, audit=audit)
                if audit:
                    print(unit.id, "existing", audit.get("status"), flush=True)
                    if audit.get("status") == "valid":
                        continue
                    if phase == "proc-reason-review" and audit.get("status") == "invalid":
                        print(unit.id, "reason review unresolved", flush=True)
                        continue
                    if retryable_local_error(audit):
                        print(unit.id, "retrying recorded transient error", flush=True)
                        audit = {}
                    elif audit.get("status") == "api_error":
                        raise RuntimeError(f"Review the original attempt for {unit.id}")
                if audit:
                    if audit.get("refusal") or audit.get("finish_reason") == "content_filter":
                        print(unit.id, "refused or filtered; leaving unresolved", flush=True)
                        continue
                    if audit.get("status") != "invalid":
                        raise RuntimeError(f"Review the original attempt for {unit.id}")
                    # Preserve the original and use the pipeline's distinct recovery identity.
                    unit = initial_recovery_candidate(unit, audit.get("error"), reason_feedback=production)
                    audit = {}
                    checkpoint(unit, config, template, cache, audit=audit)
                    if audit:
                        if audit.get("status") == "valid":
                            print(unit.id, "existing valid recovery", flush=True)
                            continue
                        if retryable_local_error(audit):
                            print(unit.id, "retrying transient recovery error", flush=True)
                            audit = {}
                    if audit:
                        if audit.get("refusal") or audit.get("finish_reason") == "content_filter":
                            print(unit.id, "recovery refused or filtered; leaving unresolved", flush=True)
                            continue
                        if audit.get("status") == "invalid" and not audit.get("refusal"):
                            print(unit.id, "unresolved after recovery; continuing pilot", flush=True)
                            continue
                        raise RuntimeError(f"Review the recovery attempt for {unit.id}")
                    print(unit.id, "running one separate recovery attempt", flush=True)
                _, audit = local_checkpoint_request(unit, config, template, cache, http, client, headers)
                if audit.get("status") == "context_budget_exceeded":
                    print(unit.id, "context budget exceeded; leaving unresolved:",
                          "input", audit["input_tokens"], "output reserve", audit["output_reserve"],
                          "margin", audit["safety_margin"], "context", audit["context_tokens"], flush=True)
                    continue
                print(unit.id, audit.get("status"), "seconds", round(audit.get("elapsed_seconds", 0), 2),
                      "finish", audit.get("finish_reason"), "error", audit.get("error"), flush=True)
                if audit.get("status") != "valid":
                    if phase == "proc-reason-review" and audit.get("status") == "invalid":
                        print("Reason review unresolved; preserving source response.", flush=True)
                        continue
                    if audit.get("refusal") or audit.get("finish_reason") == "content_filter":
                        print("Refused or filtered; leaving unit unresolved and continuing pilot.", flush=True)
                        continue
                    if unit.retry and audit.get("status") == "invalid" and not audit.get("refusal"):
                        print("Recovery invalid; leaving unit unresolved and continuing pilot.", flush=True)
                        continue
                    if not unit.retry and audit.get("status") == "invalid" and not audit.get("refusal"):
                        print("Invalid response; scheduling one recovery attempt.", flush=True)
                        queue.appendleft(unit)
                        continue
                    print("Pilot stopped for review.", flush=True)
                    break
            if production:
                write_batch_summary("fdi" if phase == "fdi" else int(phase[-1]), units, cache, config)
            elif phase in ("proc-recovery-test", "proc-reason-review"):
                rows = []
                for unit in units:
                    audit = {}
                    spans = checkpoint(unit, config, template, cache, audit=audit)
                    rows.append(dict(unit=unit.id, status=audit.get("status", "missing"),
                                     valid=spans is not None, error=audit.get("error"),
                                     coverage=audit.get("coverage")))
                path = recovery_folder / "summary.json"
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                tmp.replace(path)
                print("Recovery test summary:", path, "valid:", sum(r["valid"] for r in rows),
                      "of", len(rows), flush=True)
        finally:
            lock.release()

def summarize_local_batch(units, cache, config):
    """Audit effective responses and require every fragment for article resolution."""
    units = list(units)
    articles, rows = {}, []
    for unit, spans, row, error in validated_units(units, cache, config, prompt_version="current"):
        key = f"{unit.act}__{unit.article}"
        articles.setdefault(key, []).append(spans is not None)
        metrics = inspect_spans(spans, len(unit.text.split()))
        rows.append(dict(**row, words=metrics["words"], assigned=metrics["assigned"],
                         unassigned=metrics["unassigned"], missing=metrics["missing"], error=error))
    resolved = sum(all(statuses) for statuses in articles.values())
    return dict(units=len(units), articles=len(articles), resolved_articles=resolved,
                unresolved_articles=len(articles)-resolved, diagnostics=unassigned_summary(rows), rows=rows)


def inference_cli():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare-procurement-plan", action="store_true")
    group.add_argument("--prepare-fdi-plan", action="store_true")
    group.add_argument("--local-procurement-batch", type=int, choices=(1, 2, 3))
    group.add_argument("--summarize-procurement-batch", type=int, choices=(1, 2, 3))
    group.add_argument("--local-fdi", action="store_true")
    group.add_argument("--prepare-corpus-recovery", choices=("appalti_it", "fdi_screening"))
    group.add_argument("--local-corpus-recovery", choices=("appalti_it", "fdi_screening"))
    group.add_argument("--summarize-corpus-recovery", choices=("appalti_it", "fdi_screening"))
    group.add_argument("--prepare-procurement-recovery-test", metavar="ARTICLE_ID")
    group.add_argument("--local-procurement-recovery-test", metavar="ARTICLE_ID")
    group.add_argument("--prepare-procurement-reason-review", metavar="ARTICLE_ID")
    group.add_argument("--local-procurement-reason-review", metavar="ARTICLE_ID")
    group.add_argument("--local-pilot", choices=("smoke", "pilot", "reason-test"))
    args = parser.parse_args()
    if args.prepare_procurement_plan:
        plan = prepare_procurement_plan()
        for batch in plan["batches"]:
            print("Batch", batch["batch"], "acts", len(batch["acts"]), "articles",
                  batch["article_count"], "units", len(batch["units"]),
                  "estimated hours", round(batch["estimated_seconds"] / 3600, 1))
    elif args.prepare_fdi_plan:
        plan = prepare_fdi_plan()
        print("FDI acts", plan["act_count"], "articles", plan["article_count"], "units", plan["unit_count"])
    elif args.local_procurement_batch:
        infer_local_pilot(phase=f"proc-{args.local_procurement_batch}")
    elif args.summarize_procurement_batch:
        summarize_procurement_batch(args.summarize_procurement_batch)
    elif args.local_fdi:
        infer_local_pilot(phase="fdi")
    elif args.prepare_corpus_recovery:
        plan, _, _, folder = prepare_corpus_recovery(args.prepare_corpus_recovery)
        print("Eligible units:", len(plan["candidates"]), "unsupported:", len(plan["unsupported"]),
              "experimental attempts:", sum(bool(r["experimental_attempt_sha256"]) for r in plan["candidates"]),
              "manifest:", folder / "manifest-v2.json")
    elif args.local_corpus_recovery:
        run_corpus_recovery(args.local_corpus_recovery)
    elif args.summarize_corpus_recovery:
        summarize_corpus_recovery(args.summarize_corpus_recovery)
    elif args.prepare_procurement_recovery_test:
        units, folder = prepare_procurement_recovery_test(args.prepare_procurement_recovery_test)
        print("Eligible units:", len(units), ", ".join(u.id for u in units), "manifest:", folder / "manifest.json")
    elif args.local_procurement_recovery_test:
        infer_local_pilot(phase="proc-recovery-test", recovery_article=args.local_procurement_recovery_test)
    elif args.prepare_procurement_reason_review:
        units, folder = prepare_procurement_reason_review(args.prepare_procurement_reason_review)
        print("Eligible units:", len(units), ", ".join(u.id for u in units), "manifest:", folder / "manifest.json")
    elif args.local_procurement_reason_review:
        infer_local_pilot(phase="proc-reason-review", recovery_article=args.local_procurement_reason_review)
    else:
        infer_local_pilot(phase=args.local_pilot)


def consolidate_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--work", type=Path, default=ROOT / "work")
    inputs.add_argument("--source-archive", type=Path)
    args = parser.parse_args()
    consolidate(args.stage, work=args.work, source_archive=args.source_archive)
    print(f"Verified Qwen classifications written to {args.stage}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "consolidate":
        del sys.argv[1]
        consolidate_cli()
    else:
        inference_cli()
