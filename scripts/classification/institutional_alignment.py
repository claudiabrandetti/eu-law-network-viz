"""Classify Institutional Alignment units with Luna and an actual-charge budget ceiling."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import json
import os

from scripts import ROOT
from scripts.utilities.archive_io import open_archive

from dotenv import dotenv_values
from openai import OpenAI

from scripts.classification.classification import (Unit, checkpoint, initial_recovery_candidate, prompt_text,
                            reason_review_issues, recovery_candidate, recovery_error_kind, request)
from scripts.classification.luna import CONFIG
from scripts.classification.luna import usage_charge
from scripts.analysis.institutional_alignment import build_luna_preflight, read_protocol, EXTRACT_DIR

WORK = ROOT / "work/institutional_alignment"
CHECKPOINTS = WORK / "checkpoints"
ARCHIVE = WORK / "classifications.jsonl"
SUMMARY = WORK / "run_summary.json"
INITIAL_CREDIT_USD = 6.38
INPUT_USD_PER_MILLION = 0.10
OUTPUT_USD_PER_MILLION = 0.50
WORKERS = 8
MAX_ATTEMPTS = 5


def load_units():
    full = {}
    units = []
    for doc in read_protocol()["documents"]:
        text = (EXTRACT_DIR / f"{doc['id']}.txt").read_text(encoding="utf-8")
        full[doc["id"]] = text
        rows = json.loads((EXTRACT_DIR / f"{doc['id']}_units.json").read_text(encoding="utf-8"))
        for row in rows:
            units.append((doc["id"], Unit(act=doc["id"], article=row["unit_id"],
                                          text=row["text"], context=text), row))
    return units


def projected_cost(unit, template):
    payload = request(unit, CONFIG, template)
    input_tokens = max(100, (len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) + 2) // 3)
    # Match the offline preflight: one 360-token response, 5% recovery allowance,
    # then a 25% contingency. This is a workload estimate, not a reservation.
    return (input_tokens * INPUT_USD_PER_MILLION + 360 * OUTPUT_USD_PER_MILLION) / 1e6 * 1.3125


def checkpoint_spend():
    total = 0.0
    for path in CHECKPOINTS.glob("*/*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("usage"):
            total += usage_charge(record["usage"]) / 1_000_000_000
    return total


def classify_one(client, template, item):
    doc_id, unit, source = item
    audit = {}
    try:
        spans = checkpoint(unit, CONFIG, template, CHECKPOINTS, client=client,
                           max_attempts=MAX_ATTEMPTS, audit=audit, retry_api_errors=True)
        if spans is None and audit.get("status") == "invalid" and not audit.get("refusal"):
            retry = initial_recovery_candidate(unit, audit.get("error"), reason_feedback=True)
            retry_audit = {}
            spans = checkpoint(retry, CONFIG, template, CHECKPOINTS, client=client,
                               max_attempts=MAX_ATTEMPTS, audit=retry_audit, retry_api_errors=True)
            if retry_audit:
                audit = retry_audit
            if spans is None and audit.get("status") == "invalid" and not audit.get("refusal"):
                kind = recovery_error_kind(audit.get("error"))
                if kind:
                    retry = recovery_candidate(unit, kind)
                    retry_audit = {}
                    spans = checkpoint(retry, CONFIG, template, CHECKPOINTS, client=client,
                                       max_attempts=MAX_ATTEMPTS, audit=retry_audit, retry_api_errors=True)
                    if retry_audit:
                        audit = retry_audit
            if (spans is None and audit.get("status") == "invalid" and not audit.get("refusal")
                    and audit.get("error") == "Invalid unassigned reason code or missing explanation"
                    and audit.get("raw")):
                review = replace(unit, reason_review_source=audit["raw"])
                reason_review_issues(review)
                review_audit = {}
                spans = checkpoint(review, CONFIG, template, CHECKPOINTS, client=client,
                                   max_attempts=MAX_ATTEMPTS, audit=review_audit, retry_api_errors=True)
                if review_audit:
                    audit = review_audit
            if (spans is None and audit.get("status") == "invalid"
                    and audit.get("error") == "Reason review requires reclassification"):
                # The shared generic retry reclassifies the whole unit under the
                # frozen prompt and validator after reason review requests it.
                generic_retry = replace(unit, retry=True)
                retry_audit = {}
                spans = checkpoint(generic_retry, CONFIG, template, CHECKPOINTS, client=client,
                                   max_attempts=MAX_ATTEMPTS, audit=retry_audit, retry_api_errors=True)
                if retry_audit:
                    audit = retry_audit
    except RuntimeError as exc:
        return {"document_id": doc_id, "unit_id": source["unit_id"],
                "status": "technical_error", "error": str(exc)}
    return {"document_id": doc_id, "unit_id": source["unit_id"],
            "status": "complete" if spans is not None else "technical_error",
            "spans": spans or [], "error": audit.get("error")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-usd", type=float, default=None,
                        help="Maximum spend available to this study; defaults to live residual credit")
    args = parser.parse_args()
    live = json.loads((open_archive(ROOT / "data/archives/luna") / "live_summary.json").read_text(encoding="utf-8"))
    settled = float(live["standard_usage_usd"])
    unresolved = float(live["unsettled_reserved_usd"])
    available = INITIAL_CREDIT_USD - settled - unresolved
    ceiling = min(available, args.max_usd) if args.max_usd is not None else available
    if ceiling <= 0:
        raise SystemExit("No unreserved budget remains")

    preflight = build_luna_preflight(initial_credit_usd=INITIAL_CREDIT_USD)
    if preflight["projected_with_contingency_usd"] > ceiling:
        raise SystemExit("Projected study cost exceeds the current residual budget")

    key = dotenv_values(ROOT / ".env", encoding="utf-8-sig", interpolate=False).get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key:
        raise SystemExit("No OpenAI API credential is available")
    WORK.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    units = load_units()
    template = prompt_text()
    rows_by_key = {}
    if ARCHIVE.is_file():
        rows_by_key = {f"{row['document_id']}::{row['unit_id']}": row
                       for row in (json.loads(line) for line in ARCHIVE.read_text(encoding="utf-8").splitlines()
                                   if line.strip())}
    pending_units = [(doc_id, unit, source) for doc_id, unit, source in units
                     if rows_by_key.get(f"{doc_id}::{source['unit_id']}", {}).get("status") != "complete"]
    projected = [projected_cost(unit, template) for _, unit, _ in pending_units]

    with OpenAI(api_key=key, max_retries=0, timeout=180) as client:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for start in range(0, len(pending_units), WORKERS):
                batch = pending_units[start:start + WORKERS]
                spent = checkpoint_spend()
                # Keep the overall budget ceiling, but replace the old per-request
                # worst-case reservation with projected remaining workload plus buffer.
                if spent + sum(projected[start:]) > ceiling:
                    print(f"Budget ceiling reached before batch {start // WORKERS + 1}; no requests sent", flush=True)
                    break
                futures = {pool.submit(classify_one, client, template, item): item for item in batch}
                batch_rows = []
                for future in as_completed(futures):
                    batch_rows.append(future.result())
                for row in batch_rows:
                    rows_by_key[f"{row['document_id']}::{row['unit_id']}"] = row
                spent = checkpoint_spend()
                print(f"{min(start + len(batch), len(pending_units))}/{len(pending_units)} pending units; charged ${spent:.4f}", flush=True)

    rows = list(rows_by_key.values())
    source_order = {f"{doc_id}::{unit_id}": index for index, (doc_id, _, source) in enumerate(units)
                    for unit_id in [source["unit_id"]]}
    rows.sort(key=lambda row: source_order[f"{row['document_id']}::{row['unit_id']}"])
    ARCHIVE.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    summary = {"protocol_id": read_protocol()["protocol_id"], "model": CONFIG.model,
               "processed_units": len(rows), "total_units": len(units),
               "complete_units": sum(row["status"] == "complete" for row in rows),
               "unresolved_units": sum(row["status"] != "complete" for row in rows),
               "study_charged_usd": round(spent, 8), "study_ceiling_usd": round(ceiling, 8),
               "remaining_credit_usd": round(available - spent, 8),
               "checkpoint_directory": str(CHECKPOINTS), "classification_archive": str(ARCHIVE)}
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**summary, "summary": str(SUMMARY)}, ensure_ascii=False))
    if len(rows) != len(units):
        raise SystemExit("Classification stopped before the full sample was archived")


if __name__ == "__main__":
    main()
