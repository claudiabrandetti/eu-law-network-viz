"""One indexed request per unit. Offline validation never constructs a client."""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
LONG_ARTICLE = "l_145_2018__art1"
OUTPUT_OVERRIDES = {LONG_ARTICLE: 32768}
LABELS = {f"level_{n}": f"L{n}" for n in range(1, 5)}
LABELS["unassigned"] = "unassigned"


@dataclass(frozen=True)
class Unit:
    act: str
    article: str
    text: str
    context: str
    fragment: str = ""
    notices: tuple = ()
    retry: bool = False

    @property
    def id(self):
        return f"{self.act}__{self.article}{self.fragment}"

    @property
    def cache_id(self):
        return (self.id + ("__without_notices" if self.notices else "")
                + ("__recovery_v1" if self.retry else ""))

    def indexed_words(self):
        words = self.text.split()
        positions = []
        cursor = 1
        for start, end, reason in self.notices:
            if not cursor <= start <= end <= len(words) or not reason:
                raise ValueError(f"Invalid source notice in {self.id}")
            positions.extend(range(cursor, start))
            cursor = end + 1
        positions.extend(range(cursor, len(words)+1))
        return [words[i-1] for i in positions], positions


@dataclass(frozen=True)
class Config:
    model: str = "gpt-4.1-mini-2025-04-14"
    max_completion_tokens: int = 8000
    context_chars: int = 40000
    temperature: float = 0.0

    def for_unit(self, unit):
        limit = OUTPUT_OVERRIDES.get(unit.id, self.max_completion_tokens)
        return replace(self, max_completion_tokens=limit)


def inspect_spans(spans, n):
    """Report union coverage independently of span validity and label quality."""
    errors, covered, assigned, explicit = set(), set(), set(), set()
    counts = Counter()
    cursor = 1
    if n <= 0 or not isinstance(spans, list) or not spans:
        errors.add("empty")
        spans = []
    for span in spans:
        if not isinstance(span, dict) or set(span) != {"start", "end", "label", "reason"}:
            errors.add("fields")
            continue
        start, end, label = span["start"], span["end"], span["label"]
        if not isinstance(span["reason"], str) or not span["reason"].strip():
            errors.add("reason")
        if not isinstance(label, str) or label not in LABELS:
            errors.add("label")
            continue
        if type(start) is not int or type(end) is not int:
            errors.add("index_type")
            continue
        if start > end:
            errors.add("inverted")
        if start < 1 or end > n:
            errors.add("out_of_bounds")
        if start != cursor:
            errors.add("non_contiguous")
        cursor = end + 1
        # Intersect with the text only for diagnostics. Never score a repaired span.
        positions = set(range(max(start, 1), min(n, end) + 1))
        if positions & covered:
            errors.add("overlap")
        covered.update(positions)
        (explicit if label == "unassigned" else assigned).update(positions)
        counts[LABELS[label]] += len(positions)
    if len(covered) != n:
        errors.add("gap")
    if cursor != n + 1:
        errors.add("last_index")
    return dict(errors=sorted(errors), words=n, assigned=len(assigned),
                unassigned=len(explicit), missing=n-len(covered),
                counts=None if errors else dict(counts))


def validated_counts(spans, text):
    audit = inspect_spans(spans, len(text.split()))
    if audit["errors"]:
        raise ValueError(", ".join(audit["errors"]))
    return Counter({k: v for k, v in audit["counts"].items() if k != "unassigned"})


def strict_object(**fields):
    return {"type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False}


def request(unit, config, template):
    config = config.for_unit(unit)
    words, _ = unit.indexed_words()
    if not words or not unit.act or not unit.article or config.context_chars < 0:
        raise ValueError("Invalid unit or configuration")
    indexed = " ".join(f"({i}){word}" for i, word in enumerate(words, 1))
    kind = "fragment" if unit.fragment else "article"
    fields = {
        "DOCUMENT_NAME": unit.act,
        "DOCUMENT_CONTEXT": unit.context[:config.context_chars] or "(unavailable)",
        "CHUNK_TEXT": f"[{kind} {unit.id}] N={len(words)}\n{indexed}",
        "EXPECTED_UNITS": json.dumps({unit.id: {"article_id": unit.article, "comma_id": None}}),
    }
    if set(re.findall(r"{{(\w+)}}", template)) != set(fields):
        raise ValueError("Unexpected prompt placeholders")
    prompt = re.sub(r"{{(\w+)}}", lambda m: fields[m[1]], template)
    if unit.retry:
        prompt += (f"\nCheck the entire indexed target again. Return a complete partition of "
                   f"words 1 through {len(words)}. Never emit empty spans or repeat indices. "
                   f"The final end must equal {len(words)}. Use concise reasons.\n")
    string = {"type": "string"}
    integer = {"type": "integer"}
    item = strict_object(start=integer, end=integer, reason=string,
                         label={"type": "string", "enum": list(LABELS)})
    entry = strict_object(article_id=string, comma_id={"type": "null"},
                          provisions={"type": "array", "items": item})
    schema = strict_object(document_name=string, classifications=strict_object(**{unit.id: entry}))
    return dict(model=config.model, temperature=config.temperature,
                max_completion_tokens=config.max_completion_tokens,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_schema", "json_schema": {
                    "name": "legal_provisions", "strict": True, "schema": schema}})


def unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def normalize_partition(spans, n, structural):
    """Conserve observed labels. Only source-confirmed structural gaps can be filled."""
    audit = inspect_spans(spans, n)
    if set(audit["errors"]) - {"gap", "non_contiguous", "last_index", "inverted", "overlap"}:
        raise ValueError(", ".join(audit["errors"]))
    owners = [None] * n
    for span in spans:
        left, right = span["start"], span["end"]
        if left > right:
            if left != right + 1 or span["label"] != "unassigned" or not 1 <= right <= n:
                raise ValueError("Ambiguous inverted span")
            continue
        for i in range(left-1, right):
            if owners[i] is None:
                owners[i] = span
            elif owners[i]["label"] != span["label"]:
                raise ValueError("Conflicting labels")
    for i, reason in structural.items():
        if not 1 <= i <= n:
            raise ValueError("Invalid structural position")
        owners[i-1] = dict(label="unassigned", reason=reason)
    result = []
    previous = None
    for i, owner in enumerate(owners, 1):
        if owner is None:
            raise ValueError("Uncovered substantive text")
        if owner is previous:
            result[-1]["end"] = i
        else:
            result.append(dict(owner, start=i, end=i))
        previous = owner
    return result


def parse_response(unit, raw, finish_reason, refusal=None, *, structural=None):
    if finish_reason != "stop" or refusal:
        raise ValueError("refusal" if refusal else f"finish_reason={finish_reason}")
    if not isinstance(raw, str):
        raise ValueError("missing content")
    obj = json.loads(raw, object_pairs_hook=unique_keys)
    if (not isinstance(obj, dict) or set(obj) != {"document_name", "classifications"}
            or obj["document_name"] != unit.act):
        raise ValueError("wrong document or response fields")
    units = obj["classifications"]
    if not isinstance(units, dict) or set(units) != {unit.id}:
        raise ValueError("wrong unit")
    entry = units[unit.id]
    if (not isinstance(entry, dict) or set(entry) != {"article_id", "comma_id", "provisions"}
            or entry["article_id"] != unit.article or entry["comma_id"] is not None):
        raise ValueError("wrong article, paragraph or fields")
    spans = entry["provisions"]
    if structural is not None:
        _, positions = unit.indexed_words()
        indexed = {i: structural[p] for i, p in enumerate(positions, 1) if p in structural}
        if len(indexed) != len(structural):
            raise ValueError("Structural marker outside the indexed text")
        spans = normalize_partition(spans, len(positions), indexed)
    if unit.notices:
        words, positions = unit.indexed_words()
        validated_counts(spans, " ".join(words))
        # Map valid runs back to source coordinates without assigning a notice
        # the label of an adjacent provision.
        restored = [dict(start=i, end=j, label="unassigned", reason=reason)
                    for i, j, reason in unit.notices]
        for span in spans:
            indices = positions[span["start"]-1:span["end"]]
            start = previous = indices[0]
            for index in indices[1:]:
                if index != previous + 1:
                    restored.append(dict(span, start=start, end=previous))
                    start = index
                previous = index
            restored.append(dict(span, start=start, end=previous))
        spans = sorted(restored, key=lambda s: s["start"])
    validated_counts(spans, unit.text)
    return spans


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def prompt_text():
    return (ROOT / "prompts/classification.txt").read_text(encoding="utf-8")


def resolve_response(unit, config, template, cache, spans, audit, structural, *, use_retry=True):
    """Derive a scored view without modifying the original response or its validation status."""
    audit["resolution"] = audit.get("status", "missing")
    if spans is not None and not structural:
        return spans
    if audit.get("status") not in ("valid", "invalid") or "raw" not in audit:
        return spans
    try:
        result = parse_response(unit, audit["raw"], audit["finish_reason"],
                                audit.get("refusal"), structural=structural)
    except ValueError as exc:
        if spans is not None:
            raise
        audit["diagnostic"] = str(exc)
    else:
        audit["resolution"] = "structural" if spans is None else "valid_with_markers"
        return result
    if not use_retry or audit.get("refusal") or audit.get("finish_reason") not in ("stop", "length"):
        return None
    retry = replace(unit, retry=True)
    second = {}
    second_spans = checkpoint(retry, config, template, cache, audit=second)
    if not second:
        audit["resolution"] = "needs_retry"
        return None
    if second.get("status") == "api_error":
        raise ValueError(f"Recovery API error for {unit.id}")
    result = resolve_response(retry, config, template, cache, second_spans, second, structural,
                              use_retry=False)
    audit["resolution"] = "retry_" + second["resolution"]
    if result is None:
        audit["error"] = second.get("error", "Invalid recovery response")
    return result


def checkpoint(unit, config, template, cache, *, client=None, max_attempts=1, audit=None):
    """Read verified records by default. Persist every attempt before retrying."""
    config = config.for_unit(unit)
    payload = request(unit, config, template)
    identity = dict(unit_id=unit.cache_id, text_sha256=hashlib.sha256(unit.text.encode()).hexdigest(), prompt_sha256=hashlib.sha256(template.encode()).hexdigest(),
                    config=asdict(config), request_sha256=digest(payload))
    if unit.notices:
        identity["source_notices"] = [list(n) for n in unit.notices]
    folder = Path(cache) / digest(identity)
    attempts = sorted(folder.glob("*.json"))
    for path in attempts:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["identity"] != identity:
            raise ValueError("Checkpoint identity conflict")
        if audit is not None:
            audit.update(record)
        if record["status"] == "valid":
            return parse_response(unit, record["raw"], record["finish_reason"], record["refusal"])
    if client is None:
        return None
    folder.mkdir(parents=True, exist_ok=True)
    for attempt in range(len(attempts), max_attempts):
        record = dict(identity=identity, status="invalid", attempt=attempt+1)
        try:
            response = client.chat.completions.create(**payload)
        except Exception as exc:
            # Do not log request headers, credentials, or error bodies.
            record.update(status="api_error", error=type(exc).__name__,
                          http_status=getattr(exc, "status_code", None))
            code = getattr(exc, "code", None)
            if code in ("insufficient_quota", "rate_limit_exceeded", "slow_down",
                        "billing_hard_limit_reached", "organization_spend_limit_exceeded",
                        "project_spend_limit_exceeded", "api_key_spend_limit_exceeded",
                        "balance_depleted"):
                record["api_code"] = code
        else:
            choice = response.choices[0] if response.choices else None
            record.update(model=response.model, fingerprint=getattr(response, "system_fingerprint", None),
                          usage=response.usage.model_dump() if response.usage else None,
                          raw=choice.message.content if choice else None,
                          refusal=getattr(choice.message, "refusal", None) if choice else None,
                          finish_reason=choice.finish_reason if choice else None)
            try:
                spans = parse_response(unit, record["raw"], record["finish_reason"], record["refusal"])
            except ValueError as exc:
                record["error"] = str(exc)
            else:
                record.update(status="valid", coverage=inspect_spans(spans, len(unit.text.split())))
        tmp = folder / (uuid4().hex + ".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        tmp.replace(tmp.with_suffix(".json"))
        if audit is not None:
            audit.update(record)
        if record["status"] == "api_error":
            message = (f"{unit.id}: {record['error']} (HTTP {record['http_status']}, "
                       f"code {record.get('api_code', 'unknown')}). Attempt saved. Run stopped.")
            print(message, flush=True)
            raise RuntimeError(message)
        if record["status"] == "valid":
            return spans
        if record.get("refusal") or record.get("finish_reason") == "content_filter":
            break
        if attempt + 1 < max_attempts:
            time.sleep(2 ** attempt)
    return None

CACHE = ROOT / "data/classifications"


def prepare_validation():
    """Generate an ignored compatibility prompt for the validation notebook."""
    source = ROOT / "prompts/classification.txt"
    alias = ROOT / "notebooks/prompt.txt"
    canonical = source.read_bytes()
    if alias.exists():
        existing = alias.read_bytes()
        if existing == canonical:
            return
        # Older Windows checkouts may have converted only the alias to CRLF.
        if existing.replace(b"\r\n", b"\n") != canonical.replace(b"\r\n", b"\n"):
            raise ValueError("Stale validation prompt. Preserve local changes before regenerating.")
    alias.write_bytes(canonical)


def validated_units(units, cache, config, *, strict=False, progress=False):
    """Yield the effective response and audit without opening a network client."""
    from corpus import structural_positions
    from tqdm.auto import tqdm
    template = prompt_text()
    markers = {} if strict else structural_positions(units)
    for u in tqdm(units, desc="Validating responses", disable=not progress):
        audit = {}
        positions = markers.get(u.id, {})
        spans = checkpoint(u, config, template, cache, audit=audit)
        if not strict:
            spans = resolve_response(u, config, template, cache, spans, audit, positions)
        row = dict(unit=u.id, original_status=audit.get("status"),
                   resolution=audit.get("resolution", audit.get("status")),
                   structural_positions=sorted(positions))
        yield u, spans, row, audit.get("error")


def recovery_plan(units, cache, config):
    """Select unresolved requests for a separate, explicitly enabled retry."""
    pending = []
    for u, _, row, _ in validated_units(units, cache, config):
        if row["original_status"] not in ("valid", "invalid"):
            raise ValueError(f"Missing original response or API error: {u.id}")
        if row["resolution"] == "needs_retry":
            pending.append(replace(u, retry=True))
    return pending


def infer(*, domain, cache, limit, ceiling, config=Config(), recovery=False):
    """Run a bounded inference session in a separate writable cache."""
    from corpus import PROC, FDI, inference_units, targets
    from rebuild_offline import verify_inputs
    if domain not in (PROC, FDI):
        raise ValueError("Select exactly one study corpus")
    verify_inputs(domain)
    units = inference_units(targets(domain))
    if recovery:
        units = recovery_plan(units, cache, config)
        if not units:
            return
    return infer_units(units, limit=limit, max_attempts=1, cache=cache,
                       ceiling=ceiling, config=config)


INPUT_RATE, OUTPUT_RATE = 0.40, 1.60  # Estimated USD per million tokens.


def estimated_cost(record):
    """Standard USD charges without assuming a cached input discount."""
    usage = record.get("usage")
    if not usage:
        raise RuntimeError("Unknown token usage. Check billing before continuing.")
    return (usage["prompt_tokens"] * INPUT_RATE + usage["completion_tokens"] * OUTPUT_RATE) / 1e6


def infer_units(units, *, limit, max_attempts, cache, ceiling, config=Config()):
    """Classify a prepared sequence of Unit objects without loading study data."""
    from dotenv import dotenv_values
    from openai import OpenAI
    import os
    units = list(units)
    if not units or len({u.cache_id for u in units}) != len(units):
        raise ValueError("Empty or duplicate unit inventory")
    if limit <= 0 or max_attempts != 1 or not 0 < ceiling < float("inf"):
        raise ValueError("Use a positive call limit, one attempt and a finite positive spending ceiling")
    template = prompt_text()
    if Path(cache).resolve().is_relative_to(CACHE.resolve()):
        raise ValueError("Use a separate cache for live inference")
    cache = Path(cache)
    key = dotenv_values(ROOT / ".env", encoding="utf-8-sig", interpolate=False).get("OPENAI_API_KEY")
    client = OpenAI(api_key=key or os.getenv("OPENAI_API_KEY"), max_retries=0, timeout=180)
    cache.mkdir(parents=True, exist_ok=True)
    lock = cache / "inference.lock"
    with lock.open("x") as handle:
        handle.write("Check usage and interrupted requests before clearing a stale lock.")
    try:
        run_once(client, units, limit, config, template, cache, ceiling)
    finally:
        lock.unlink()


def pending_path(cache, unit_id):
    return cache / ("pending-" + hashlib.sha256(unit_id.encode()).hexdigest())


def archive_rejection(cache, unit_id):
    """Reopen one explicitly approved HTTP 429 rejection without losing its audit trail."""
    lock = cache / "inference.lock"
    with lock.open("x"):
        pass
    try:
        matches = []
        for path in cache.glob("*/*.json"):
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["identity"]["unit_id"] == unit_id:
                matches.append((path, record))
        if len(matches) != 1:
            raise ValueError("Expected exactly one request for this unit")
        path, record = matches[0]
        if (record["status"] != "api_error" or record.get("http_status") != 429
                or record.get("usage") is not None or "raw" in record):
            raise ValueError("Only a rejected request without usage or output can be reopened")
        marker = pending_path(cache, unit_id)
        if not marker.is_file():
            raise ValueError("Missing request marker")
        archive = cache / "rejections" / path.stem
        archive.mkdir(parents=True, exist_ok=False)
        path.rename(archive / (path.name + ".archived"))
        marker.rename(archive / marker.name)
    finally:
        lock.unlink()


def run_once(client, units, limit, config, template, cache, ceiling):
    unresolved = set(cache.glob("pending-*"))
    spent = 0.0
    known = set()
    for path in cache.glob("*/*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        known.add(record["identity"]["unit_id"])
        if record["status"] == "api_error" and record.get("http_status") == 429:
            # A recorded rejection resolves only this marker. Keep the failed
            # checkpoint so that the one-attempt policy still skips this unit.
            unresolved.discard(pending_path(cache, record["identity"]["unit_id"]))
        elif record["status"] != "api_error":
            spent += estimated_cost(record)
    if unresolved:
        raise RuntimeError("Interrupted request. Review usage and pending markers before resuming.")
    from tqdm.auto import tqdm
    for u in tqdm(units, desc="Functional classification"):
        audit = {}
        checkpoint(u, config, template, cache, audit=audit)
        if audit:
            if u.id == LONG_ARTICLE:
                print(u.id, "cached", audit["status"], audit.get("finish_reason"), flush=True)
            if audit["status"] == "api_error":
                print(u.id, "previous API error, skipped", audit.get("http_status"), flush=True)
            continue
        if u.cache_id in known:
            raise RuntimeError(f"Different configuration for previously attempted unit {u.id}")
        if limit <= 0:
            break
        # Reserve a conservative input allowance plus the maximum output.
        size = len(json.dumps(request(u, config, template)).encode("utf-8"))
        reserve = ((size + 8192) * INPUT_RATE + config.for_unit(u).max_completion_tokens * OUTPUT_RATE) / 1e6
        if spent + reserve > ceiling:
            print("Local budget guard stopped the run before", u.id)
            break
        pending = pending_path(cache, u.cache_id)
        with pending.open("x") as marker:
            marker.write("Check the provider usage log before resuming.")
        result = checkpoint(u, config, template, cache, client=client, max_attempts=1, audit=audit)
        spent += estimated_cost(audit)
        pending.unlink()
        limit -= 1
        print(u.id, "valid" if result else "failed", f"estimated cumulative USD {spent:.4f}", flush=True)
        if u.fragment:
            print("Finish:", audit.get("finish_reason"), "Spans:", len(result or []),
                  "Coverage:", audit.get("coverage"), "Error:", audit.get("error"),
                  "Usage:", audit.get("usage"), "Estimated USD:", round(estimated_cost(audit), 4))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-validation", action="store_true", required=True)
    parser.parse_args()
    prepare_validation()
