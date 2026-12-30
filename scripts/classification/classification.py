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

from scripts import ROOT
from scripts.utilities.archive_io import open_archive, path_ref, relative_name, ZipPath
LONG_ARTICLE = "l_145_2018__art1"
OUTPUT_OVERRIDES = {LONG_ARTICLE: 32768}
LABELS = {f"level_{n}": f"L{n}" for n in range(1, 5)}
LABELS["unassigned"] = "unassigned"
UNASSIGNED_REASONS = {"MULTIPLE_FUNCTIONS", "INSUFFICIENT_CONTEXT",
                      "UNDETERMINED_FUNCTION", "NO_SUBSTANTIVE_CONTENT"}


@dataclass(frozen=True)
class Unit:
    act: str
    article: str
    text: str
    context: str
    fragment: str = ""
    notices: tuple = ()
    retry: bool = False
    retry_feedback: bool = False
    retry_feedback_v2: bool = False
    retry_indices_v2: bool = False
    reason_review_source: str = ""

    @property
    def id(self):
        return f"{self.act}__{self.article}{self.fragment}"

    @property
    def cache_id(self):
        return (self.id + ("__without_notices" if self.notices else "")
                + ("__recovery_v1" if self.retry else "")
                + ("__reason_format_v1" if self.retry_feedback else "")
                + ("__reason_format_v2" if self.retry_feedback_v2 else "")
                + ("__index_feedback_v2" if self.retry_indices_v2 else "")
                + ("__reason_review_v1_" + hashlib.sha256(self.reason_review_source.encode()).hexdigest()
                   if self.reason_review_source else ""))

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


@dataclass(frozen=True)
class LocalConfig(Config):
    model: str = "unsloth/Qwen4-35B-A3B-GGUF"
    max_completion_tokens: int = 8000
    quantization: str = "UD-Q4_K_S"
    context_tokens: int = 100000
    enable_thinking: bool = False
    revision: str = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"

    def for_unit(self, unit):
        return self


@dataclass(frozen=True)
class LunaConfig(Config):
    model: str = "gpt-6-luna"
    reasoning_effort: str = "none"
    service_tier: str = "default"
    store: bool = False

    def for_unit(self, unit):
        return self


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
    if unit.retry_feedback:
        prompt += ("\nThe previous response failed validation because an unassigned reason did not "
                   "start with an allowed reason code followed by a colon and an explanation. "
                   "Reassess the complete target. For every unassigned span, follow the four "
                   "reason-code rules above exactly. Do not change labels solely to satisfy the format.\n")
    if unit.retry_feedback_v2:
        prompt += ("\nPrevious attempts failed the unassigned-reason format check. "
                   "Classify the target under the same decision rules. For EVERY span labelled "
                   "unassigned, begin its reason with exactly one allowed code followed by a colon: "
                   "MULTIPLE_FUNCTIONS, INSUFFICIENT_CONTEXT, UNDETERMINED_FUNCTION, or "
                   "NO_SUBSTANTIVE_CONTENT. After the colon, explain the reason in words. "
                   "For MULTIPLE_FUNCTIONS name at least two candidate levels. "
                   "Check EVERY unassigned reason before returning; do not replace explanations "
                   "with the word unassigned. Never change a functional label just to satisfy the format.\n")
    if unit.retry_indices_v2:
        prompt += ("\nPrevious attempts failed the index or coverage validation. Reclassify the "
                   "complete target using the same decision rules. Check that every index from 1 "
                   "through the supplied N appears exactly once, all spans are ordered and contiguous, "
                   "and no span is inverted or outside the target. Preserve all required fields.\n")
    string = {"type": "string"}
    integer = {"type": "integer"}
    item = strict_object(start=integer, end=integer, reason=string,
                         label={"type": "string", "enum": list(LABELS)})
    entry = strict_object(article_id=string, comma_id={"type": "null"},
                          provisions={"type": "array", "items": item})
    schema = strict_object(document_name=string, classifications=strict_object(**{unit.id: entry}))
    schema_name = "legal_provisions"
    if unit.reason_review_source:
        issues = reason_review_issues(unit)
        prompt += ("\nA previous classification marked the following spans unassigned but did not "
                   "provide valid reason codes and explanations: " + json.dumps(issues, ensure_ascii=False) +
                   "\nReview ONLY these spans using the indexed target, context and taxonomy above. "
                   "For each exact start and end, return one decision: one of the four unassigned "
                   "reason codes if justified, or RECLASSIFY if an unassigned label cannot be justified. "
                   "Explain each decision; for MULTIPLE_FUNCTIONS name at least two candidate levels. "
                   "Do not assume the previous label is correct. Return the review schema only.\n")
        review_item = strict_object(start=integer, end=integer,
                                    decision={"type": "string", "enum": sorted(UNASSIGNED_REASONS | {"RECLASSIFY"})},
                                    explanation=string)
        schema = strict_object(unit_id=string, reviews={"type": "array", "items": review_item})
        schema_name = "unassigned_reason_review"
    payload = dict(model=config.model, temperature=config.temperature,
                max_completion_tokens=config.max_completion_tokens,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_schema", "json_schema": {
                    "name": schema_name, "strict": True, "schema": schema}})
    if isinstance(config, LocalConfig):
        payload["extra_body"] = {"enable_thinking": config.enable_thinking, "enable_tools": False,
                                 "context_overflow": "error"}
    elif isinstance(config, LunaConfig):
        payload.update(reasoning_effort=config.reasoning_effort, service_tier=config.service_tier,
                       store=config.store)
    return payload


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


def validate_unassigned_reasons(spans):
    """Validate the new prompt's reason codes without interpreting legacy records."""
    for span in spans:
        if span.get("label") != "unassigned":
            continue
        reason = span.get("reason", "")
        match = re.fullmatch(r"([A-Z_]+):\s*(\S.*)", reason) if isinstance(reason, str) else None
        if not match or match[1] not in UNASSIGNED_REASONS:
            raise ValueError("Invalid unassigned reason code or missing explanation")
        if match[1] == "MULTIPLE_FUNCTIONS":
            levels = set(re.findall(r"\bL[1-4]\b", match[2], re.IGNORECASE))
            if len({level.upper() for level in levels}) < 2:
                raise ValueError("MULTIPLE_FUNCTIONS requires at least two candidate levels")


def reason_review_issues(unit):
    """Find only unassigned spans with invalid coded reasons in a complete response."""
    if not unit.reason_review_source:
        raise ValueError("Missing source response for reason review")
    base = replace(unit, reason_review_source="")
    parse_response(base, unit.reason_review_source, "stop", reason_codes=False)
    original = json.loads(unit.reason_review_source, object_pairs_hook=unique_keys)
    spans = original["classifications"][unit.id]["provisions"]
    issues = []
    for span in spans:
        if span["label"] != "unassigned":
            continue
        try:
            validate_unassigned_reasons([span])
        except ValueError:
            issues.append(dict(start=span["start"], end=span["end"], prior_reason=span["reason"]))
    if not issues:
        raise ValueError("Source response has no invalid unassigned reasons")
    return issues


def parse_reason_review(unit, raw, *, structural=None):
    """Apply model-provided reason reviews in memory, preserving all original labels and indices."""
    issues = reason_review_issues(unit)
    expected = {(item["start"], item["end"]) for item in issues}
    obj = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(obj, dict) or set(obj) != {"unit_id", "reviews"} or obj["unit_id"] != unit.id:
        raise ValueError("Invalid reason review unit or fields")
    if not isinstance(obj["reviews"], list):
        raise ValueError("Invalid reason reviews")
    reviewed = {}
    for item in obj["reviews"]:
        if not isinstance(item, dict) or set(item) != {"start", "end", "decision", "explanation"}:
            raise ValueError("Invalid reason review fields")
        if type(item["start"]) is not int or type(item["end"]) is not int:
            raise ValueError("Invalid reason review indices")
        key = item["start"], item["end"]
        if key not in expected or key in reviewed:
            raise ValueError("Unexpected or duplicate reason review span")
        decision, explanation = item["decision"], item["explanation"]
        if decision == "RECLASSIFY":
            raise ValueError("Reason review requires reclassification")
        if not isinstance(decision, str) or decision not in UNASSIGNED_REASONS or not isinstance(explanation, str) or not explanation.strip():
            raise ValueError("Invalid reason review decision or explanation")
        reason = decision + ": " + explanation.strip()
        validate_unassigned_reasons([dict(label="unassigned", reason=reason)])
        reviewed[key] = reason
    if set(reviewed) != expected:
        raise ValueError("Missing reason review spans")
    original = json.loads(unit.reason_review_source, object_pairs_hook=unique_keys)
    for span in original["classifications"][unit.id]["provisions"]:
        key = span["start"], span["end"]
        if key in reviewed:
            span["reason"] = reviewed[key]
    base = replace(unit, reason_review_source="")
    return parse_response(base, json.dumps(original, ensure_ascii=False), "stop", structural=structural,
                          reason_codes=True)


def parse_response(unit, raw, finish_reason, refusal=None, *, structural=None, reason_codes=False):
    if finish_reason != "stop" or refusal:
        raise ValueError("refusal" if refusal else f"finish_reason={finish_reason}")
    if not isinstance(raw, str):
        raise ValueError("missing content")
    if unit.reason_review_source:
        return parse_reason_review(unit, raw, structural=structural)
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
    if reason_codes:
        if not isinstance(spans, list) or not all(isinstance(s, dict) for s in spans):
            raise ValueError("Invalid provisions")
        validate_unassigned_reasons(spans)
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


def prompt_text(version="current"):
    names = {"current": "classification.txt", "gpt41mini_v1": "classification_gpt41mini_v1.txt"}
    if version not in names:
        raise ValueError("Unknown prompt version")
    return (ROOT / "prompts" / names[version]).read_text(encoding="utf-8")


def coded_template(template):
    codes = set(re.findall(r'"([A-Z_]+):"', template))
    if codes and codes != UNASSIGNED_REASONS:
        raise ValueError("Prompt unassigned reason codes do not match the validator")
    return bool(codes)


def resolve_response(unit, config, template, cache, spans, audit, structural, *, use_retry=True):
    """Derive a scored view without modifying the original response or its validation status."""
    audit["resolution"] = audit.get("status", "missing")
    if spans is not None and not structural:
        return spans
    if audit.get("status") not in ("valid", "invalid") or "raw" not in audit:
        return spans
    try:
        result = parse_response(unit, audit["raw"], audit["finish_reason"],
                                audit.get("refusal"), structural=structural,
                                reason_codes=coded_template(template))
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
    variants = [(retry, "retry_")]
    if coded_template(template):
        variants.append((replace(retry, retry_feedback=True), "reason_retry_"))
    found = False
    for candidate, prefix in variants:
        second = {}
        second_spans = checkpoint(candidate, config, template, cache, audit=second)
        if not second:
            continue
        found = True
        if second.get("status") == "api_error":
            raise ValueError(f"Recovery API error for {unit.id}")
        result = resolve_response(candidate, config, template, cache, second_spans, second, structural,
                                  use_retry=False)
        audit["resolution"] = prefix + second["resolution"]
        if result is not None:
            return result
        audit["error"] = second.get("error", "Invalid recovery response")
    if not found:
        audit["resolution"] = "needs_retry"
    return None


def retryable_local_error(record):
    """Only transient transport failures and transient HTTP responses can be retried."""
    return (record.get("status") == "api_error" and
            record.get("api_code") not in ("insufficient_quota", "billing_hard_limit_reached",
                                           "organization_spend_limit_exceeded", "project_spend_limit_exceeded",
                                           "api_key_spend_limit_exceeded", "balance_depleted") and
            (record.get("http_status") in (408, 429, 500, 502, 503, 504) or
             (record.get("http_status") is None and record.get("error") in
              ("APIConnectionError", "APITimeoutError", "ConnectError", "TimeoutError"))))


class RequestBlocked(RuntimeError):
    """The request was stopped locally before any inference was sent."""


def checkpoint(unit, config, template, cache, *, client=None, max_attempts=1, audit=None,
               metadata=None, retry_api_errors=False):
    """Read verified records by default. Persist every attempt before retrying."""
    config = config.for_unit(unit)
    payload = request(unit, config, template)
    identity = dict(unit_id=unit.cache_id, text_sha256=hashlib.sha256(unit.text.encode()).hexdigest(), prompt_sha256=hashlib.sha256(template.encode()).hexdigest(),
                    config=asdict(config), request_sha256=digest(payload))
    if unit.notices:
        identity["source_notices"] = [list(n) for n in unit.notices]
    folder = path_ref(cache) / digest(identity)
    if isinstance(folder, ZipPath) and client is not None:
        raise ValueError("Archived checkpoints are read-only")
    attempts = sorted((folder.glob("*.json") if folder.is_dir() else ()),
                      key=lambda p: (json.loads(p.read_text(encoding="utf-8")).get("attempt", 0), p.name))
    for path in attempts:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["identity"] != identity:
            raise ValueError("Checkpoint identity conflict")
        if audit is not None:
            audit.update(record)
        if record["status"] == "valid":
            return parse_response(unit, record["raw"], record["finish_reason"], record["refusal"],
                                  reason_codes=coded_template(template))
    if client is None:
        return None
    folder.mkdir(parents=True, exist_ok=True)
    for attempt in range(len(attempts), max_attempts):
        record = dict(identity=identity, status="invalid", attempt=attempt+1)
        if metadata is not None:
            record["preflight"] = metadata
        started = time.monotonic()
        try:
            response = client.chat.completions.create(**payload)
        except RequestBlocked:
            raise
        except Exception as exc:
            # Do not log request headers, credentials, or error bodies.
            record.update(status="api_error", error=type(exc).__name__,
                          http_status=getattr(exc, "status_code", None))
            code = getattr(exc, "code", None)
            body = getattr(exc, "body", None)
            if not code and isinstance(body, dict):
                details = body.get("error")
                if isinstance(details, dict):
                    code = details.get("code") or details.get("type")
            if isinstance(code, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", code):
                record["api_code"] = code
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
                spans = parse_response(unit, record["raw"], record["finish_reason"], record["refusal"],
                                       reason_codes=coded_template(template))
            except ValueError as exc:
                record["error"] = str(exc)
            else:
                record.update(status="valid", coverage=inspect_spans(spans, len(unit.text.split())))
        record["elapsed_seconds"] = time.monotonic() - started
        tmp = folder / (uuid4().hex + ".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        tmp.replace(tmp.with_suffix(".json"))
        if audit is not None:
            audit.update(record)
        if record["status"] == "api_error":
            if retry_api_errors and retryable_local_error(record) and attempt + 1 < max_attempts:
                time.sleep(2 ** attempt)
                continue
            message = (f"{unit.id}: {record['error']} (HTTP {record['http_status']}, "
                       f"code {record.get('api_code', 'unknown')}). Attempt saved. Run stopped.")
            print(message, flush=True)
            raise RuntimeError(message)
        if record["status"] == "valid":
            return spans
        if retry_api_errors:
            break
        if record.get("refusal") or record.get("finish_reason") == "content_filter":
            break
        if attempt + 1 < max_attempts:
            time.sleep(2 ** attempt)
    return None


CACHE = ROOT / "data/archives/historical"


def freeze_plan(path, plan, *, require_existing, mismatch):
    """Verify a frozen plan or save it when preparing a new run."""
    content = json.dumps(plan, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(mismatch)
    elif require_existing:
        raise FileNotFoundError(path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def recovery_error_kind(error):
    """Use explicit validation errors, never the model's assigned labels, to select recovery."""
    if error in ("Invalid unassigned reason code or missing explanation",
                 "MULTIPLE_FUNCTIONS requires at least two candidate levels"):
        return "unassigned_reason"
    index_errors = {"empty", "fields", "index_type", "inverted", "out_of_bounds",
                    "non_contiguous", "overlap", "gap", "last_index"}
    parts = {p.strip() for p in (error or "").split(",") if p.strip()}
    if parts and parts <= index_errors:
        return "partition"
    return None


def recovery_candidate(unit, kind):
    if kind == "unassigned_reason":
        return replace(unit, retry=True, retry_feedback_v2=True)
    if kind == "partition":
        return replace(unit, retry=True, retry_indices_v2=True)
    raise ValueError("Unsupported recovery error kind")


def initial_recovery_candidate(unit, error, *, reason_feedback):
    coded_error = error == "Invalid unassigned reason code or missing explanation"
    return replace(unit, retry=True, retry_feedback=reason_feedback and coded_error)


def recovery_experiment_paths(domain, unit, *, work=None):
    """Locate a matching experimental attempt; absence is normal for most units."""
    article = f"{unit.act}__{unit.article}"
    root = (work or ROOT / "work") / "phase0f2-qwen-recovery-test" / digest([domain, article])[:16]
    return root / "checkpoints", root / "reason-review-v1" / "checkpoints"


def experimental_recovery_records(domain, unit, kind, config, template, *, work=None):
    """Read exact matching experimental responses without writing or starting inference."""
    attempt = recovery_candidate(unit, kind)
    trial_cache, review_cache = recovery_experiment_paths(domain, unit, work=work)
    attempt_audit = {}
    checkpoint(attempt, config, template, trial_cache, audit=attempt_audit)
    review_unit, review_audit = None, {}
    if (kind == "unassigned_reason" and attempt_audit.get("status") == "invalid"
            and attempt_audit.get("error") in ("Invalid unassigned reason code or missing explanation",
                                                "MULTIPLE_FUNCTIONS requires at least two candidate levels")
            and attempt_audit.get("raw")):
        candidate = replace(unit, reason_review_source=attempt_audit["raw"])
        try:
            reason_review_issues(candidate)
        except ValueError:
            pass
        else:
            review_unit = candidate
            checkpoint(review_unit, config, template, review_cache, audit=review_audit)
    return attempt, attempt_audit, review_unit, review_audit


def build_corpus_recovery_plan(domain, units, source, config, *, work=None,
                               version="qwen-corpus-recovery-v2"):
    """Select recovery tasks from archived responses without inference."""
    template = prompt_text()
    candidates, unsupported = [], []
    for unit, spans, row, error in validated_units(units, source, config, prompt_version="current"):
        if spans is not None:
            continue
        kind = recovery_error_kind(error)
        item = dict(unit_id=unit.id, article_id=f"{unit.act}__{unit.article}",
                    baseline_resolution=row.get("resolution"), baseline_error=error,
                    text_sha256=hashlib.sha256(unit.text.encode()).hexdigest())
        if not kind:
            unsupported.append(item)
            continue
        attempt = recovery_candidate(unit, kind)
        _, trial, _, trial_review = experimental_recovery_records(domain, unit, kind, config, template, work=work)
        item.update(kind=kind, attempt_cache_id=attempt.cache_id,
                    request_sha256=digest(request(attempt, config, template)),
                    experimental_attempt_sha256=digest(trial) if trial else None,
                    experimental_review_sha256=digest(trial_review) if trial_review else None)
        candidates.append(item)
    candidates.sort(key=lambda r: r["unit_id"])
    unsupported.sort(key=lambda r: r["unit_id"])
    source_inventory = [(relative_name(p, source), hashlib.sha256(p.read_bytes()).hexdigest())
                        for p in sorted(source.glob("*/*.json"), key=str)]
    return dict(version=version, domain=domain, config=asdict(config),
                prompt_sha256=hashlib.sha256(template.encode()).hexdigest(),
                original_checkpoint_count=len(source_inventory),
                original_checkpoints_sha256=digest(source_inventory),
                policy="One v2 recovery per eligible unit; review invalid unassigned reasons only if the resulting partition is otherwise valid. Preserve refusals and unresolved failures. Reuse an exact matching experimental attempt before requesting a new one.",
                candidates=candidates, unsupported=unsupported)


def preflight_failed(cache, unit, config, template):
    """Check whether this exact request was already rejected for context size."""
    failures = path_ref(cache) / "preflight_failures.jsonl"
    if not failures.exists():
        return False
    expected = digest(request(unit, config, template))
    return any(event.get("unit_id") == unit.cache_id and event.get("request_sha256") == expected
               for event in (json.loads(line) for line in failures.read_text(encoding="utf-8").splitlines()))


def corpus_recovery_result(domain, unit, kind, config, template, folder, structural=None, *, work=None):
    """Resolve one v2 attempt and, when needed, one focused reason review."""
    attempt, trial, review_unit, trial_review = experimental_recovery_records(domain, unit, kind, config, template, work=work)
    cache = path_ref(folder) / "checkpoints"
    audit = trial
    origin = "experimental" if trial else "corpus_recovery"
    if not audit or retryable_local_error(audit):
        audit = {}
        origin = "corpus_recovery"
        checkpoint(attempt, config, template, cache, audit=audit)
    if not audit and preflight_failed(cache, attempt, config, template):
        return None, dict(state="unresolved", error="context_budget_exceeded", origin=origin)
    if retryable_local_error(audit) and audit.get("attempt", 0) >= 3:
        return None, dict(state="unresolved", error="transient_error_retry_limit", origin=origin)
    if not audit or retryable_local_error(audit):
        return None, dict(state="needs_attempt", unit=attempt, origin=origin)
    if audit.get("status") == "valid":
        try:
            spans = parse_response(attempt, audit["raw"], audit["finish_reason"], audit.get("refusal"),
                                   structural=structural, reason_codes=True)
        except ValueError as exc:
            return None, dict(state="unresolved", error=str(exc), origin=origin)
        return spans, dict(state="valid", stage="reclassification_v2", origin=origin,
                           record_sha256=digest(audit))
    if (kind != "unassigned_reason" or audit.get("status") != "invalid" or audit.get("refusal")
            or audit.get("finish_reason") != "stop" or not audit.get("raw")
            or audit.get("error") not in ("Invalid unassigned reason code or missing explanation",
                                           "MULTIPLE_FUNCTIONS requires at least two candidate levels")):
        return None, dict(state="unresolved", error=audit.get("error", "Invalid recovery response"), origin=origin)
    if review_unit is None:
        review_unit = replace(unit, reason_review_source=audit["raw"])
        try:
            reason_review_issues(review_unit)
        except ValueError as exc:
            return None, dict(state="unresolved", error=str(exc), origin=origin)
    review_audit = trial_review
    review_origin = "experimental" if trial_review else "corpus_recovery"
    if not review_audit or retryable_local_error(review_audit):
        review_audit = {}
        review_origin = "corpus_recovery"
        checkpoint(review_unit, config, template, cache, audit=review_audit)
    if not review_audit and preflight_failed(cache, review_unit, config, template):
        return None, dict(state="unresolved", error="context_budget_exceeded", origin=review_origin)
    if retryable_local_error(review_audit) and review_audit.get("attempt", 0) >= 3:
        return None, dict(state="unresolved", error="transient_error_retry_limit", origin=review_origin)
    if not review_audit or retryable_local_error(review_audit):
        return None, dict(state="needs_review", unit=review_unit, origin=review_origin)
    if review_audit.get("status") != "valid":
        return None, dict(state="unresolved", error=review_audit.get("error", "Invalid reason review"),
                          origin=review_origin)
    try:
        spans = parse_response(review_unit, review_audit["raw"], review_audit["finish_reason"],
                               review_audit.get("refusal"), structural=structural, reason_codes=True)
    except ValueError as exc:
        return None, dict(state="unresolved", error=str(exc), origin=review_origin)
    return spans, dict(state="valid", stage="reason_review_v1", origin=review_origin,
                       record_sha256=digest(review_audit), source_response_sha256=hashlib.sha256(audit["raw"].encode()).hexdigest())


def validated_units_with_corpus_recovery(domain, units, source, config, plan, folder, *, work=None):
    """Overlay only verified recovery attempts; retain all original checkpoints."""
    from scripts.acquisition.corpus import structural_positions
    units = list(units)
    markers = structural_positions(units)
    template = prompt_text()
    eligible = {r["unit_id"]: r["kind"] for r in plan["candidates"]}
    for unit, spans, row, error in validated_units(units, source, config, prompt_version="current"):
        detail = None
        if spans is None and unit.id in eligible:
            spans, detail = corpus_recovery_result(domain, unit, eligible[unit.id], config,
                                                    template, folder, structural=markers.get(unit.id, {}), work=work)
            if spans is not None:
                row = dict(row, resolution=detail["stage"], resolved_words=len(unit.text.split()),
                           unassigned_words=unit_unassigned_words(unit, spans, markers.get(unit.id, {}), template))
                error = None
            elif detail.get("error"):
                error = detail["error"]
        if detail:
            row["corpus_recovery"] = {k: v for k, v in detail.items() if k != "unit"}
        yield unit, spans, row, error


def corpus_recovery_summary(domain, resolved, plan):
    """Report article and word coverage without scoring partially resolved articles."""
    groups, rows = {}, []
    for unit, spans, row, error in resolved:
        article = f"{unit.act}__{unit.article}"
        metrics = inspect_spans(spans, len(unit.text.split()))
        entry = dict(**row, article_id=article, words=metrics["words"], assigned=metrics["assigned"],
                     unassigned=metrics["unassigned"], missing=metrics["missing"], error=error)
        rows.append(entry)
        groups.setdefault(article, []).append(entry)
    counts = Counter()
    for entries in groups.values():
        words = sum(e["words"] for e in entries)
        counts["source_words"] += words
        if any(not e["resolved_words"] for e in entries):
            counts["unresolved_articles"] += 1
            counts["unresolved_article_words"] += words
            continue
        assigned = sum(e["assigned"] for e in entries)
        counts["resolved_articles"] += 1
        counts["assigned_words"] += assigned
        counts["unassigned_words"] += sum(e["unassigned"] for e in entries)
        counts["evaluable_articles" if assigned else "fully_unassigned_articles"] += 1
    pending = sum((r.get("corpus_recovery") or {}).get("state") in ("needs_attempt", "needs_review") for r in rows)
    return dict(version="qwen-corpus-recovery-summary-v1", domain=domain, counts=dict(counts),
                units=len(rows), articles=len(groups), pending_recovery_units=pending,
                recovery_requests_complete=(pending == 0), unsupported_units=len(plan.get("unsupported", [])),
                diagnostics=unassigned_summary(rows), rows=rows)


def write_corpus_recovery_summary(domain, units, source, config, plan, folder, *, work=None):
    resolved = validated_units_with_corpus_recovery(domain, units, source, config, plan, folder, work=work)
    summary = corpus_recovery_summary(domain, resolved, plan)
    path = Path(folder) / "summary.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return summary, path


def unit_unassigned_words(unit, spans, positions, template):
    """Count unassigned words by source and reason in one validated unit."""
    counts = Counter()
    deterministic = set(positions)
    for start, end, _ in unit.notices:
        deterministic.update(range(start, end + 1))
    for span in spans or []:
        if span["label"] != "unassigned":
            continue
        code = span["reason"].split(":", 1)[0]
        for index in range(span["start"], span["end"] + 1):
            source = "deterministic" if index in deterministic else "llm"
            reason = "NO_SUBSTANTIVE_CONTENT" if source == "deterministic" else (
                code if coded_template(template) and code in UNASSIGNED_REASONS else "LEGACY_UNSPECIFIED")
            counts[(source, reason)] += 1
    return [dict(source=s, reason=r, words=n) for (s, r), n in sorted(counts.items())]


def validated_units(units, cache, config, *, strict=False, progress=False, prompt_version=None):
    """Yield the effective response and audit without opening a network client."""
    from scripts.acquisition.corpus import structural_positions
    from tqdm.auto import tqdm
    version = prompt_version or ("gpt41mini_v1" if cache is not None and not isinstance(cache, ZipPath) and Path(cache).resolve() == CACHE.resolve() else "current")
    if cache is not None:
        cache = open_archive(cache)
    template = prompt_text(version)
    markers = {} if strict else structural_positions(units)
    for u in tqdm(units, desc="Validating responses", disable=not progress):
        audit = {}
        positions = markers.get(u.id, {})
        spans = checkpoint(u, config, template, cache, audit=audit)
        if not strict:
            spans = resolve_response(u, config, template, cache, spans, audit, positions)
        row = dict(unit=u.id, original_status=audit.get("status"),
                   resolution=audit.get("resolution", audit.get("status")),
                   structural_positions=sorted(positions),
                   resolved_words=len(u.text.split()) if spans is not None else 0,
                   unassigned_words=unit_unassigned_words(u, spans, positions, template))
        yield u, spans, row, audit.get("error")


def unassigned_summary(rows):
    """Count resolved source words by provenance and reason; unresolved units are excluded."""
    rows = list(rows)
    total = sum(row["resolved_words"] for row in rows)
    counts = Counter({("llm", reason): 0 for reason in UNASSIGNED_REASONS | {"LEGACY_UNSPECIFIED"}})
    counts[("deterministic", "NO_SUBSTANTIVE_CONTENT")] = 0
    for row in rows:
        for item in row["unassigned_words"]:
            counts[item["source"], item["reason"]] += item["words"]
    return dict(resolved_words=total,
                unresolved_units=sum(not row["resolved_words"] for row in rows),
                counts=[dict(source=s, reason=r, words=n,
                             share_of_resolved_words=n / total if total else None)
                        for (s, r), n in sorted(counts.items())])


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
    from scripts.acquisition.corpus import PROC, FDI, inference_units, targets
    from scripts.utilities.rebuild_offline import verify_inputs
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
    if Path(cache).resolve().is_relative_to((ROOT / "data/archives").resolve()):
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
