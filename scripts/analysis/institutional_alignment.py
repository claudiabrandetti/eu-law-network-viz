"""Offline preparation and analysis for the Institutional Alignment study."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import fitz
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

from scripts import ROOT
from scripts.utilities.archive_io import open_archive
from scripts.classification.classification import Unit, request as classification_request, prompt_text
from scripts.classification.luna import CONFIG as LUNA_CONFIG
PROTOCOL_PATH = ROOT / "data/provenance/institutional_alignment/protocol.json"
SOURCE_DIR = ROOT / "data/snapshots/institutional_alignment/sources"
EXTRACT_DIR = ROOT / "data/snapshots/institutional_alignment/extracted"
OUTPUT_DIR = ROOT / "data/output/institutional_alignment"
MANIFEST_PATH = ROOT / "data/provenance/institutional_alignment/source_manifest.json"
L4_SELECTED = {
    "mifid_framework": {"art_22", "art_31", "art_54", "art_69", "art_70", "art_72", "art_80"},
    "mar_framework": {"art_30", "art_31"},
    "emir_framework": {"art_7b", "art_12", "art_23a", "art_23b", "art_25g", "art_25h", "art_25i", "art_25k",
                        "art_25m", "art_25q", "art_62", "art_63", "art_64", "art_66", "art_68", "art_73"},
}

LAW_DOCS = {"mifid_framework", "mifid_technical", "mar_framework", "mar_technical",
            "emir_framework", "emir_technical"}
ARTICLE = re.compile(r"(?m)^\s*Article\s+(\d+[a-z]?)\s*(.*?)\s*$", re.I)
ANNEX = re.compile(r"(?m)^\s*ANNEX\s+([IVXLCDM]+|\d+)\s*$")
GUIDELINE_NUMBER = re.compile(r"(?m)^\s*(\d{1,3})[.)]\s+(?=\S)")
L4_HEADING = re.compile(
    r"\b(supervis(?:ion|ory)|monitor(?:ing)?|inspection(?:s)?|investigation(?:s)?|compliance|"
    r"verification|sanction(?:s)?|penalt(?:y|ies)|corrective measure(?:s)?|enforcement)\b",
    re.I,
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_protocol() -> dict:
    return json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))


def source_url(doc: dict) -> str:
    if doc["id"] in LAW_DOCS:
        return f"http://publications.europa.eu/resource/celex/{doc['celex']}?language=eng"
    return doc["source_url"]


def fetch_sources(*, timeout=90, refresh=False) -> dict:
    """Fetch only the frozen official sources and save bytes plus extracted-text hashes."""
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    protocol = read_protocol()
    rows = []
    session = requests.Session()
    for doc in protocol["documents"]:
        path = SOURCE_DIR / f"{doc['id']}.{'xhtml' if doc['id'] in LAW_DOCS else 'pdf'}"
        url = source_url(doc)
        if refresh or not path.is_file() or path.stat().st_size == 0:
            response = session.get(url, headers={"Accept": "application/xhtml+xml" if doc["id"] in LAW_DOCS else "application/pdf",
                                                 "Accept-Language": "eng"}, timeout=timeout)
            response.raise_for_status()
            if not response.content:
                raise ValueError(f"Empty official source response for {doc['id']}")
            if doc["id"] in LAW_DOCS and "html" not in response.headers.get("content-type", "").lower():
                raise ValueError(f"Expected official XHTML for {doc['id']}, got {response.headers.get('content-type')}")
            if doc["id"] not in LAW_DOCS and "pdf" not in response.headers.get("content-type", "").lower():
                raise ValueError(f"Expected official PDF for {doc['id']}, got {response.headers.get('content-type')}")
            path.write_bytes(response.content)
            blob, retrieved_url, content_type = response.content, response.url, response.headers.get("content-type")
        else:
            blob, retrieved_url = path.read_bytes(), url
            content_type = "application/xhtml+xml" if doc["id"] in LAW_DOCS else "application/pdf"
        if doc["id"] in LAW_DOCS:
            text = html_text(path)
            units = article_units(text)
        else:
            text = pdf_text(path)
            units = guideline_units(text, doc["id"])
        extracted_path = EXTRACT_DIR / f"{doc['id']}.txt"
        extracted_path.write_text(text, encoding="utf-8", newline="\n")
        units_path = EXTRACT_DIR / f"{doc['id']}_units.json"
        units_path.write_text(json.dumps(units, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        rows.append({**doc, "retrieved_url": retrieved_url, "content_type": content_type,
                     "source_file": str(path.relative_to(ROOT)), "source_sha256": sha256(blob),
                     "extracted_file": str(extracted_path.relative_to(ROOT)),
                     "extracted_text_sha256": sha256(text.encode("utf-8")),
                     "units_file": str(units_path.relative_to(ROOT)), "unit_count": len(units),
                     "word_count": sum(u["word_count"] for u in units),
                     "structure": "article" if doc["id"] in LAW_DOCS else "guideline_paragraph"})
    manifest = {"protocol_id": protocol["protocol_id"], "retrieval_method": "Official EUR-Lex CELLAR / official ESMA PDF",
                "documents": rows}
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def html_text(path: Path) -> str:
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    for tag in soup(["script", "style", "nav"]):
        tag.decompose()
    body = soup.body or soup
    lines = [" ".join(line.split()) for line in body.get_text("\n").splitlines()]
    return "\n".join(line for line in lines if line).strip() + "\n"


def article_units(text: str) -> list[dict]:
    annexes = list(ANNEX.finditer(text))
    annex_start = annexes[0].start() if annexes else len(text)
    all_matches = [m for m in ARTICLE.finditer(text[:annex_start]) if not m.group(2).lstrip().startswith("(")]
    if not all_matches:
        raise ValueError("No official Article boundaries found in EUR-Lex source")
    # Consolidated texts contain amendment tables and cross-references that can
    # start a line with "Article". Preserve the first Article 1 onward and retain
    # only strictly increasing official article headings; repealed numbers may
    # create legitimate gaps in the sequence.
    first = next((i for i, m in enumerate(all_matches) if m.group(1) == "1"), None)
    matches, last_key = [], None
    for match in all_matches[first:] if first is not None else []:
        number = int(re.match(r"\d+", match.group(1)).group())
        suffix = match.group(1)[len(str(number)):]
        key = (number, suffix)
        if last_key is None or key > last_key:
            matches.append(match)
            last_key = key
    if len(matches) < 3:
        raise ValueError("Could not distinguish the ordered body articles from amendment references")
    units = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else annex_start
        body = text[match.start():end].strip()
        words = len(body.split())
        if words < 3:
            continue
        units.append({"unit_id": f"art_{match.group(1)}", "article_id": match.group(1),
                      "heading": " ".join(match.group(2).split()), "heading_path": [],
                      "text": body, "word_count": words,
                      "l4_heading_candidate": bool(L4_HEADING.search(match.group(2)))})
    for i, match in enumerate(annexes):
        end = annexes[i + 1].start() if i + 1 < len(annexes) else len(text)
        body = text[match.start():end].strip()
        number = match.group(1).lower()
        units.append({"unit_id": f"annex_{number}", "article_id": f"annex_{number}",
                      "heading": " ".join(text[match.start():match.end()].split()),
                      "heading_path": ["Annexes"], "text": body,
                      "word_count": len(body.split()),
                      "l4_heading_candidate": bool(L4_HEADING.search(text[match.start():match.start()+300]))})
    if len({u["unit_id"] for u in units}) != len(units):
        raise ValueError("Duplicate official article identifiers")
    return split_long_units(units)


def split_long_units(units: list[dict], limit=2800) -> list[dict]:
    """Split long legal units at paragraph boundaries and conserve every token."""
    result = []
    for unit in units:
        paragraphs = re.split(r"\n(?=(?:\d+(?:-[a-z]+)?\.|\([a-z]\)|\([ivx]+\))\s)", unit["text"])
        chunks, current = [], []
        for paragraph in paragraphs:
            words = paragraph.split()
            if not words:
                continue
            if len(words) > limit:
                if current:
                    chunks.append(" ".join(current))
                    current = []
                for start in range(0, len(words), limit):
                    chunks.append(" ".join(words[start:start+limit]))
            elif len(current) + len(words) > limit:
                chunks.append(" ".join(current))
                current = words
            else:
                current.extend(words)
        if current:
            chunks.append(" ".join(current))
        if not chunks:
            raise ValueError(f"Empty structural unit {unit['unit_id']}")
        for index, chunk in enumerate(chunks, 1):
            row = dict(unit)
            if len(chunks) > 1:
                row["unit_id"] = f"{unit['unit_id']}_p{index}"
            row["text"] = chunk
            row["word_count"] = len(chunk.split())
            result.append(row)
    if len({u["unit_id"] for u in result}) != len(result):
        raise ValueError("Duplicate structural unit identifiers after splitting")
    return result


def pdf_text(path: Path) -> str:
    with fitz.open(path) as document:
        text = "\n".join(page.get_text("text") for page in document)
    text = text.replace("\u00ad", "")
    return "\n".join(line.rstrip() for line in text.splitlines() if line.strip()) + "\n"


def guideline_units(text: str, document_id: str) -> list[dict]:
    body_markers = {
        "mifid_guideline": r"(?m)^I\.\s*\nScope\s*\nWho\?\s*$",
        "mar_guideline": r"(?m)^1 Scope\s*\nWho\?\s*$",
        "emir_guideline": r"(?m)^1 Scope\s*\nWho\?\s*$",
    }
    marker = re.search(body_markers[document_id], text)
    if marker is None:
        raise ValueError(f"Could not locate the body start after the table of contents for {document_id}")
    text = text[marker.start():]
    matches = list(GUIDELINE_NUMBER.finditer(text))
    if not matches:
        raise ValueError("No numbered guideline paragraphs found in official PDF")
    units = []
    headings = []
    lines = text.splitlines()
    offsets, offset = [], 0
    for line in lines:
        offsets.append(offset)
        offset += len(line) + 1
    roman = re.compile(r"^\s*([IVX]{1,6})\.\s*$")
    toc_titles = _toc_titles((ROOT / "data/snapshots/institutional_alignment/sources" /
                              f"{document_id}.pdf").read_bytes(), document_id)
    numbered_title = re.compile(r"^\s*(\d+(?:\.\d+)*\s+[A-Z][^.!?]{3,140})\s*$")
    for index, line in enumerate(lines):
        m = numbered_title.match(line)
        if m and m.group(1).casefold() in toc_titles:
            headings.append((offsets[index], m.group(1).strip()))
            continue
        m = roman.match(line)
        if m and index + 1 < len(lines) and 3 < len(lines[index + 1].strip()) < 141:
            title = f"{m.group(1)}. {lines[index + 1].strip()}"
            if title.casefold() in toc_titles:
                headings.append((offsets[index], title))
            continue
    heading_index = 0
    current_section = "Unheaded guideline text"
    for i, match in enumerate(matches):
        while heading_index < len(headings) and headings[heading_index][0] <= match.start():
            current_section = headings[heading_index][1]
            heading_index += 1
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = " ".join(text[match.start():end].split())
        # Ignore short page furniture only when it is a standalone final line.
        body = re.sub(r"\s+\d+\s*$", "", body)
        if len(body.split()) < 4:
            continue
        units.append({"unit_id": f"guideline_{match.group(1)}_{i+1}", "article_id": None,
                      "paragraph_id": match.group(1), "heading": current_section,
                      "heading_path": [current_section], "text": body,
                      "word_count": len(body.split()),
                      "l4_heading_candidate": bool(L4_HEADING.search(current_section))})
    return units


def _toc_titles(pdf_bytes: bytes, document_id: str) -> set[str]:
    """Read official table-of-contents headings as a whitelist for section paths."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
        raw = "\n".join(page.get_text("text") for page in document[:12])
    lines = [" ".join(line.split()) for line in raw.splitlines()]
    titles = set()
    pending = ""
    for line in lines:
        if re.fullmatch(r"\d+(?:\.\d+)*", line):
            pending = line
            continue
        if re.fullmatch(r"[IVX]{1,6}\.", line):
            pending = line
            continue
        match = re.match(r"^(.+?)\s+\.{2,}\s*\d+\s*$", line)
        if not match:
            continue
        title = match.group(1).strip()
        if pending:
            title = f"{pending} {title}"
            pending = ""
        titles.add(title.casefold())
    return titles


def l4_inventory(*, export=False) -> pd.DataFrame:
    """Create a pre-classification heading inventory without reading predictions."""
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError("Run the source fetch step before generating the L4 inventory")
    rows = []
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for doc in manifest["documents"]:
        units = json.loads((ROOT / doc["units_file"]).read_text(encoding="utf-8"))
        candidates = [u for u in units if L4_HEADING.search(u.get("heading", ""))]
        for unit in candidates:
            rows.append({"document_id": doc["id"], "family": doc["family"], "group": doc["group"],
                         "unit_id": unit["unit_id"], "heading": unit["heading"],
                         "decision": "candidate_review", "rule_match": "official heading keyword"})
    frame = pd.DataFrame(rows, columns=["document_id", "family", "group", "unit_id", "heading", "decision", "rule_match"])
    if export:
        frame.to_csv(ROOT / "data/provenance/institutional_alignment/l4_heading_candidates.csv", index=False)
    return frame


def finalize_l4_inventory(*, export=False) -> pd.DataFrame:
    """Freeze heading-only L4 inclusion decisions before any model output exists."""
    candidates = l4_inventory()
    records = []
    for doc in read_protocol()["documents"]:
        subset = candidates.loc[candidates.document_id.eq(doc["id"])]
        if subset.empty:
            records.append({"document_id": doc["id"], "family": doc["family"], "group": doc["group"],
                            "unit_id": "", "heading": "", "eligible": False,
                            "decision_reason": "No official heading explicitly identifies one of the predeclared functions."})
            continue
        for row in subset.itertuples(index=False):
            selected = row.unit_id in L4_SELECTED.get(doc["id"], set())
            records.append({"document_id": row.document_id, "family": row.family, "group": row.group,
                            "unit_id": row.unit_id, "heading": row.heading, "eligible": selected,
                            "decision_reason": ("Official heading explicitly names supervision, monitoring, investigation, inspection, sanctions, or enforcement."
                                                if selected else "A generic compliance, authority, committee, cooperation, fee, or decision-publication heading does not itself identify an L4 check or response activity.")})
    frame = pd.DataFrame(records)
    if export:
        frame.to_csv(ROOT / "data/provenance/institutional_alignment/l4_sections.csv", index=False)
    return frame


def dataset_summary() -> pd.DataFrame:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return pd.DataFrame([{k: row[k] for k in ("id", "family", "group", "identifier", "unit_count", "word_count",
                                              "source_sha256", "extracted_text_sha256")} for row in manifest["documents"]])


def quality_report(*, export=False) -> pd.DataFrame:
    """Check saved source bytes, extracted text, unit inventories, and encoding."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    rows = []
    for doc in manifest["documents"]:
        source = ROOT / doc["source_file"]
        extracted = ROOT / doc["extracted_file"]
        units_path = ROOT / doc["units_file"]
        text = extracted.read_text(encoding="utf-8")
        units = json.loads(units_path.read_text(encoding="utf-8"))
        unit_ids = [u["unit_id"] for u in units]
        checks = {
            "source_hash_ok": sha256(source.read_bytes()) == doc["source_sha256"],
            "text_hash_ok": sha256(text.encode("utf-8")) == doc["extracted_text_sha256"],
            "unit_count_ok": len(units) == doc["unit_count"] and len(unit_ids) == len(set(unit_ids)),
            "nonempty_units": all(u["word_count"] > 0 and u["word_count"] == len(u["text"].split()) for u in units),
            "no_replacement_char": "\ufffd" not in text,
            "body_unit_count": len(units),
        }
        rows.append({"document_id": doc["id"], "family": doc["family"], "group": doc["group"],
                     "units": len(units), "words": sum(u["word_count"] for u in units),
                     "replacement_chars": text.count("\ufffd"), **checks})
    frame = pd.DataFrame(rows)
    if not frame[["source_hash_ok", "text_hash_ok", "unit_count_ok", "nonempty_units", "no_replacement_char"]].all().all():
        raise ValueError("Institutional Alignment source quality checks failed")
    if export:
        frame.to_csv(ROOT / "data/provenance/institutional_alignment/source_quality.csv", index=False)
    return frame


def build_luna_preflight(*, initial_credit_usd=None, export=False) -> dict:
    """Estimate request volume/cost offline with the frozen Luna prompt/config."""
    from decimal import Decimal
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ledger_path = open_archive(ROOT / "data/archives/luna") / "live_summary.json"
    snapshot_path = ROOT / "data/provenance/institutional_alignment/budget_observation.json"
    ledger_is_live = ledger_path.is_file()
    ledger = json.loads((ledger_path if ledger_is_live else snapshot_path).read_text(encoding="utf-8"))
    if initial_credit_usd is None:
        initial_credit_usd = json.loads(snapshot_path.read_text(encoding="utf-8"))["initial_credit_usd"]
    settled = float(ledger["standard_usage_usd"])
    unsettled = float(ledger["unsettled_reserved_usd"])
    budget_usd = float(initial_credit_usd) - settled - unsettled
    template = prompt_text()
    rows = []
    total_bytes = total_input = total_output = total_reserve = total_units = 0
    for doc in manifest["documents"]:
        full_text = (ROOT / doc["extracted_file"]).read_text(encoding="utf-8")
        units = json.loads((ROOT / doc["units_file"]).read_text(encoding="utf-8"))
        bytes_doc = input_doc = output_doc = reserve_doc = 0
        for item in units:
            unit = Unit(act=doc["id"], article=item["unit_id"], text=item["text"], context=full_text)
            payload = classification_request(unit, LUNA_CONFIG, template)
            payload_bytes = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
            # One third byte/token is deliberately conservative for indexed English legal text.
            estimated_input = max(100, (payload_bytes + 2) // 3)
            estimated_output = 360
            reserve = (payload_bytes + 1024) * 550 + LUNA_CONFIG.max_completion_tokens * 825
            bytes_doc += payload_bytes
            input_doc += estimated_input
            output_doc += estimated_output
            reserve_doc += reserve
        rows.append({"document_id": doc["id"], "family": doc["family"], "group": doc["group"],
                     "units": len(units), "payload_bytes": bytes_doc, "estimated_input_tokens": input_doc,
                     "estimated_output_tokens": output_doc, "reserved_upper_bound_usd": reserve_doc / 1e9})
        total_bytes += bytes_doc
        total_input += input_doc
        total_output += output_doc
        total_reserve += reserve_doc
        total_units += len(units)
    # 5% one-shot recoveries, then 25% contingency, both uncached Standard pricing.
    recovery_factor = 1.05
    contingency = 1.25
    projected = ((total_input * 0.10 + total_output * 0.50) / 1_000_000) * recovery_factor
    projected_with_contingency = projected * contingency
    report = {"protocol_id": read_protocol()["protocol_id"], "model": LUNA_CONFIG.model,
              "service_tier": LUNA_CONFIG.service_tier, "prompt_sha256": sha256(template.encode("utf-8")),
              "requests": total_units, "payload_bytes": total_bytes,
              "estimated_input_tokens": total_input, "estimated_output_tokens": total_output,
              "recovery_allowance": "5% of units with one repeat at the same estimated per-unit token use",
              "contingency": 0.25, "projected_standard_usd": round(projected, 4),
              "projected_with_contingency_usd": round(projected_with_contingency, 4),
              "ledger_reservation_upper_bound_usd": round(total_reserve / 1e9, 4),
              "initial_credit_usd": float(Decimal(str(initial_credit_usd))),
              "settled_previous_usage_usd": settled, "previous_unsettled_reserve_usd": unsettled,
              "budget_source": str(ledger_path.relative_to(ROOT)) if ledger_is_live else str(snapshot_path.relative_to(ROOT)),
              "live_ledger_present": ledger_is_live,
              "budget_usd": round(budget_usd, 8),
              "remaining_after_projected_usd": round(budget_usd - projected_with_contingency, 4),
              "method": "Input proxy is UTF-8 request bytes / 3, at uncached Standard rates; 360 output tokens per unit; 5% recovery; 25% contingency.",
              "api_calls_made": 0, "documents": rows}
    out = ROOT / "data/provenance/institutional_alignment/preflight.json"
    if export:
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def document_profiles(classified_units: pd.DataFrame, *, word_weighted=False) -> pd.DataFrame:
    """Aggregate validated unit percentages with optional assigned-word weighting."""
    cols = ["document_id", "unit_id", "family", "group", "lamf_L1", "lamf_L2", "lamf_L3", "lamf_L4",
            "n_tokens_labeled"]
    frame = classified_units.loc[:, cols].copy()
    frame = frame.loc[frame["n_tokens_labeled"] > 0]
    if frame.empty:
        raise ValueError("No units contain assigned words")
    out = []
    for (doc, family, group), values in frame.groupby(["document_id", "family", "group"], sort=True):
        if word_weighted:
            weights = values["n_tokens_labeled"].to_numpy(dtype=float)
            levels = {f"lamf_{level}": float(np.average(values[f"lamf_{level}"], weights=weights))
                      for level in ("L1", "L2", "L3", "L4")}
        else:
            levels = {f"lamf_{level}": float(values[f"lamf_{level}"].mean()) for level in ("L1", "L2", "L3", "L4")}
        out.append({"document_id": doc, "family": family, "group": group,
                    "n_scored_units": int(len(values)), **levels})
    return pd.DataFrame(out)


def group_profiles(document_level: pd.DataFrame) -> pd.DataFrame:
    """Give every document equal weight in each document-type group."""
    levels = ["lamf_L1", "lamf_L2", "lamf_L3", "lamf_L4"]
    return (document_level.groupby("group", as_index=False)[levels].mean()
            .assign(n_documents=document_level.groupby("group").size().values))


def load_classification_archive(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate archived unit spans through the shared classifier validator."""
    from scripts.classification.classification import inspect_spans, validated_counts
    from scripts.analysis.analysis_core import profile as shared_profile
    protocol = read_protocol()
    source_units = {}
    document_by_unit = {}
    for doc in protocol["documents"]:
        rows = json.loads((EXTRACT_DIR / f"{doc['id']}_units.json").read_text(encoding="utf-8"))
        for unit in rows:
            key = f"{doc['id']}::{unit['unit_id']}"
            source_units[key] = unit
            document_by_unit[key] = doc
    profiles, failures, seen = [], [], set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        key = f"{record.get('document_id')}::{record.get('unit_id')}"
        if key in seen or key not in source_units:
            raise ValueError(f"Duplicate or unexpected archived unit at line {line_number}: {key}")
        seen.add(key)
        doc, source = document_by_unit[key], source_units[key]
        if record.get("status", "complete") != "complete":
            detail = record.get("error", "unspecified")
            validation_markers = ("Invalid unassigned reason", "MULTIPLE_FUNCTIONS requires",
                                  "gap", "non_contiguous", "out_of_bounds", "overlap", "last_index")
            failure_type = "validation_error" if any(marker in detail for marker in validation_markers) else "technical_error"
            failures.append({"document_id": doc["id"], "unit_id": source["unit_id"],
                             "failure_type": failure_type, "detail": detail})
            continue
        spans = record["spans"]
        audit = inspect_spans(spans, len(source["text"].split()))
        counts = validated_counts(spans, source["text"])
        assigned = sum(counts.values())
        heading_positions = _heading_word_positions(source["text"], source.get("heading", ""))
        heading_excluded_counts = {level: 0 for level in ("L1", "L2", "L3", "L4")}
        heading_excluded_assigned = 0
        for span in spans:
            if span["label"] == "unassigned":
                continue
            retained = (int(span["end"]) - int(span["start"]) + 1) - len(
                heading_positions.intersection(range(int(span["start"]), int(span["end"]) + 1)))
            heading_excluded_counts[span["label"].replace("level_", "L")] += retained
            heading_excluded_assigned += retained
        explicit = sum(int(span["end"]) - int(span["start"]) + 1 for span in spans
                       if span["label"] == "unassigned")
        total = len(source["text"].split())
        row = {"document_id": doc["id"], "unit_id": source["unit_id"], "family": doc["family"],
               "group": doc["group"], "source_words": total, "assigned_words": assigned,
               "unassigned_words": explicit, "semantic_unassigned_reasons": json.dumps(
                   {str(key): int(value) for key, value in pd.Series(
                       [s["reason"].split(":", 1)[0] for s in spans if s["label"] == "unassigned"]
                   ).value_counts().items()},
                   ensure_ascii=False)}
        if assigned:
            shared = shared_profile(doc["id"], source["unit_id"], counts, 1)
            row.update({f"lamf_{level}": shared[f"lamf_{level}"] for level in ("L1", "L2", "L3", "L4")})
            row["entropy"] = shared["entropy"]
            row["lamf_L4_heading_excluded"] = (100 * heading_excluded_counts["L4"] / heading_excluded_assigned
                                                if heading_excluded_assigned else np.nan)
            row["heading_words_excluded"] = len(heading_positions)
            row["n_tokens_labeled"] = assigned
        else:
            row.update({f"lamf_{level}": np.nan for level in ("L1", "L2", "L3", "L4")})
            row["n_tokens_labeled"] = 0
            row["lamf_L4_heading_excluded"] = np.nan
            row["heading_words_excluded"] = len(heading_positions)
        row["validation_errors"] = json.dumps(audit["errors"])
        profiles.append(row)
    missing = set(source_units) - seen
    if missing:
        raise ValueError(f"Classification archive is incomplete: {len(missing)} source units have no record")
    return pd.DataFrame(profiles), pd.DataFrame(failures, columns=["document_id", "unit_id", "failure_type", "detail"])


def _heading_word_positions(text: str, heading: str) -> set[int]:
    """Find exact official heading tokens near a unit's start, using 1-based indices."""
    normalize = lambda value: re.sub(r"\W+", "", value.casefold())
    words = text.split()
    target = [normalize(word) for word in heading.split() if normalize(word)]
    if not target:
        return set()
    limit = min(len(words), 80)
    for start in range(limit):
        if [normalize(word) for word in words[start:start + len(target)]] == target:
            return set(range(start + 1, start + len(target) + 1))
    return set()


def hypothesis_tables(unit_profiles: pd.DataFrame, l4_path: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build equal-document group contrasts, paired family contrasts, and H4 pairs."""
    primary = document_profiles(unit_profiles, word_weighted=False)
    weighted = document_profiles(unit_profiles, word_weighted=True)
    expected_documents = {doc["id"] for doc in read_protocol()["documents"]}
    observed_documents = set(primary.document_id)
    if observed_documents != expected_documents:
        missing = sorted(expected_documents - observed_documents)
        raise ValueError(f"At least one document has no scored units; group comparisons are incomplete: {missing}")
    hypotheses = []
    compare_specs = [("H1", "framework", "technical_measure", "lamf_L1", "framework_minus_technical"),
                     ("H2", "technical_measure", "framework", "lamf_L2", "technical_minus_framework"),
                     ("H3a", "guideline", "framework", "lamf_L3", "guideline_minus_framework"),
                     ("H3b", "guideline", "technical_measure", "lamf_L3", "guideline_minus_technical")]
    for hypothesis, left, right, level, contrast in compare_specs:
        a = float(primary.loc[primary.group.eq(left), level].mean())
        b = float(primary.loc[primary.group.eq(right), level].mean())
        wa = float(weighted.loc[weighted.group.eq(left), level].mean())
        wb = float(weighted.loc[weighted.group.eq(right), level].mean())
        hypotheses.append({"hypothesis": hypothesis, "contrast": contrast, "level": level,
                           "left_group_mean_pct": a, "right_group_mean_pct": b, "difference_pp": a - b,
                           "word_weighted_difference_pp": wa - wb, "n_left_documents": int(primary.group.eq(left).sum()),
                           "n_right_documents": int(primary.group.eq(right).sum()), "interpretation": "exploratory"})
        for family in ("MiFID", "MAR", "EMIR"):
            pair = primary.loc[primary.family.eq(family)].set_index("group")
            if left in pair.index and right in pair.index:
                hypotheses.append({"hypothesis": hypothesis, "contrast": contrast, "level": level,
                                   "family": family, "left_group_mean_pct": float(pair.loc[left, level]),
                                   "right_group_mean_pct": float(pair.loc[right, level]),
                                   "difference_pp": float(pair.loc[left, level] - pair.loc[right, level]),
                                   "word_weighted_difference_pp": float(
                                       weighted.loc[weighted.family.eq(family) & weighted.group.eq(left), level].iloc[0] -
                                       weighted.loc[weighted.family.eq(family) & weighted.group.eq(right), level].iloc[0]),
                                   "n_left_documents": 1, "n_right_documents": 1, "interpretation": "paired family; descriptive"})
    l4_rows = []
    section_path = l4_path or ROOT / "data/provenance/institutional_alignment/l4_sections.csv"
    sections = pd.read_csv(section_path, keep_default_na=False)
    selected = sections.loc[sections.eligible.astype(str).str.lower().eq("true")]
    for doc in sorted(selected.document_id.unique()):
        scored = unit_profiles.loc[unit_profiles.document_id.eq(doc) & unit_profiles.n_tokens_labeled.gt(0)]
        ids = set(selected.loc[selected.document_id.eq(doc), "unit_id"])
        marked = scored.loc[scored.unit_id.isin(ids)]
        remaining = scored.loc[~scored.unit_id.isin(ids)]
        if marked.empty or remaining.empty:
            continue
        l4_rows.append({"hypothesis": "H4", "document_id": doc,
                        "family": str(sections.loc[sections.document_id.eq(doc), "family"].iloc[0]),
                        "eligible_units_scored": int(len(marked)), "remaining_units_scored": int(len(remaining)),
                        "selected_mean_L4_pct": float(marked.lamf_L4.mean()),
                        "remaining_mean_L4_pct": float(remaining.lamf_L4.mean()),
                        "selected_mean_L4_heading_excluded_pct": float(marked.lamf_L4_heading_excluded.mean()),
                        "remaining_mean_L4_heading_excluded_pct": float(remaining.lamf_L4_heading_excluded.mean()),
                        "paired_difference_pp": float(marked.lamf_L4.mean() - remaining.lamf_L4.mean()),
                        "heading_excluded_paired_difference_pp": float(
                            marked.lamf_L4_heading_excluded.mean() - remaining.lamf_L4_heading_excluded.mean()),
                        "interpretation": "exploratory; headings visible in classifier input"})
    return primary, pd.DataFrame(hypotheses), pd.DataFrame(l4_rows)


def export_alignment(destination, archive=ROOT / "data/archives/institutional_alignment_luna"):
    """Reconstruct all Institutional Alignment tables and figures offline."""
    from scripts.utilities.build_provenance_manifest import verify_archive
    import matplotlib.pyplot as plt
    archive, destination = open_archive(archive), Path(destination)
    verify_archive(archive)
    LEVELS = ["lamf_L1", "lamf_L2", "lamf_L3", "lamf_L4"]
    unit_profiles, technical_failures = load_classification_archive(archive / "classifications.jsonl")
    documents, hypothesis_results, l4_results = hypothesis_tables(unit_profiles)
    destination.mkdir(parents=True, exist_ok=True)
    unit_profiles.to_csv(destination / "unit_profiles_and_diagnostics.csv", index=False)
    documents.to_csv(destination / "document_profiles.csv", index=False)
    hypothesis_results.to_csv(destination / "hypothesis_contrasts.csv", index=False)
    l4_results.to_csv(destination / "h4_within_document.csv", index=False)
    technical_failures.to_csv(destination / "technical_failures.csv", index=False)

    group_profiles = documents.groupby("group", as_index=False)[LEVELS].mean()
    ax = group_profiles.set_index("group")[LEVELS].plot(kind="bar", figsize=(9, 5), ylim=(0, 100))
    ax.set_ylabel("Mean document share (%)")
    ax.set_xlabel("Institutional document group")
    ax.set_title("Functional profiles by institutional document group")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(destination / "group_functional_shares.png", dpi=200)
    plt.close()

    if not l4_results.empty:
        ax = l4_results.set_index("document_id")[["selected_mean_L4_pct", "remaining_mean_L4_pct"]].plot(
            kind="bar", figsize=(9, 5), ylim=(0, 100)
        )
        ax.set_ylabel("Mean L4 share (%)")
        ax.set_xlabel("Eligible document")
        ax.set_title("H4: preselected sections and remaining units")
        plt.xticks(rotation=15, ha="right")
        plt.tight_layout()
        plt.savefig(destination / "h4_within_document.png", dpi=200)
        plt.close()

    return documents, hypothesis_results, l4_results, technical_failures
