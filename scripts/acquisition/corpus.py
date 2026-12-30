"""Read the fixed study samples and reconstruct whole articles."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import replace

import pandas as pd

from scripts.classification.classification import ROOT, Unit

PROC = "appalti_it"
FDI = "fdi_screening"
DATA = ROOT / "data"
INPUTS = DATA / "snapshots"
FDI_SOURCE = DATA / "snapshots/fdi_screening.csv"


def read_sources(domain):
    if domain == PROC:
        status = pd.read_csv(INPUTS / PROC / "analytical_article_status.csv", dtype={"articolo_id": str})
        contexts = {}
        for file, key in [("nodes_texts_it.csv", "Id"), ("nodes_texts_eu_appalti.csv", "celex")]:
            df = pd.read_csv(INPUTS / PROC / file, keep_default_na=False)
            contexts.update(zip(df[key], df.full_text))
        units = [Unit(r.celex, r.articolo_id, r.reference_text, contexts[r.celex])
                 for r in status.itertuples() if r.in_textual_corpus]
        archive = {u.id: u.text for u in units}
    elif domain == FDI:
        df = pd.read_csv(FDI_SOURCE, keep_default_na=False)
        if set(df.Label) != set(pd.read_csv(INPUTS / FDI / "nodes_focal.csv").Label):
            raise ValueError("FDI source and selected act IDs differ")
        units, archive = [], {}
        for row in df.itertuples():
            for article in article_segments(row.articles):
                units.append(Unit(row.Label, article["identificatore"], article["testo"], row.full_text))
            for s in json.loads(row.segments):
                if s["tipo"] == "articolo":
                    key = f"{row.Label}__{s['identificatore']}"
                    if key in archive:
                        raise ValueError(f"Duplicate archived fragment {key}")
                    archive[key] = s["testo"]
    else:
        raise ValueError(domain)
    if len({u.id for u in units}) != len(units) or any(not u.text.strip() for u in units):
        raise ValueError("Duplicate or empty source article")
    return units, archive


def article_segments(article_field):
    """Use the separator written by extract_all_sections, never an inline reference."""
    for text in re.split(r"\r?\n[ \t]*\r?\n", article_field.strip()):
        match = re.match(r"Article\s+(\d+[a-z]?)\b", text.strip(), re.I)
        if not match:
            raise ValueError(f"Missing article boundary: {text[:50]}")
        yield {"tipo": "articolo", "identificatore": match[1], "testo": text.strip()}


EXTRA = DATA / "snapshots/normattiva"

WHOLE_NOTICE = re.compile(
    r"(?:Art\. \d+(?:[- ]*[a-z]+)? )?(?:\(\()?((?:PROVVEDIMENTO|ARTICOLO) "
    r"(?:ABROGATO|SOPPRESSO)) DAL(?:LA)? [A-Z.]+ \d+ [A-Z]+ \d+, N\. \d+"
    r"(?: ?\)\))?(?: \.)?(?: (?:\(\d+\)|\(\(\d+\)\)))*")
PARAGRAPH_NOTICE = re.compile(
    r"(?<!\S)\d+(?:-[a-z]+)?\. (?:\(\()?COMMA (?:ABROGATO|SOPPRESSO) "
    r"DAL(?:LA)? [A-Z.,0-9 ]+?N\. \d+(?: \)\))?(?: \.)?(?= |$)(?! ,)")


def notice_ranges(text):
    """Match numbered editorial notices in verified Normattiva text only."""
    normalized = " ".join(text.split())
    matches = list(PARAGRAPH_NOTICE.finditer(normalized))
    if len(matches) != len(re.findall(r"\bCOMMA (?:ABROGATO|SOPPRESSO)\b", normalized)):
        raise ValueError("Unrecognized paragraph notice. Review the source.")
    ranges = []
    for m in matches:
        if not m[0].endswith((" .", "))")):
            raise ValueError("Unresolved notice ending")
        start = len(normalized[:m.start()].split()) + 1
        ranges.append((start, start+len(m[0].split())-1, "Editorial paragraph repeal or suppression notice"))
    note = re.search(r"(?:\(\(\d+\)\) )?-{5,} AGGIORNAMENTI? ", normalized)
    if note:
        ranges.append((len(normalized[:note.start()].split())+1, len(normalized.split()),
                       "Editorial update note"))
    return tuple(ranges)


def procurement_targets(articles, extra=EXTRA):
    """Use structured bodies for new requests, preserving the original sample ledger."""
    from scripts.acquisition.normattiva import source_inventory, structured_body
    units, review = [], []
    raw = INPUTS / PROC / "raw"
    lookup = {u.id: u for u in articles}
    contexts = {u.act: u.context for u in articles}
    for act, urn, pages in source_inventory(INPUTS / PROC):
        slug = act + "__art" + pages[0].label
        unit = lookup.pop(slug, None)
        prefiltered = unit is None and pages[0].suffix == 1
        article = pages[0].article
        paths = [raw / pg.filename(act) if (raw/pg.filename(act)).is_file()
                 else extra / pg.filename(act) for pg in pages]
        reason, text, notice = "unchanged", "", ""
        if not all(path.exists() for path in paths):
            reason = "missing_source"
        elif (not unit or len(pages)>1 or len(unit.text)==15000
              or "Approfondimenti e Funzioni" in unit.text
              or b"article-pre-comma-text-akn" in paths[0].read_bytes()):
            parts = [structured_body(path.read_text(encoding="utf-8")) for path in paths]
            body = " ".join(part[1] for part in parts)
            if len(set(part[1] for part in parts)) != len(parts):
                raise ValueError(f"Duplicated article page: {slug}")
            if WHOLE_NOTICE.fullmatch(body):
                reason = "notice_only"
                notice = body
            elif prefiltered:
                reason = "historical_exclusion"
            elif body.startswith('(Articolo non ammesso al'):
                reason = "not_admitted"
            elif re.match(r'^(?:Art[.]\s*\d+[- ]*[a-z]*\s*)?[\s(]*(?:PROVVEDIMENTO|ARTICOLO)\s+(?:ABROGATO|SOPPRESSO)\b', body, re.I):
                raise ValueError(f"Unverified whole-article notice: {slug}")
            elif not body.strip():
                reason = "empty_body"
            else:
                heading = pages[0].label.split("(")[0].strip()
                text = f"Art. {heading}. {parts[0][0]}\n{body}"
                reason = "structured_body"
                if unit and len(unit.text)==15000 and len(pages)==1:
                    if unit.text.split("\n",1)[-1] not in body:
                        raise ValueError(f"Source prefix mismatch: {slug}")
                    reason = "restored_truncation"
        else:
            text = unit.text
        if text:
            units.append(Unit(act, article, text, contexts[act]))
        review.append(dict(article=slug, target=act+"__"+article, status=reason, pages=len(paths),
                           source_notice=notice, deterministic_label="unassigned" if notice else "",
                           words=len(text.split()), old_words=len(unit.text.split()) if unit else 0))
    if any(not u.act.startswith("3") for u in lookup.values()):
        raise ValueError("Unmatched Italian article identifier")
    units.extend(lookup.values())
    if len(set(u.id for u in units)) != len(units):
        raise ValueError("Duplicate rebuilt article")
    return units, pd.DataFrame(review)


def targets(domain):
    """Never start a full experiment with an incomplete source inventory."""
    articles, _ = read_sources(domain)
    if domain == FDI:
        return articles
    units, review = procurement_targets(articles)
    if review.status.isin(["missing_source", "empty_body"]).any():
        raise ValueError("Complete the Normattiva source inventory in notebook 00 first")
    return units


MAX_UNIT_WORDS = 3200


def split_article(unit, paragraphs, limit=MAX_UNIT_WORDS):
    """Pack complete paragraphs. Use list boundaries only for oversized paragraphs."""
    words = unit.text.split()
    blocks = [p.get_text(" ", strip=True).split() for p in paragraphs]
    body = [word for block in blocks for word in block]
    if not body or words[-len(body):] != body:
        raise ValueError(f"Source paragraph mismatch: {unit.id}")
    heading = words[:-len(body)]
    if unit.fragment or len(heading) > 100:
        raise ValueError(f"Unexpected article prefix: {unit.id}")
    chunks, current = [], []
    for i, (paragraph, block) in enumerate(zip(paragraphs, blocks)):
        prefix = heading if i == 0 else []
        pieces = [block]
        if len(prefix) + len(block) > limit:
            pieces = [t.get_text(" ", strip=True).split() for t in
                      paragraph.select(".pointedList-first-akn, .pointedList-rest-akn")]
            if not pieces or [w for piece in pieces for w in piece] != block:
                raise ValueError(f"No verified list boundaries: {unit.id}")
            if current:
                chunks.append(current)
                current = []
        pieces[0] = prefix + pieces[0]
        for piece in pieces:
            if not piece or len(piece) > limit:
                raise ValueError(f"Invalid indivisible block: {unit.id}")
            if len(current) + len(piece) > limit:
                chunks.append(current)
                current = []
            current.extend(piece)
    chunks.append(current)
    if [word for chunk in chunks for word in chunk] != words:
        raise ValueError(f"Lossy segmentation: {unit.id}")
    return [replace(unit, text=" ".join(chunk), fragment=f"_p{i}")
            for i, chunk in enumerate(chunks, 1)]


def inference_units(articles):
    """Retain the original article as the scoring unit across both domains."""
    from scripts.acquisition.normattiva import source_inventory, BeautifulSoup
    articles = list(articles)
    large = {u.id: u for u in articles if len(u.text.split()) > MAX_UNIT_WORDS or
             re.search(r"\bCOMMA\s+(?:ABROGATO|SOPPRESSO)\b|-{5,}\s+AGGIORNAMENTI?", u.text)}
    if not large:
        return articles
    parts = {}
    for act, _, pages in source_inventory(INPUTS / PROC):
        key = act + "__" + pages[0].article
        if key not in large:
            continue
        paragraphs = []
        for page in pages:
            path = INPUTS / PROC / "raw" / page.filename(act)
            if not path.exists():
                path = EXTRA / page.filename(act)
            html = re.sub(r"^<\?xml[^>]+>", "", path.read_text(encoding="utf-8"))
            paragraphs.extend(BeautifulSoup(html, "html.parser").select(
                ".art-commi-div-akn .art-comma-div-akn"))
        unit = large[key]
        body = [word for p in paragraphs for word in p.get_text(" ", strip=True).split()]
        if not body or unit.text.split()[-len(body):] != body:
            raise ValueError(f"Cannot align source notices: {key}")
        pieces = (split_article(unit, paragraphs) if len(unit.text.split()) > MAX_UNIT_WORDS
                  else [unit])
        parts[key] = [replace(piece, notices=notice_ranges(piece.text)) for piece in pieces]
        offset, restored = 0, []
        for piece in parts[key]:
            restored.extend((i+offset, j+offset, why) for i,j,why in piece.notices)
            offset += len(piece.text.split())
        if tuple(restored) != notice_ranges(unit.text):
            raise ValueError(f"Notice crosses a segment boundary: {key}")
    if large.keys() != parts.keys():
        raise ValueError(f"Missing structured boundaries: {large.keys() - parts.keys()}")
    units = [part for u in articles for part in parts.get(u.id, [u])]
    if len({u.id for u in units}) != len(units):
        raise ValueError("Duplicate inference unit")
    return units


def ordered_fragments(members):
    """Return a complete article's fragments in their numeric source order."""
    members = list(members)
    if not members:
        raise ValueError("Missing article units")
    if not any(unit.fragment for unit in members):
        if len(members) != 1:
            raise ValueError("Duplicate unsplit article")
        return members
    indexed = []
    for unit in members:
        match = re.fullmatch(r"_p([1-9]\d*)", unit.fragment)
        if not match:
            raise ValueError(f"Invalid or mixed fragment identifiers: {unit.id}")
        indexed.append((int(match.group(1)), unit))
    indexed.sort(key=lambda pair: pair[0])
    if [number for number, _ in indexed] != list(range(1, len(indexed) + 1)):
        raise ValueError(f"Missing or duplicate fragment: {members[0].act}__{members[0].article}")
    return [unit for _, unit in indexed]


def structural_positions(units):
    """Verify boundary markers against archived Normattiva HTML, before reading labels."""
    from scripts.acquisition.normattiva import source_inventory, BeautifulSoup
    groups = defaultdict(list)
    for u in units:
        if not u.act.startswith("3"):
            groups[u.act, u.article].append(u)
    markers = defaultdict(dict)
    if not groups:
        return markers
    for act, _, pages in source_inventory(INPUTS / PROC):
        members = groups.get((act, pages[0].article))
        if not members:
            continue
        members = ordered_fragments(members)
        tail = members[-1].text.split()
        if not members[0].fragment and not re.fullmatch(r"\(\(?\d+\)\)?", tail[-1]):
            continue
        notes, paragraphs = set(), []
        for page in pages:
            path = INPUTS / PROC / "raw" / page.filename(act)
            if not path.is_file():
                path = EXTRA / page.filename(act)
            html = re.sub(r"^<\?xml[^>]+>", "", path.read_text(encoding="utf-8"))
            body = BeautifulSoup(html, "html.parser").select_one(".bodyTesto")
            text = " ".join(body.get_text(" ", strip=True).split())
            notes.update(re.findall(r"\bAGGIORNAMENT[OI]\s+\((\d+)\)", text))
            paragraphs.extend(body.select(".art-commi-div-akn .art-comma-div-akn"))
        for i in range(len(tail), 0, -1):
            token = tail[i-1]
            if not re.fullmatch(r"\(\d+\)|\(\(\d+\)\)", token) or token.strip("()") not in notes:
                break
            markers[members[-1].id][i] = "Editorial update reference"
        if members[0].fragment:
            words = [w for u in members for w in u.text.split()]
            blocks = [p.get_text(" ", strip=True).split() for p in paragraphs]
            flat = [w for block in blocks for w in block]
            if not flat or words[-len(flat):] != flat:
                raise ValueError(f"Unverified paragraph offsets: {act}")
            offset = len(words) - len(flat)
            starts = set()
            for p, block in zip(paragraphs, blocks):
                number = p.select_one(".comma-num-akn")
                if number and block and number.get_text(strip=True) == block[0]:
                    starts.add(offset)
                offset += len(block)
            offset = 0
            for u in members:
                if offset in starts and not any(i == 1 for i, _, _ in u.notices):
                    markers[u.id][1] = "Source paragraph number at fragment boundary"
                offset += len(u.text.split())
    return markers


