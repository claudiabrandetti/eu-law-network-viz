"""Localize typed relations using scored articles and current partitions."""
from __future__ import annotations

import copy
import hashlib
import json
import re





def act_of(node: str) -> str:
    return str(node).split("__", 1)[0]


def typed_key(edge: dict) -> tuple[str, str, str]:
    return str(edge["source"]), str(edge["target"]), str(edge["type"])


def deduplicate_edges(edges: list[dict]) -> list[dict]:
    """Merge only identical typed routes, retaining every evidence identifier."""
    merged: dict[tuple[str, str, str], dict] = {}
    for edge in edges:
        key = typed_key(edge)
        if key not in merged:
            merged[key] = copy.deepcopy(edge)
            merged[key]["evidence_ids"] = list(dict.fromkeys(edge.get("evidence_ids", [])))
            continue
        prior = merged[key]
        if (prior["family"], float(prior["w"])) != (edge["family"], float(edge["w"])):
            raise ValueError(f"Conflicting weights for {key}")
        prior["evidence_ids"] = list(dict.fromkeys(prior["evidence_ids"] + edge.get("evidence_ids", [])))
    return list(merged.values())


def _article_endpoint(split):
    """Resolve both ends against the current partition, never a previous label."""
    membership = {}
    for act, proposal in split["splits"].items():
        for block in proposal["blocks"]:
            for article in block["article_ids"]:
                key = (act, str(article))
                if key in membership or act_of(block["block_id"]) != act:
                    raise ValueError(f"Invalid block membership for {key}")
                membership[key] = block["block_id"]

    def endpoint(act, article):
        return membership.get((act, article)) if act in split["splits"] else act
    return endpoint


_ACT_TYPES = {"l": r"(?<!decreto-)(?<!decreto )legge|(?<!d. )(?<!d.)l\.",
              "dlgs": r"decreto legislativo|d\.?\s*lgs\.?",
              "dl": r"decreto[- ]legge|d\.?\s*l\.",
              "dpr": r"decreto del presidente della repubblica|d\.?\s*p\.?\s*r\.?"}
_ARTICLE_NUMBER = r"\d+(?:\s*-?\s*(?:bis|ter|quater|quinquies|sexies|septies|octies|novies|decies))?\b"
_ITEM = rf"{_ARTICLE_NUMBER}(?:\s*,\s*comm[ai]\s+\d+(?:\s+e\s+\d+)?\b)?"
_LOCATOR = re.compile(
    rf"\b(?:articol[oi]|artt?\.)\s*(?P<items>{_ITEM}(?:(?:\s*,\s*(?:e\s+)?|\s+e\s+){_ITEM})*)"
    r"(?:\s+e\s+seguenti)?\s*,?\s*(?:della|del|dell['’])\s*$", re.I)

# Only accept operators bound to the reference, never a keyword window.
_PREFIX = {
    "BASED_ON": r"\b(?:(?:ai sensi|in attuazione|in applicazione|in conformità|su delega)\s+(?:dell['’]|del|della|degli|all['’]|agli|delle|alla)|pursuant to|in accordance with|on the basis of|under)",
    "DEROGATES": r"\b(?:non si applica(?:no)?\s+(?:l['’]|gli|la|le)?|in deroga\s+(?:all['’]|agli|al|alla)|by way of derogation from)",
    "REPEALS": r"\b(?:è abrogat[oa]|sono abrogat[ei])\s+(?:l['’]|gli|la|le)?",
}
_SUFFIX = {
    "AMENDS": r"(?:sono apportate le seguenti modific(?:he|azioni)|(?:è|sono)\s+(?:sostituit|modificat)[oaie]|(?:is|are) (?:amended|replaced|corrected))\b",
    "REPEALS": r"(?:(?:è|sono) abrogat[oaie]|(?:is|are) repealed)\b",
}
_EU_LOCATOR = re.compile(
    r"\bArticles?\s+(?P<items>\d+[a-z]?(?:\(\w+\))*(?:(?:,\s*|\s+and\s+)(?:Article\s+)?\d+[a-z]?(?:\(\w+\))*)*)\s+of\s+$", re.I)
_EU_CHANGE = re.compile(
    r"\(\d+\)\s+(?:in\s+)?Article\s+(\d+[a-z]?)"
    r"(?:\s+is\s+(?:replaced|amended|deleted)|,\s+the following (?:paragraph|point) is (?:added|inserted))\b", re.I)


def _act_pattern(slug):
    eu = re.fullmatch(r"3(\d{4})([RLD])(\d{4})", slug)
    if eu:
        year, kind, number = eu.groups()
        label = {"R": "Regulation", "L": "Directive", "D": "Decision"}[kind]
        return re.compile(rf"\b{label}\s+(?:\((?:EU|EC|EEC)\)\s+)?(?:No\.?\s*)?"
                          rf"(?:{year}/{int(number)}|{int(number)}/{year})(?![\w/])", re.I)
    parts = slug.split("_")
    if len(parts) != 3 or parts[0] not in _ACT_TYPES:
        return None
    kind, number, year = parts
    if not number.isdigit() or not year.isdigit():
        return None
    return re.compile(
        rf"\b(?:{_ACT_TYPES[kind]})(?:\)\))?\s+(?:del\s+)?"
        rf"(?:\d{{1,2}}[°º]?\s+[a-z]+\s+{year}\s*,?\s*n(?:umero|\.)?\s*{number}"
        rf"|(?:n\.?\s*)?{number}\s*(?:/|del)\s*{year})\b", re.I)


def _references(text, pattern, kind, eu):
    """Yield article IDs and half-open evidence spans in the original text."""
    for match in pattern.finditer(text):
        left, end = match.span()
        prefix = text[max(0, left-350):left]
        if re.search(r"\b(?:abrogat|soppress|modificat|sostituit)[oaie]\s+dal(?:la)?\s*$", prefix, re.I):
            continue
        locator = (_EU_LOCATOR if eu else _LOCATOR).search(prefix)
        start = left
        ids = [None]
        if locator:
            start -= len(locator.group())
            items = locator["items"]
            if eu:
                ids = re.findall(r"\d+[a-z]?", re.sub(r"\(\w+\)", "", items), re.I)
            else:
                items = re.sub(r"\s*,\s*comm[ai]\s+\d+(?:\s+e\s+\d+)?\b", "", items, flags=re.I)
                ids = ["art"+re.sub(r"[-\s]", "", v.lower()) for v in re.findall(_ARTICLE_NUMBER, items, re.I)]
        if kind == "CITES":
            yield ids, start, end, "explicit_reference"
            continue
        if eu and kind == "AMENDS" and not locator:
            header = re.match(r"\s+is amended as follows\s*:", text[end:], re.I)
            if header:
                body = text[end+header.end():]
                boundary = re.search(r"\b(?:Regulation|Directive|Decision)\s+\([A-Z]+\)\s+[^:]{1,35} is amended as follows:", body)
                for change in _EU_CHANGE.finditer(body, 0, boundary.start() if boundary else len(body)):
                    yield [change[1]], left, end+header.end()+change.end(), "numbered_amendment"
                continue
        before = text[max(0, start-100):start]
        if kind in _PREFIX:
            operator = re.search(_PREFIX[kind]+r"\s*$", before, re.I)
            if operator and not re.search(r"\bnon\s+$", before[:operator.start()], re.I):
                yield ids, start-len(operator.group()), end, "governing_phrase"
                continue
        if kind in _SUFFIX:
            operator = re.match(r"\s*,?\s*"+_SUFFIX[kind], text[end:], re.I)
            if operator and not re.search(r"\b(?:dell['’]|del|della|of|to)\s*$", before, re.I):
                yield ids, start, end+operator.end(), "operative_clause"


def _legal_basis(text, pattern):
    """Match one governing EU instrument and its explicit enabling article."""
    for match in pattern.finditer(text):
        intro = re.search(r"\bHaving regard to\s+$", text[:match.start()], re.I)
        if not intro:
            continue
        clause = re.match(
            r"(?:(?!\b(?:Regulation|Decision|Directive|Having regard|Whereas)\b)[^.;\n]){0,500}?"
            r",\s*and in particular Article\s+(\d+[a-z]?)\b(?:\(\w+\))*(?:\s+thereof)?",
            text[match.end():], re.I)
        if clause:
            yield [clause[1]], intro.start(), match.end()+clause.end(), "enabling_article"


def documentary_routes(split, maps, pending, *, preambles=None):
    """Require exact membership for each split endpoint and preserve all evidence."""
    endpoint = _article_endpoint(split)
    routes, records = {}, {}
    for edge in pending:
        src, dst, kind = key = (edge.src_slug, edge.dst_slug, edge.type)
        pattern = _act_pattern(dst)
        if pattern is None or kind == "IMPLEMENTED_BY":
            continue
        # A formal enabling clause takes priority over operational cross-references.
        # A preamble cannot identify the originating block of a split act.
        preamble = (preambles or {}).get(src, "")
        basis = list(_legal_basis(preamble, pattern)) if kind == "BASED_ON" and src not in split["splits"] else []
        articles = [{"id": None, "txt": preamble}] if basis else maps.get(src, [])
        for article in articles:
            article_id = None if basis else str(article["id"])
            source = endpoint(src, article_id)
            if not source:
                continue
            text = article["txt"]
            for ids, start, end, rule in basis or _references(text, pattern, kind, dst.startswith("3")):
                for target_id in ids:
                    target = endpoint(dst, target_id)
                    if not target:
                        continue
                    record = dict(source_act=src, source_article=article_id, target_act=dst,
                                  target_article=target_id, type=kind, quote=text[start:end],
                                  rule=rule, source_section="preamble" if basis else "article",
                                  start_char=start, end_char_exclusive=end)
                    identifier = "auto_"+hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
                    records[identifier] = record
                    routes.setdefault(key, []).append(dict(
                        source=source, target=target, type=kind, family=edge.family,
                        w=float(edge.w), resolved_by="documentary_match", evidence_ids=[identifier]))
    return routes, records
