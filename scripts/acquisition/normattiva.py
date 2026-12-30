"""Normattiva navigation and text extraction, shared by notebook 00 and the study."""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from urllib.parse import parse_qsl

from bs4 import BeautifulSoup


@dataclass(frozen=True)
class Page:
    number: int
    suffix: int
    part: int
    version: str
    label: str
    query: str

    def filename(self, slug):
        suffix = f"_sub{self.suffix}" if self.suffix != 1 else ""
        part = f"_part{self.part}" if self.part != 1 else ""
        return f"{slug}_art_{self.number:03d}{suffix}{part}.html"

    @property
    def article(self):
        return "art" + re.sub(r"\s+", "", self.label.split("(")[0])


def article_pages(html):
    """Keep the first listed version of each body article and all its pages."""
    groups = defaultdict(dict)
    versions = {}
    for link in BeautifulSoup(re.sub(r"^<\?xml[^>]+>", "", html), "html.parser").select("a.numero_articolo"):
        match = re.search(r"showArticle\('/atto/caricaArticolo\?([^']+)'", link.get("onclick", ""))
        if not match:
            continue
        query = match[1].rstrip("&")
        params = dict(parse_qsl(query))
        if params.get("art.flagTipoArticolo") != "0":
            continue
        key = (int(params["art.idArticolo"]), int(params["art.idSottoArticolo"]))
        version = params["art.versione"]
        if versions.setdefault(key, version) != version:
            continue
        part = int(params.get("art.progressivo", 1)) or 1
        page = Page(*key, part, version, link.get_text(strip=True), query)
        groups[key].setdefault(part, page)
    for key, pages in sorted(groups.items()):
        if sorted(pages) != list(range(1, len(pages)+1)):
            raise ValueError(f"Discontinuous Normattiva pages for {key}")
        yield [pages[n] for n in sorted(pages)]


def structured_body(html):
    body = BeautifulSoup(re.sub(r"^<\?xml[^>]+>", "", html), "html.parser").find(class_="bodyTesto")
    if body is None:
        raise ValueError("Missing bodyTesto")
    title = body.find(class_="article-heading-akn")
    content = body.find(class_="art-commi-div-akn") or body.find(class_="art-just-text-akn")
    lead = body.find(class_="article-pre-comma-text-akn")
    if content is None and lead is not None:
        content = lead
    if content is None:
        content = body.find(class_="art_abrogato-akn")
    if content is None:
        raise ValueError("Missing structured article body")
    text = " ".join(content.get_text(" ", strip=True).split())
    if lead is not None and lead is not content:
        prefix = " ".join(lead.get_text(" ", strip=True).split())
        if prefix and not re.fullmatch(r"\(\(\d+\)\)", prefix):
            text = (prefix + " " + text).strip()
    return (title.get_text(" ", strip=True) if title else "", text)


def combine_pages(pages, htmls):
    if not pages or len(pages) != len(htmls) or not all(htmls):
        raise ValueError("Missing article pages")
    if len(set(htmls)) != len(htmls):
        raise ValueError("Repeated Normattiva page")
    parts = [structured_body(html) for html in htmls]
    number = pages[0].label.split("(")[0].strip()
    heading = parts[0][0]
    body = " ".join(text for _, text in parts)
    return dict(id=pages[0].article, numero=number, rubrica=heading,
                testo=f"Art. {number}. {heading}\n{body}",
                n_commi=sum(len(BeautifulSoup(re.sub(r"^<\?xml[^>]+>", "", html), "html.parser").select(".art-comma-div-akn"))
                            for html in htmls))


def source_inventory(directory):
    import pandas as pd
    for act in pd.read_csv(directory / "nodes_it.csv").itertuples():
        slug = act.Id
        html = (directory / "raw" / (slug+".html")).read_text(encoding="utf-8")
        for pages in article_pages(html):
            yield slug, act.urn, pages


def missing_pages(directory, extra):
    """List the exact queries from the source snapshot, including article version."""
    import pandas as pd
    rows = []
    for slug, urn, pages in source_inventory(directory):
        for page in pages:
            name = page.filename(slug)
            if not (directory/"raw"/name).exists() and not (extra/name).exists():
                rows.append(dict(act=slug, article=page.article, part=page.part, version=page.version,
                                 filename=name, urn=urn, query=page.query))
    return pd.DataFrame(rows, columns=["act","article","part","version","filename","urn","query"])


def retrieve_missing(directory, extra):
    """Download only missing public pages. Never overwrite archived source files."""
    import requests
    import time
    extra.mkdir(exist_ok=True, parents=True)
    warmed = set()
    with requests.Session() as session:
        for row in missing_pages(directory, extra).itertuples():
            parent = "https://www.normattiva.it/uri-res/N2Ls?" + row.urn
            if parent not in warmed:
                session.get(parent, timeout=45).raise_for_status()
                warmed.add(parent)
            time.sleep(1)
            res = session.get("https://www.normattiva.it/atto/caricaArticolo?" + row.query,
                              headers={"Referer": parent, "X-Requested-With": "XMLHttpRequest"}, timeout=45)
            res.raise_for_status()
            html = res.content.decode("utf-8")
            structured_body(html)
            with (extra/row.filename).open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(html)
