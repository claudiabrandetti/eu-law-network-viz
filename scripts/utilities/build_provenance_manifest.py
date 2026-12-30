"""Build immutable snapshot files and SHA-256 provenance manifests."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd


from scripts import ROOT
from scripts.utilities.archive_io import open_archive, relative_name, archive_files
PROCUREMENT = ROOT / "data" / "snapshots" / "appalti_it"
PROVENANCE = ROOT / "data" / "provenance"
EU_SNAPSHOTS = ROOT / "data" / "snapshots" / "2026-04" / "eurlex"
DECLARED_RETRIEVAL_MONTH = "2026-04"
EXCLUDED_ACTS = {"dm_154_2017"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def first_match(pattern: str, text: str) -> str:
    match = re.search(pattern, text, re.IGNORECASE)
    return match.group(1) if match else ""


def act_from_filename(path: Path) -> tuple[str, str]:
    stem = path.stem
    if "_art_" in stem:
        act, article = stem.split("_art_", 1)
        return act, article
    return stem, ""


def build_eu_snapshots() -> list[Path]:
    source = pd.read_csv(
        PROCUREMENT / "nodes_texts_eu_appalti.csv", dtype={"celex": str}
    )
    EU_SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for row in source.to_dict("records"):
        celex = str(row["celex"])
        payload = {
            "celex": celex,
            "title": row.get("titolo", ""),
            "source": "EUR-Lex",
            "declared_retrieval_month": DECLARED_RETRIEVAL_MONTH,
            "full_text": row.get("full_text", ""),
            "segments": json.loads(row.get("segments", "[]") or "[]"),
        }
        path = EU_SNAPSHOTS / f"{celex}.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != payload:
                raise ValueError(f"Archived EU snapshot differs from current cache: {path}")
        else:
            path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        paths.append(path)
    return paths


def build_manifest() -> pd.DataFrame:
    urn_map: dict[str, str] = {}
    nodes = pd.read_csv(PROCUREMENT / "nodes_it.csv", dtype=str)
    for row in nodes.to_dict("records"):
        urn_map[str(row.get("Id", row.get("id", "")))] = str(row.get("urn", ""))

    rows: list[dict[str, object]] = []
    for path in sorted((PROCUREMENT / "raw").glob("*.html")):
        text = path.read_text(encoding="utf-8", errors="replace")
        act, article = act_from_filename(path)
        rows.append(
            {
                "relative_path": path.relative_to(ROOT).as_posix(),
                "source": "Normattiva",
                "act_id": act,
                "article_id": article,
                "official_identifier": urn_map.get(act, ""),
                "celex": "",
                "publication_date": first_match(
                    r"dataPubblicazioneGazzetta(?:=|%3D)(\d{4}-\d{2}-\d{2})",
                    text,
                ),
                "redaction_code": first_match(
                    r"codiceRedazionale(?:=|%3D)([A-Z0-9]+)", text
                ),
                "source_version": first_match(r"art\.versione=(\d+)", text),
                "declared_retrieval_month": DECLARED_RETRIEVAL_MONTH,
                "included_in_final_corpus": act not in EXCLUDED_ACTS,
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )

    for path in build_eu_snapshots():
        celex = path.stem
        rows.append(
            {
                "relative_path": path.relative_to(ROOT).as_posix(),
                "source": "EUR-Lex",
                "act_id": celex,
                "article_id": "",
                "official_identifier": celex,
                "celex": celex,
                "publication_date": "",
                "redaction_code": "",
                "source_version": "consolidated text stored in repository",
                "declared_retrieval_month": DECLARED_RETRIEVAL_MONTH,
                "included_in_final_corpus": True,
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    return pd.DataFrame(rows)


def verify_archive(folder):
    """Verify all immutable archive files against the exact-byte manifest."""
    folder = open_archive(folder)
    expected = json.loads((folder / "archive_manifest.json").read_bytes())
    actual = {relative_name(p, folder): sha256(p)
              for p in sorted(archive_files(folder), key=str) if p.is_file()
              and p.name != "archive_manifest.json"}
    if actual != expected:
        raise ValueError(f"Classification archive changed: {folder.name}")
    return expected


def text_hash(path):
    """Normalize checkout line endings for the study input inventory."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def inventory(folder):
    return {p.relative_to(ROOT).as_posix(): text_hash(p)
            for p in sorted(archive_files(folder), key=str) if p.is_file()}


def historical_inventory(folder=ROOT / "data/archives/historical"):
    """Retain the original logical manifest keys after lossless ZIP migration."""
    archive = open_archive(folder)
    return {f"data/classifications/{relative_name(p, archive)}": text_hash(p)
            for p in sorted(archive_files(archive), key=str) if p.is_file()}


def portable_evidence(source, destination):
    """Import reviewed ledgers using verified repository paths or article IDs."""
    table = pd.read_csv(source, dtype=str, keep_default_na=False)
    for i, row in table.iterrows():
        name = row.source_file.replace(chr(92), "/").split("/")[-1]
        if not name.endswith((".html", ".csv")):
            continue
        if name.endswith(".html"):
            path = PROCUREMENT / "raw" / name
        elif name == "edges_eu_it.csv":
            path = PROCUREMENT / name
        else:
            path = PROVENANCE / "procurement" / (
                "initial_edges_it_internal.csv" if name == "edges_it_internal.csv" else name)
        if sha256(path) != row.source_file_sha256:
            raise ValueError(f"Evidence source mismatch for {name}")
        table.at[i, "source_file"] = path.relative_to(ROOT).as_posix()
    table.to_csv(destination, index=False)


def main():
    PROVENANCE.mkdir(parents=True, exist_ok=True)
    build_manifest().to_csv(PROVENANCE / "source_manifest_sha256.csv", index=False)
    inputs = {name: digest for name, digest in inventory(ROOT / "data/snapshots").items()
              if not name.startswith("data/snapshots/institutional_alignment/")}
    inputs.update(inventory(PROVENANCE / "procurement"))
    # Preserve the historical manifest key and the exact prompt used by the archive.
    inputs["prompts/classification.txt"] = text_hash(ROOT / "prompts/classification_gpt41mini_v1.txt")
    for name, records in [("study_inputs", inputs),
                          ("classifications", historical_inventory())]:
        (PROVENANCE / f"{name}.json").write_text(
            json.dumps(records, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
