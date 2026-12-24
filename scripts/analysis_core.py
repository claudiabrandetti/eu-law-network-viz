"""Shared mathematical operations and article-level citation extraction."""
from __future__ import annotations

import json
import hashlib
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


LEVELS = ("L1", "L2", "L3", "L4")
LEVEL_COLUMNS = tuple(f"lamf_{level}" for level in LEVELS)
LEVEL_NAMES = {
    "L1": "Level 1 — Framework principles",
    "L2": "Level 2 — Operational rules",
    "L3": "Level 3 — Supervisory convergence",
    "L4": "Level 4 — Enforcement",
}


def normalized_entropy(values: Iterable[float]) -> float:
    """Return Shannon entropy normalized to [0, 1] for four levels."""
    probabilities = np.asarray(list(values), dtype=float)
    if probabilities.shape != (4,) or not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("Expected four finite nonnegative weights")
    total = float(probabilities.sum())
    if total <= 0:
        raise ValueError("An unassigned article has no entropy")
    probabilities /= total
    epsilon = 1e-9
    entropy = -float(
        np.sum(probabilities * np.log2(probabilities + epsilon))
    )
    result = float(
        np.clip(entropy / math.log2(len(probabilities)), 0.0, 1.0)
    )
    return 0.0 if abs(result) < 1e-15 else result


def provision_token_counts(raw, text: str) -> Counter[str]:
    """Reject invalid spans instead of counting positions outside the target."""
    if __package__:
        from .classification import validated_counts
    else:
        from classification import validated_counts
    return validated_counts(json.loads(raw) if isinstance(raw, str) else raw, text)


def profile(celex, article, counts, fragments):
    total = sum(counts[level] for level in LEVELS)
    if not total:
        return None
    percentages = {f"lamf_{k}": 100 * counts[k] / total for k in LEVELS}
    return dict(celex=celex, articolo_id=article, **percentages, n_tokens_labeled=total,
                n_fragments=fragments, entropy=normalized_entropy(percentages.values()),
                dominant_lamf=max(LEVELS, key=lambda k: counts[k]))


def reaggregate_fragments(units, responses):
    """Require the entire target inventory, including explicit unassigned units."""
    inventory = {unit.id for unit in units}
    if len(inventory) != len(units) or inventory != set(responses):
        raise ValueError("Missing, duplicate or unexpected classification units")
    groups = {}
    for unit in units:
        key = unit.act, unit.article
        groups.setdefault(key, []).append(unit)
    rows = []
    for (act, article), members in groups.items():
        suffixes = [unit.fragment for unit in members]
        if suffixes != [""] and suffixes != [f"_p{i+1}" for i in range(len(members))]:
            raise ValueError(f"Discontinuous fragment sequence for {act} {article}")
        counts = Counter()
        for unit in members:
            counts.update(provision_token_counts(responses[unit.id], unit.text))
        row = profile(act, article, counts, len(members))
        if row is not None:
            rows.append(row)
    if not rows:
        raise ValueError("No scored articles")
    return pd.DataFrame(rows)


def check_articles(articles):
    values = articles.loc[:, LEVEL_COLUMNS].to_numpy(dtype=float)
    if (articles.empty or articles.duplicated(["celex", "articolo_id"]).any()
            or not np.isfinite(values).all() or (values < 0).any()
            or not np.allclose(values.sum(axis=1), 100, rtol=0, atol=1e-8)):
        raise ValueError("Invalid or duplicate article profiles")


def aggregate_acts(
    articles: pd.DataFrame,
    titles: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Aggregate article distributions and entropy to act level."""
    check_articles(articles)
    titles = titles or {}
    rows: list[dict[str, object]] = []
    for celex, group in articles.groupby("celex", sort=True):
        means = {column: float(group[column].mean()) for column in LEVEL_COLUMNS}
        score = normalized_entropy(means.values())
        dominant_counts = group["dominant_lamf"].value_counts()
        dominant_level = max(
            LEVELS, key=lambda level: int(dominant_counts.get(level, 0))
        )
        dominant_share = 100.0 * float(
            dominant_counts.get(dominant_level, 0) / len(group)
        )
        most_hybrid = str(group.loc[group["entropy"].idxmax(), "articolo_id"])
        rows.append(
            {
                "celex": str(celex),
                "hybridity_score": score,
                "hybridity_std": float(group["entropy"].std()),
                "hybridity_max": float(group["entropy"].max()),
                "n_articles": int(len(group)),
                "dominant_lamf": dominant_level,
                "dom": LEVEL_NAMES[dominant_level],
                "dominant_lamf_pct": dominant_share,
                "most_hybrid_article": most_hybrid,
                **means,
                "title": " ".join(str(titles.get(str(celex), str(celex))).split()),
            }
        )
    return pd.DataFrame(rows).sort_values("hybridity_score", ascending=False)


def load_edges(output_dir: Path, *, typed_focal=False) -> pd.DataFrame:
    """Load a domain's act-level edges in the common notebook schema."""
    frames: list[pd.DataFrame] = []
    for name in ("edges_it_internal.csv", "edges_eu_it.csv"):
        path = output_dir / name
        if path.exists() and path.stat().st_size:
            frame = pd.read_csv(path)
            if not frame.empty and {"src_slug", "dst_slug"}.issubset(frame.columns):
                if "type" not in frame:
                    raise ValueError(f"Typed edge column missing from {path}")
                frames.append(frame[["src_slug", "dst_slug", "type", "family", "w"]])

    focal_path = output_dir / "edges_focal.csv"
    if focal_path.exists() and focal_path.stat().st_size:
        frame = pd.read_csv(focal_path)
        if {"Source", "Target"}.issubset(frame.columns):
            # The FDI analysis uses one unit-weight edge per ordered
            # pair. Preserve the underlying types in edges_focal.csv.
            focal = pd.DataFrame(
                {
                    "src_slug": frame["Source"].astype(str),
                    "dst_slug": frame["Target"].astype(str),
                    "type": frame["Type"] if typed_focal else "DIRECTED_PAIR",
                    "family": "ref",
                    "w": 1.0,
                }
            )
            frames.append(focal)

    if not frames:
        return pd.DataFrame(columns=["src_slug", "dst_slug", "type", "family", "w"])
    edges = pd.concat(frames, ignore_index=True)
    keys = ["src_slug", "dst_slug", "type"]
    for _, group in edges.groupby(keys, sort=False):
        if group[["family", "w"]].drop_duplicates().shape[0] != 1:
            raise ValueError(f"Conflicting weights/families for typed edge {group[keys].iloc[0].to_dict()}")
    return edges.drop_duplicates(keys, keep="first").reset_index(drop=True)


def diffuse(
    local_distributions: pd.DataFrame,
    edges: pd.DataFrame,
    restart_weight: float = 0.5,
    weighted: bool = True,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Diffuse L1–L4 distributions through the citation network.

    Rows with outgoing links are normalized to one.  Rows without outgoing
    links remain zero; the transition matrix is therefore row-substochastic.
    Reception edges are reversed, matching notebooks 04 and 05.
    """
    nodes = local_distributions["celex"].astype(str).tolist()
    index = {node: position for position, node in enumerate(nodes)}
    local = local_distributions.loc[:, LEVEL_COLUMNS].to_numpy(dtype=float)
    totals = local.sum(axis=1, keepdims=True)
    if (len(index) != len(nodes) or not 0 <= restart_weight < 1
            or not np.isfinite(local).all() or (local < 0).any() or (totals <= 0).any()):
        raise ValueError("Invalid diffusion inputs")
    local = local / totals

    transition = np.zeros((len(nodes), len(nodes)), dtype=float)
    if "type" in edges.columns and edges.duplicated(["src_slug", "dst_slug", "type"]).any():
        raise ValueError("Duplicate typed edges would multiply diffusion weight")
    for row in edges.itertuples(index=False):
        source = str(row.src_slug)
        target = str(row.dst_slug)
        family = str(getattr(row, "family", "ref"))
        if family == "recep":
            source, target = target, source
        if source not in index or target not in index:
            raise ValueError(f"Unknown diffusion endpoint {source} -> {target}")
        weight = float(getattr(row, "w", 1.0)) if weighted else 1.0
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Invalid edge weight")
        transition[index[source], index[target]] += weight

    row_sums = transition.sum(axis=1, keepdims=True)
    nonzero_rows = row_sums[:, 0] > 0
    transition[nonzero_rows] /= row_sums[nonzero_rows]

    identity = np.eye(len(nodes))
    global_distribution = (1.0 - restart_weight) * np.linalg.solve(
        identity - restart_weight * transition, local
    )
    global_totals = global_distribution.sum(axis=1, keepdims=True)
    global_totals[global_totals == 0] = 1.0
    global_distribution /= global_totals

    rows = []
    for position, celex in enumerate(nodes):
        p_local = local[position]
        p_global = global_distribution[position]
        h_local = normalized_entropy(p_local)
        h_global = normalized_entropy(p_global)
        rows.append(
            {
                "celex": celex,
                "H_local": h_local,
                "H_global": h_global,
                "H_delta": h_global - h_local,
                **{
                    f"lamf_glob_{level}": 100.0 * p_global[offset]
                    for offset, level in enumerate(LEVELS)
                },
            }
        )
    return pd.DataFrame(rows), transition


def block_hybridity(articles: pd.DataFrame) -> float:
    if articles.empty:
        return 0.0
    return normalized_entropy(articles.loc[:, LEVEL_COLUMNS].sum(axis=0))


def deterministic_partition(
    articles: pd.DataFrame,
    min_block: int = 4,
    min_improvement: float = 0.30,
) -> dict[str, object] | None:
    """Run the deterministic pre-validation splitting rule from notebook 05."""
    if articles.empty:
        return None
    check_articles(articles)
    frame = articles.copy()
    frame["dom"] = frame.loc[:, LEVEL_COLUMNS].idxmax(axis=1).str.replace(
        "lamf_", "", regex=False
    )
    before = block_hybridity(frame)

    l1 = frame.loc[frame["dom"].eq("L1")]
    l23 = frame.loc[frame["dom"].isin(["L2", "L3"])]
    l4 = frame.loc[frame["dom"].eq("L4")]
    if len(l4) >= min_block and len(l23) >= min_block:
        raw_blocks = [("L1", l1), ("L23", l23), ("L4", l4)]
    else:
        raw_blocks = [("L1", l1), ("L234", pd.concat([l23, l4]))]

    blocks: list[tuple[str, pd.DataFrame]] = []
    pending: tuple[str, pd.DataFrame] | None = None
    for label, block in raw_blocks:
        if block.empty:
            continue
        if pending is not None:
            pending_label, pending_frame = pending
            block = pd.concat([pending_frame, block])
            label = pending_label
            pending = None
        if len(block) < min_block:
            if blocks:
                previous_label, previous_frame = blocks[-1]
                blocks[-1] = (previous_label, pd.concat([previous_frame, block]))
            else:
                pending = (label, block)
        else:
            blocks.append((label, block))
    if pending is not None:
        if blocks:
            previous_label, previous_frame = blocks[-1]
            blocks[-1] = (previous_label, pd.concat([previous_frame, pending[1]]))
        else:
            blocks.append(pending)
    if len(blocks) <= 1:
        return None

    total = sum(len(block) for _, block in blocks)
    after = sum(
        len(block) * block_hybridity(block) / total for _, block in blocks
    )
    improvement = (before - after) / before if before > 0 else 0.0
    if improvement < min_improvement:
        return None
    return {
        "H_before": before,
        "H_after": after,
        "delta_H": before - after,
        "H_improvement": improvement,
        "n_blocks": len(blocks),
        "block_entropies": [block_hybridity(block) for _, block in blocks],
        "blocks": [
            {"partition_key": label,
             "article_ids": block["articolo_id"].astype(str).tolist(),
             "n_articles": int(len(block)),
             "H_block": block_hybridity(block),
             "lamf_avg": {level: float(block[f"lamf_{level}"].mean()) for level in LEVELS}}
            for label, block in blocks
        ],
    }


def extract_article_mentions(results: list[dict], citation_patterns: list,
                             urn_to_slug: dict[str, str]) -> pd.DataFrame:
    """Preserve each text occurrence before any act-pair projection in notebook 00."""
    rows = []
    for result in results:
        source = str(result["slug"])
        for article in result.get("articoli", []):
            article_id = str(article.get("identificatore", article.get("id", "")))
            text = str(article.get("testo", ""))
            for pattern, kind in citation_patterns:
                for match in pattern.finditer(text):
                    number, year = match.group(1).strip(), match.group(2).strip()
                    if not year.isdigit() or not (1948 <= int(year) <= 2025):
                        continue
                    urn = f"urn:nir:stato:{kind}:{year};{number}"
                    target = urn_to_slug.get(urn)
                    if not target or target == source:
                        continue
                    quote = " ".join(text[max(0, match.start()-120):match.end()+120].split())
                    span_hash = hashlib.sha256(quote.casefold().encode("utf-8")).hexdigest()
                    evidence_id = hashlib.sha256(
                        f"{source}|{article_id}|{match.start()}|{target}|{span_hash}".encode("utf-8")
                    ).hexdigest()[:24]
                    rows.append({"evidence_id": evidence_id, "source_act": source,
                                 "source_article": article_id,
                                 "source_locator": f"{article_id}:char{match.start()}-{match.end()}",
                                 "target_act": target, "target_locator": "",
                                 "quote": quote, "normalized_span_hash": span_hash,
                                 "source_file": str(result.get("fonte_file", "")),
                                 "candidate_type": "", "status": "untyped_extracted",
                                 "provenance": "article_text_extraction"})
    return pd.DataFrame(rows).drop_duplicates("evidence_id") if rows else pd.DataFrame()



def evaluate_partitions(articles, acts, h_threshold=0.35, min_articles=8,
                        min_block=4, min_improvement=0.30):
    """Use one eligibility rule and the original act population for all settings."""
    candidates, accepted = set(), {}
    for act in acts.itertuples(index=False):
        if act.hybridity_score < h_threshold or act.n_articles < min_articles:
            continue
        candidates.add(act.celex)
        proposal = deterministic_partition(articles.loc[articles.celex == act.celex],
                                           min_block, min_improvement)
        if proposal is not None:
            accepted[act.celex] = proposal
    before = float(acts.hybridity_score.mean())
    after = float(np.mean([accepted.get(r.celex, {}).get("H_after", r.hybridity_score)
                           for r in acts.itertuples(index=False)]))
    reduction = (before - after) / before if before else None
    return candidates, accepted, before, after, reduction
