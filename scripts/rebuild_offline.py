"""Reproduce the study from validated responses without external access."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from analysis_core import (LEVELS, LEVEL_COLUMNS, aggregate_acts,
                           evaluate_partitions, diffuse, load_edges,
                           reaggregate_fragments)
from classification import Config, ROOT, CACHE, OUTPUT_OVERRIDES, validated_units
from build_provenance_manifest import text_hash, inventory
from corpus import PROC, FDI, INPUTS, read_sources, targets, inference_units, MAX_UNIT_WORDS, procurement_targets
from post_split_routing import act_of, deduplicate_edges, documentary_routes
from build_public import build_public
from sensitivity_analysis import run_sensitivity


def verify_inputs(domain=None):
    """Verify one corpus independently, or all study inputs for a joint rebuild."""
    manifest = json.loads((ROOT / "data/provenance/study_inputs.json").read_text())
    if domain is not None:
        if domain not in (PROC, FDI):
            raise ValueError(f"Unknown study domain: {domain}")
        manifest = {name: digest for name, digest in manifest.items()
                    if name.startswith(f"data/snapshots/{domain}/")
                    or name.startswith("prompts/")
                    or (domain == PROC and name.startswith(("data/provenance/", "data/snapshots/2026-04/")))
                    or name == f"data/snapshots/{domain}.csv"
                    or (domain == PROC and name.startswith("data/snapshots/normattiva/"))}
        if not any(name.startswith(f"data/snapshots/{domain}/") for name in manifest):
            raise ValueError(f"No study inputs for {domain}")
    for name, expected in manifest.items():
        if text_hash(ROOT / name) != expected:
            raise ValueError(f"Fixed study input changed: {name}")
    return manifest


def heatmap_item(row, text, spans):
    vals = [row[c] for c in LEVEL_COLUMNS]
    words = text.split()
    provisions = [{**s, "label": s["label"].replace("level_", "L")} for s in spans]
    evidence = [{"testo": " ".join(words[s["start"]-1:s["end"]])[:200],
                 "layer": s["label"], "motivo": s["reason"]} for s in provisions if s["label"] in LEVELS]
    return dict(id=row["articolo_id"], vals=vals, H=row["entropy"], H_lamf=row["entropy"],
                lamf=dict(zip(LEVELS, vals)), ev=evidence, txt=text, provisions=provisions)


def verified_profiles(domain, cache, config, *, strict=False):
    sources = targets(domain)
    units = inference_units(sources)
    responses, failed, missing = {}, defaultdict(list), []
    resolutions = []
    for u, spans, row, error in validated_units(units, cache, config, strict=strict):
        resolutions.append(row)
        if spans is not None:
            responses[u.id] = spans
        elif row["original_status"] == "invalid":
            failed[u.act, u.article].append(f"{u.id}: {error}")
        else:
            missing.append(u.id)
    if missing:
        raise ValueError(f"{domain}: {len(missing)} missing or API errors, including {missing[:3]}")
    failures = [dict(celex=act, article_id=article, reason=" | ".join(errors))
                for (act, article), errors in failed.items()]
    units = [u for u in units if (u.act, u.article) not in failed]
    responses = {u.id: responses[u.id] for u in units}
    articles = reaggregate_fragments(units, responses)
    articles.attrs["failures"] = failures
    articles.attrs["resolutions"] = resolutions
    spans, offsets, entries = defaultdict(list), Counter(), defaultdict(list)
    for u in units:
        key = (u.act, u.article)
        spans[key].extend({**s, "start": s["start"]+offsets[key], "end": s["end"]+offsets[key]}
                          for s in responses[u.id])
        offsets[key] += len(u.text.split())
    originals = {(u.act, u.article): u.text for u in sources}
    for row in articles.to_dict("records"):
        key = (row["celex"], row["articolo_id"])
        if offsets[key] != len(originals[key].split()):
            raise ValueError(f"Fragment count mismatch: {key}")
        entries[key[0]].append(heatmap_item(row, originals[key], spans[key]))
    return articles, entries


def induced_edges(edges, acts):
    ids = set(acts.celex)
    keep = edges.src_slug.isin(ids) & edges.dst_slug.isin(ids)
    return edges[keep].copy(), edges[~keep].copy()


def calculate(domain, cache=CACHE, config=Config(), *, strict=False):
    articles, maps = verified_profiles(domain, cache, config, strict=strict)
    acts = aggregate_acts(articles)
    sources = targets(domain)
    inventory = Counter(u.act for u in sources)
    failures = Counter(r["celex"] for r in articles.attrs["failures"])
    acts["n_unassigned"] = acts.celex.map(inventory) - acts.n_articles
    acts["n_failed"] = acts.celex.map(failures)
    acts["n_unassigned"] -= acts.n_failed
    edges, _ = induced_edges(load_edges(INPUTS / domain), acts)
    diffusion, _ = diffuse(acts, edges)
    acts = acts.merge(diffusion[["celex", "H_global"]], validate="one_to_one")
    return articles, acts, edges, diffusion, maps


def partitions(articles, acts, maps):
    candidates, accepted, before, after, reduction = evaluate_partitions(articles, acts)
    rows = []
    for act in acts.itertuples():
        eligible = act.celex in candidates
        proposal = accepted.get(act.celex)
        if proposal:
            proposal["celex"] = act.celex
            for block in proposal["blocks"]:
                block["block_id"] = act.celex+"__"+block["partition_key"]
                block["heatmap"] = [h for h in maps.get(act.celex, []) if h["id"] in block["article_ids"]]
        rows.append(dict(celex=act.celex, eligible=eligible, n_articles_reali=act.n_articles,
                         outcome="accepted" if proposal else ("rejected" if eligible else "not_eligible"),
                         H_before=act.hybridity_score,
                         **{k: (proposal or {}).get(k) for k in ("H_after","delta_H","H_improvement","n_blocks")}))
    meta = dict(H_local_before=before, H_local_after=after,
                H_local_improvement=reduction,
                H_global_before=float(acts.H_global.mean()), n_split=len(accepted),
                n_acts_before=len(acts), n_analytic_articles=len(articles),
                n_acts_after=len(acts)-len(accepted)+sum(p["n_blocks"] for p in accepted.values()))
    return dict(meta=meta, splits=accepted), pd.DataFrame(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)+"\n",
                    encoding="utf-8", newline="\n")


def route_network(split, acts, edges, maps, *, unit_pairs=False, preambles=None):
    """Report coverage on typed relations before projecting diffusion pairs."""
    intact = set(acts.celex) - set(split["splits"])
    routes, pending, missing = [], [], []
    for r in edges.itertuples():
        if {r.src_slug, r.dst_slug} <= intact:
            routes.append(dict(source=r.src_slug, target=r.dst_slug, type=r.type,
                               family=r.family, w=float(r.w), resolved_by="unchanged_unsplit"))
        else:
            pending.append(r)
    recovered, records = documentary_routes(split, maps, pending, preambles=preambles)
    split["documentary_evidence"] = records
    for r in pending:
        key = (r.src_slug, r.dst_slug, r.type)
        if key in recovered:
            routes.extend(recovered[key])
            continue
        reason = ("No article-level transposition concordance" if r.type == "IMPLEMENTED_BY"
                  else "No supported clause localizes all required split endpoints")
        missing.append(dict(source_act=r.src_slug, target_act=r.dst_slug, type=r.type, reason=reason))
    routes = deduplicate_edges(routes)
    represented = {(act_of(e["source"]), act_of(e["target"]), e["type"]) for e in routes}
    if len(represented) + len(missing) != len(edges):
        raise ValueError("Inconsistent original relation counts")
    nodes = acts.loc[acts.celex.isin(intact), ["celex", *LEVEL_COLUMNS]].to_dict("records")
    blocks = [b for p in split["splits"].values() for b in p["blocks"]]
    nodes.extend(dict(celex=b["block_id"], **{"lamf_"+k:v for k,v in b["lamf_avg"].items()}) for b in blocks)
    post = pd.DataFrame(routes, columns=["source","target","type","family","w"]).rename(
        columns={"source":"src_slug","target":"dst_slug"})
    if unit_pairs:
        post = post.drop_duplicates(["src_slug","dst_slug"]).assign(w=1.0, family="ref", type="DIRECTED_PAIR")
    isolated = {n["celex"] for n in nodes} - set(post.src_slug) - set(post.dst_slug)
    split["meta"].update(n_isolated=len(isolated), routing="automatic",
                         n_pairs_after=len(post.drop_duplicates(["src_slug","dst_slug"])),
                         relation_coverage=len(represented)/len(edges) if len(edges) else None)
    scores = diffuse(pd.DataFrame(nodes), post)[0].set_index("celex")
    for block in blocks:
        score = scores.loc[block["block_id"]]
        block.update(H_global=float(score.H_global),
                     lamf_glob={k:float(score["lamf_glob_"+k]) for k in LEVELS})
    split.update(edges_after=routes, unresolved_edges=missing,
                 post_scores=scores.reset_index().to_dict("records"))
    split["meta"].update(H_global_after=float(scores.H_global.mean()), n_unresolved_edges=len(missing),
                         n_edges_after_resolved=len(routes), n_edges_before=len(edges),
                         n_original_relations_represented=len(represented),
                         post_network_complete=not missing)
    return routes


def export_domain(stage, domain, result):
    articles, acts, edges, diffusion, maps = result
    split, rows = partitions(articles, acts, maps)
    folder = stage/"data/output"/domain
    out = folder/"reaggregated"
    out.mkdir(parents=True, exist_ok=True)
    catalog = pd.DataFrame({"celex": sorted({u.act for u in read_sources(domain)[0]})})
    write_json(folder/"classification_audit.json", articles.attrs["resolutions"])
    if domain == PROC:
        _, ledger = procurement_targets(read_sources(PROC)[0])
        ledger.to_csv(folder/"source_article_status.csv", index=False)
        catalog["n_notice_only"] = catalog.celex.map(
            ledger.loc[ledger.deterministic_label.eq("unassigned"), "target"]
            .str.split("__").str[0].value_counts()).fillna(0).astype(int)
    pd.DataFrame(articles.attrs["failures"], columns=["celex","article_id","reason"]).to_csv(
        folder/"failed_articles.csv", index=False)
    _, excluded = induced_edges(load_edges(INPUTS / domain), acts)
    excluded.to_csv(folder/"excluded_diffusion_edges.csv", index=False)
    catalog["scored"] = catalog.celex.isin(acts.celex)
    catalog.to_csv(folder/"act_status.csv", index=False)
    for table, path in [(articles,out/"nodes_lamfalussy_byarticle.csv"),(acts,out/"nodes_hybridity_byarticle.csv"),
                        (rows,out/"splitting_byarticle.csv"),(acts,folder/"nodes_hybridity.csv"),
                        (diffusion,folder/"nodes_diffusion.csv"),(edges,folder/"diffusion_edges.csv")]:
        table.to_csv(path, index=False)
    typed = induced_edges(load_edges(INPUTS/domain, typed_focal=True), acts)[0] if domain == FDI else edges
    preambles = {}
    if domain == FDI:
        source = pd.read_csv(ROOT/"data/snapshots"/f"{domain}.csv", usecols=["Id", "preamble"],
                             dtype=str, keep_default_na=False)
        preambles = source.set_index("Id", verify_integrity=True).preamble.to_dict()
    route_network(split, acts, typed, maps, unit_pairs=domain == FDI, preambles=preambles)
    pd.DataFrame(split["unresolved_edges"], columns=["source_act","target_act","type","reason"]).to_csv(
        folder/"unresolved_edges.csv", index=False)
    if maps:
        write_json(folder/"heatmaps.json", maps)
    write_json(folder/"splits.json", split)
    return {**split["meta"], "excluded_edges":len(excluded), "article_mean_shares":articles[list(LEVEL_COLUMNS)].mean().to_dict()}


def render_figures(stage):
    folder = stage / "figures"
    folder.mkdir(exist_ok=True)
    for script in sorted((ROOT / "figures").glob("fig_4_*.py")):
        dest = folder / script.name
        shutil.copyfile(script, dest)
        subprocess.run([sys.executable, "-B", "-X", "utf8", str(dest)], check=True)


def rebuild(stage, cache=CACHE, figures=True, domains=(PROC, FDI), config=Config()):
    """Write a fresh reproducibility bundle. A single-domain run is also supported."""
    stage = Path(stage).resolve()
    if stage.exists() and any(stage.iterdir()):
        raise FileExistsError("Use an empty stage")
    if tuple(domains) not in ((PROC,), (FDI,), (PROC, FDI)):
        raise ValueError("Select one study corpus or both in study order")
    inputs = verify_inputs(domains[0] if len(domains) == 1 else None)
    if Path(cache).resolve() == CACHE.resolve():
        expected = json.loads((ROOT / "data/provenance/classifications.json").read_text())
        if inventory(CACHE) != expected:
            raise ValueError("Classification archive changed")
    summary = {}
    for domain in domains:
        result = calculate(domain, cache, config)
        summary[domain] = export_domain(stage, domain, result)
    output = stage / "data/output"
    run_sensitivity(output, domains)
    if PROC in domains:
        if figures:
            render_figures(stage)
        build_public(stage)
    write_json(output / "inference.json", dict(config=vars(config), output_overrides=OUTPUT_OVERRIDES,
                                               prompt_sha256=inputs["prompts/classification.txt"],
                                               max_unit_words=MAX_UNIT_WORDS))
    write_json(output / "run.json", dict(mode="verified", inputs=inputs, results=summary))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--verified-cache", type=Path, default=CACHE)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--domain", choices=(PROC, FDI))
    args = parser.parse_args()
    domains = (args.domain,) if args.domain else (PROC, FDI)
    print(json.dumps(rebuild(args.stage, args.verified_cache, not args.no_figures, domains), indent=2))
