"""Reproduce the study from validated responses without external access."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from scripts.analysis.analysis_core import (LEVELS, LEVEL_COLUMNS, aggregate_acts,
                           evaluate_partitions, diffuse, load_edges,
                           reaggregate_fragments)
from scripts.classification.classification import (Config, ROOT, CACHE, OUTPUT_OVERRIDES, validated_units,
                            inspect_spans, unassigned_summary, prompt_text)
from scripts.utilities.build_provenance_manifest import text_hash, historical_inventory
from scripts.acquisition.corpus import PROC, FDI, INPUTS, read_sources, targets, inference_units, MAX_UNIT_WORDS, procurement_targets
from scripts.analysis.post_split_routing import act_of, deduplicate_edges, documentary_routes
from scripts.utilities.build_public import build_public
from scripts.analysis.sensitivity_analysis import run_sensitivity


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
        path = ROOT / ("prompts/classification_gpt41mini_v1.txt"
                       if name == "prompts/classification.txt" else name)
        if text_hash(path) != expected:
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


def read_bundle_file(bundle, manifest, name):
    data = (bundle / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest["files"].get(name):
        raise ValueError(f"Classification bundle file changed: {name}")
    return data


def open_qwen_bundle(root, domains):
    manifest = json.loads((root / "provenance.json").read_bytes())
    prompt_hash = hashlib.sha256(prompt_text().encode()).hexdigest()
    if (manifest["version"] != "qwen-phase0f2-consolidation-v1"
            or any(manifest["domains"][domain]["prompt_sha256"] != prompt_hash for domain in domains)):
        raise ValueError("Qwen bundle version or prompt identity mismatch")
    return root, manifest


def verified_coverage(domain, coverage, articles):
    counts = coverage["counts"]
    if (not coverage["recovery_requests_complete"] or coverage["pending_recovery_units"]
            or counts["assigned_words"] != int(articles.n_tokens_labeled.sum())
            or counts["evaluable_articles"] != len(articles)
            or counts.get("unresolved_articles", 0) != len(articles.attrs["failures"])):
        raise ValueError(f"{domain}: analysis disagrees with consolidated coverage")
    return counts


def consolidated_responses(bundle, manifest, domain, units):
    data = read_bundle_file(bundle, manifest, f"{domain}/classifications.jsonl")
    resolved = []
    for unit, line in zip(units, data.splitlines(), strict=True):
        row = json.loads(line)
        article = f"{unit.act}__{unit.article}"
        if (row["unit"], row["article_id"]) != (unit.id, article):
            raise ValueError(f"Consolidated classification does not match unit {unit.id}")
        spans = row.pop("spans")
        words = len(unit.text.split())
        metrics = inspect_spans(spans, words)
        if (any(row[key] != metrics[key] for key in ("words", "assigned", "unassigned", "missing"))
                or (spans is not None and metrics["errors"])
                or row["resolved_words"] != (words if spans is not None else 0)):
            raise ValueError(f"Invalid consolidated classification for {unit.id}")
        resolved.append((unit, spans, row, row["error"]))
    excluded = {row["article_id"] for _, spans, row, _ in resolved if spans is None}
    if any(row["article_excluded"] is not (row["article_id"] in excluded) for _, _, row, _ in resolved):
        raise ValueError(f"{domain}: inconsistent article exclusions")
    return resolved


def verified_profiles(domain, cache, config, *, strict=False, prompt_version="gpt41mini_v1",
                      bundle=None, resolved=None):
    sources = targets(domain)
    units = inference_units(sources)
    responses, failed, missing = {}, defaultdict(list), []
    resolutions = []
    if resolved is None:
        resolved = (consolidated_responses(*bundle, domain, units) if bundle is not None else
                    validated_units(units, cache, config, strict=strict, prompt_version=prompt_version))
    for u, spans, row, error in resolved:
        resolutions.append(row)
        if spans is not None:
            responses[u.id] = spans
        elif row.get("article_excluded") or row["original_status"] == "invalid":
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


def calculate(domain, cache=CACHE, config=Config(), *, strict=False, prompt_version="gpt41mini_v1",
              bundle=None, resolved=None):
    articles, maps = verified_profiles(domain, cache, config, strict=strict, prompt_version=prompt_version,
                                       bundle=bundle, resolved=resolved)
    return calculate_network(domain, articles, maps)


def calculate_network(domain, articles, maps, *, cohort=None):
    """Use the same act profiles and graph on native or matched article sets."""
    if cohort is not None:
        articles = articles.loc[[key in cohort for key in zip(articles.celex, articles.articolo_id)]].copy()
        if len(articles) != len(cohort):
            raise ValueError(f"{domain}: matched cohort contains an unscored article")
        articles.attrs["failures"] = []
        maps = {act: [item for item in entries if (act, item["id"]) in cohort]
                for act, entries in maps.items() if any((act, item["id"]) in cohort for item in entries)}
        inventory = Counter(act for act, _ in cohort)
    else:
        inventory = Counter(u.act for u in targets(domain))
    acts = aggregate_acts(articles)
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


def summarize_domain(domain, result):
    articles, acts, edges, diffusion, maps = result
    split, rows = partitions(articles, acts, maps)
    _, excluded = induced_edges(load_edges(INPUTS / domain), acts)
    typed = induced_edges(load_edges(INPUTS/domain, typed_focal=True), acts)[0] if domain == FDI else edges
    preambles = {}
    if domain == FDI:
        source = pd.read_csv(ROOT/"data/snapshots"/f"{domain}.csv", usecols=["Id", "preamble"],
                             dtype=str, keep_default_na=False)
        if not source.Id.is_unique:
            raise ValueError("Duplicate FDI preamble source")
        preambles = source.set_index("Id").preamble.to_dict()
    route_network(split, acts, typed, maps, unit_pairs=domain == FDI, preambles=preambles)
    summary = {**split["meta"], "excluded_edges": len(excluded),
               "article_mean_shares": articles[list(LEVEL_COLUMNS)].mean().to_dict()}
    return split, rows, excluded, summary


def export_domain(stage, domain, result, *, analysis=None, output_dir=None):
    articles, acts, edges, diffusion, maps = result
    split, rows, excluded, metrics = summarize_domain(domain, result) if analysis is None else analysis
    folder = (output_dir or stage / "data/output") / domain
    out = folder/"reaggregated"
    out.mkdir(parents=True, exist_ok=True)
    catalog = pd.DataFrame({"celex": sorted({u.act for u in read_sources(domain)[0]})})
    write_json(folder/"classification_audit.json", articles.attrs["resolutions"])
    summary = unassigned_summary(articles.attrs["resolutions"])
    summary["scope"] = ("Successfully resolved inference units, including units in failed articles; "
                        "excludes whole-article deterministic source notices")
    if domain == PROC:
        _, ledger = procurement_targets(read_sources(PROC)[0])
        notices = ledger.loc[ledger.deterministic_label.eq("unassigned")]
        summary["whole_article_notices"] = dict(articles=len(notices),
                                                 source_notice_words=int(notices.source_notice.str.split().str.len().sum()))
        ledger.to_csv(folder/"source_article_status.csv", index=False)
        catalog["n_notice_only"] = catalog.celex.map(
            ledger.loc[ledger.deterministic_label.eq("unassigned"), "target"]
            .str.split("__").str[0].value_counts()).fillna(0).astype(int)
    write_json(folder/"unassigned_diagnostics.json", summary)
    pd.DataFrame(articles.attrs["failures"], columns=["celex","article_id","reason"]).to_csv(
        folder/"failed_articles.csv", index=False)
    excluded.to_csv(folder/"excluded_diffusion_edges.csv", index=False)
    catalog["scored"] = catalog.celex.isin(acts.celex)
    catalog.to_csv(folder/"act_status.csv", index=False)
    for table, path in [(articles,out/"nodes_lamfalussy_byarticle.csv"),
                        (rows,out/"splitting_byarticle.csv"),(acts,folder/"nodes_hybridity.csv"),
                        (diffusion,folder/"nodes_diffusion.csv"),(edges,folder/"diffusion_edges.csv")]:
        table.to_csv(path, index=False)
    pd.DataFrame(split["unresolved_edges"], columns=["source_act","target_act","type","reason"]).to_csv(
        folder/"unresolved_edges.csv", index=False)
    if maps:
        write_json(folder/"heatmaps.json", maps)
    write_json(folder/"splits.json", split)
    return metrics


def render_figures(stage, *, model):
    folder = stage / "figures"
    folder.mkdir(exist_ok=True)
    for script in sorted((ROOT / "figures").glob("fig_4_*.py")):
        dest = folder / script.name
        shutil.copyfile(script, dest)
        subprocess.run([sys.executable, "-B", "-X", "utf8", str(dest)], check=True,
                       env={**__import__("os").environ, "FIGURE_MODEL": model,
                            "FIGURE_DATA_DIR": str((stage / "data/output/appalti_it").resolve())})


def rebuild(stage, cache=CACHE, figures=True, domains=(PROC, FDI), config=Config(),
            prompt_version="gpt41mini_v1", *, qwen_bundle=None):
    """Write a fresh reproducibility bundle. A single-domain run is also supported."""
    stage = Path(stage).resolve()
    if stage.exists() and any(stage.iterdir()):
        raise FileExistsError("Use an empty stage")
    if tuple(domains) not in ((PROC,), (FDI,), (PROC, FDI)):
        raise ValueError("Select one study corpus or both in study order")
    inputs = verify_inputs(domains[0] if len(domains) == 1 else None)
    bundle = None
    if qwen_bundle is not None:
        root = Path(qwen_bundle).resolve()
        manifest_bytes = (root / "provenance.json").read_bytes()
        bundle = open_qwen_bundle(root, domains)
        _, manifest = bundle
        legacy_prompt = inputs.pop("prompts/classification.txt", None)
        if legacy_prompt is not None:
            inputs["prompts/classification_gpt41mini_v1.txt"] = legacy_prompt
        inputs["prompts/classification.txt"] = manifest["domains"][domains[0]]["prompt_sha256"]
    elif Path(cache).resolve() == CACHE.resolve():
        expected = json.loads((ROOT / "data/provenance/classifications.json").read_text())
        if historical_inventory(CACHE) != expected:
            raise ValueError("Classification archive changed")
    template = prompt_text("current" if bundle else prompt_version)
    if bundle is None and Path(cache).resolve() == CACHE.resolve() and prompt_version != "gpt41mini_v1":
        raise ValueError("The study archive requires the historical prompt")
    summary = {}
    for domain in domains:
        result = calculate(domain, cache, config, prompt_version=prompt_version, bundle=bundle)
        if bundle is not None:
            coverage = json.loads(read_bundle_file(*bundle, f"{domain}/summary.json"))
            counts = verified_coverage(domain, coverage, result[0])
        summary[domain] = export_domain(stage, domain, result)
        if bundle is not None:
            summary[domain]["coverage"] = counts
    output = stage / "data/output"
    if bundle is not None:
        write_json(output / "inference.json", dict(
            bundle_provenance_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
            domains={domain: manifest["domains"][domain] for domain in domains},
            classifications={domain: manifest["files"][f"{domain}/classifications.jsonl"] for domain in domains},
            max_unit_words=MAX_UNIT_WORDS))
        write_json(output / "run.json", dict(mode="verified_consolidated_qwen", inputs=inputs, results=summary))
        return summary
    run_sensitivity(output, domains)
    if PROC in domains:
        if figures:
            render_figures(stage, model="GPT-4.1-mini (historical)")
        build_public(stage, model="GPT-4.1-mini (historical)", folder=stage / "data/output/appalti_it")
    write_json(output / "inference.json", dict(config=vars(config), output_overrides=OUTPUT_OVERRIDES,
                                               prompt_sha256=hashlib.sha256(template.encode("utf-8")).hexdigest(),
                                               max_unit_words=MAX_UNIT_WORDS))
    write_json(output / "run.json", dict(mode="verified", inputs=inputs, results=summary))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--verified-cache", type=Path, default=CACHE)
    source.add_argument("--qwen-bundle", type=Path)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--domain", choices=(PROC, FDI))
    parser.add_argument("--prompt-version", choices=("gpt41mini_v1", "current"), default="gpt41mini_v1")
    args = parser.parse_args()
    domains = (args.domain,) if args.domain else (PROC, FDI)
    print(json.dumps(rebuild(args.stage, args.verified_cache, not args.no_figures, domains,
                             prompt_version=args.prompt_version, qwen_bundle=args.qwen_bundle), indent=2))
