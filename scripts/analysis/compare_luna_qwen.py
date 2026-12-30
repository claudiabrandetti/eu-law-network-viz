"""Rebuild the completed Luna study and compare it with Qwen offline."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from scripts.utilities.build_provenance_manifest import sha256, verify_archive
from scripts.utilities.archive_io import open_archive, relative_name
from scripts.classification.classification import (ROOT, build_corpus_recovery_plan, corpus_recovery_summary, digest,
                            validated_units_with_corpus_recovery)
from scripts.acquisition.corpus import FDI, PROC
from scripts.classification.luna import CONFIG, verified_luna_units
from scripts.utilities.rebuild_offline import (calculate, calculate_network, export_domain, open_qwen_bundle,
                             read_bundle_file, summarize_domain, verified_coverage, verify_inputs, write_json)
from scripts.analysis.sensitivity_analysis import diffusion_sensitivity_data, splitting_sensitivity_data
from scripts.utilities.build_public import build_public
from scripts.utilities.rebuild_offline import render_figures


def replay_luna(work, domain, coverage):
    work = open_archive(work)
    units, _ = verified_luna_units(work, domain)
    primary = work / domain / "primary"
    folder = work / domain / "recovery"
    manifest_path = folder / "manifest-v2.json"
    report_path = folder / "summary.json"
    plan = build_corpus_recovery_plan(domain, units, primary, CONFIG, work=work,
                                      version="luna-corpus-recovery-v2")
    if plan != json.loads(manifest_path.read_bytes()):
        raise ValueError(f"{domain}: Luna recovery inventory changed")
    resolved = list(validated_units_with_corpus_recovery(domain, units, primary, CONFIG, plan, folder, work=work))
    report = corpus_recovery_summary(domain, resolved, plan)
    if (report != json.loads(report_path.read_bytes()) or report["counts"] != coverage["counts"]
            or report["pending_recovery_units"] or coverage["units_without_primary_checkpoint"]):
        raise ValueError(f"{domain}: Luna replay does not match the final coverage report")
    excluded = {entry["article_id"] for entry in report["rows"] if not entry["resolved_words"]}
    audited = [(unit, spans, dict(entry, article_excluded=entry["article_id"] in excluded), error)
               for (unit, spans, _, error), entry in zip(resolved, report["rows"], strict=True)]
    recovery_files = [(relative_name(path, folder), sha256(path))
                      for path in sorted((folder / "checkpoints").glob("*/*.json"), key=str)]
    metadata = dict(config=plan["config"], prompt_sha256=plan["prompt_sha256"],
                    original_checkpoints_sha256=plan["original_checkpoints_sha256"],
                    recovery_checkpoints_sha256=digest(recovery_files),
                    recovery_manifest_sha256=sha256(manifest_path), recovery_summary_sha256=sha256(report_path))
    return audited, report, metadata


def article_keys(result):
    articles = result[0]
    return set(zip(articles.celex, articles.articolo_id))


def word_overlap(qwen_maps, luna_maps):
    """Measure overlap without treating abstentions as functional labels."""
    qwen = {(act, item["id"]): item for act, entries in qwen_maps.items() for item in entries}
    luna = {(act, item["id"]): item for act, entries in luna_maps.items() for item in entries}
    if qwen.keys() != luna.keys():
        raise ValueError("Matched word comparison uses different articles")
    counts = Counter()
    for key, first in qwen.items():
        second = luna[key]
        if first["txt"] != second["txt"]:
            raise ValueError(f"Different source text in matched article {key}")
        left, right = iter(first["provisions"]), iter(second["provisions"])
        a, b = next(left, None), next(right, None)
        end = 0
        while a is not None and b is not None:
            end = min(a["end"], b["end"])
            size = end - max(a["start"], b["start"]) + 1
            qa, la = a["label"] != "unassigned", b["label"] != "unassigned"
            if qa and la:
                counts["assigned_by_both"] += size
                if a["label"] == b["label"]:
                    counts["same_label_among_jointly_assigned"] += size
            else:
                category = "assigned_only_by_qwen" if qa else "assigned_only_by_luna" if la else "unassigned_by_both"
                counts[category] += size
            if a["end"] == end:
                a = next(left, None)
            if b["end"] == end:
                b = next(right, None)
        if a is not None or b is not None or end != len(first["txt"].split()):
            raise ValueError(f"Matched partitions do not cover the same article {key}")
        counts["source_words"] += end
    return {key: counts[key] for key in ("source_words", "assigned_by_both", "same_label_among_jointly_assigned",
                                         "assigned_only_by_qwen", "assigned_only_by_luna", "unassigned_by_both")}


def result_metrics(analysis):
    split, _, _, metrics = analysis
    return dict(metrics, split_acts=sorted(split["splits"]))


def word_agreement(qwen_maps, luna_maps):
    """Compare categorical word labels and provision boundaries on shared articles."""
    qwen = {(act, item["id"]): item for act, entries in qwen_maps.items() for item in entries}
    luna = {(act, item["id"]): item for act, entries in luna_maps.items() for item in entries}
    if qwen.keys() != luna.keys():
        raise ValueError("Word agreement requires identical article cohorts")
    labels = ("L1", "L2", "L3", "L4", "unassigned")
    matrix = [[0 for _ in labels] for _ in labels]
    positions = Counter()
    boundary_tp = boundary_fp = boundary_fn = 0
    for key, left in qwen.items():
        right = luna[key]
        if left["txt"] != right["txt"]:
            raise ValueError(f"Different source text in matched article {key}")
        n = len(left["txt"].split())
        arrays, boundaries = [], []
        for item in (left, right):
            values = [None] * n
            cuts = set()
            for span in item["provisions"]:
                start, end = int(span["start"]), int(span["end"])
                label = span["label"]
                label = label if label in labels[:-1] else "unassigned"
                for position in range(start - 1, end):
                    if position < 0 or position >= n or values[position] is not None:
                        raise ValueError(f"Invalid or overlapping provision span in {key}")
                    values[position] = label
                if end < n:
                    cuts.add(end)
            if any(value is None for value in values):
                raise ValueError(f"Provision spans do not cover article {key}")
            arrays.append(values)
            boundaries.append(cuts)
        for a, b in zip(*arrays, strict=True):
            matrix[labels.index(a)][labels.index(b)] += 1
            positions["all"] += 1
            if a != "unassigned" and b != "unassigned":
                positions["joint_assigned"] += 1
                positions["joint_same"] += int(a == b)
        tp = len(boundaries[0] & boundaries[1])
        boundary_tp += tp
        boundary_fp += len(boundaries[1] - boundaries[0])
        boundary_fn += len(boundaries[0] - boundaries[1])

    def kappa(counts):
        total = sum(map(sum, counts))
        if not total:
            return None
        observed = sum(counts[i][i] for i in range(len(counts))) / total
        row = [sum(values) for values in counts]
        col = [sum(counts[i][j] for i in range(len(counts))) for j in range(len(counts))]
        expected = sum(a * b for a, b in zip(row, col, strict=True)) / (total * total)
        return (observed - expected) / (1 - expected) if expected < 1 else None

    joint = [row[:-1] for row in matrix[:-1]]
    denom = 2 * boundary_tp + boundary_fp + boundary_fn
    distributions = {"qwen": {}, "luna": {}}
    for model, column in (("qwen", 0), ("luna", 1)):
        for label_index, label in enumerate(labels):
            count = sum(matrix[i][j] for i in range(5) for j in range(5)
                        if (i if column == 0 else j) == label_index)
            distributions[model][label] = 100 * count / positions["all"] if positions["all"] else None
    return {
        "labels": list(labels), "confusion_qwen_rows_luna_columns": matrix,
        "word_count_including_abstentions": positions["all"],
        "cohen_kappa_including_abstentions": kappa(matrix),
        "jointly_assigned_word_count": positions["joint_assigned"],
        "agreement_pct_among_jointly_assigned": 100 * positions["joint_same"] / positions["joint_assigned"] if positions["joint_assigned"] else None,
        "cohen_kappa_jointly_assigned": kappa(joint),
        "boundary_true_positive": boundary_tp, "boundary_false_positive": boundary_fp,
        "boundary_false_negative": boundary_fn,
        "boundary_f1": 2 * boundary_tp / denom if denom else 1.0,
        "functional_distribution_pct": distributions,
    }


def functional_distribution(maps):
    labels = ("L1", "L2", "L3", "L4", "unassigned")
    counts = Counter()
    for entries in maps.values():
        for item in entries:
            for span in item["provisions"]:
                label = span["label"] if span["label"] in labels[:-1] else "unassigned"
                counts[label] += int(span["end"]) - int(span["start"]) + 1
    total = sum(counts.values())
    return {label: 100 * counts[label] / total if total else None for label in labels}


def robustness_metrics(qwen, luna, qwen_analysis, luna_analysis):
    """Summarize model stability on their shared scored articles and acts."""
    qa, qacts = qwen[0].copy(), qwen[1].copy()
    la, lacts = luna[0].copy(), luna[1].copy()
    qa = qa.set_index(["celex", "articolo_id"])
    la = la.set_index(["celex", "articolo_id"])
    article_keys = qa.index.intersection(la.index)
    article_mae = float((qa.loc[article_keys, "entropy"] - la.loc[article_keys, "entropy"]).abs().mean())
    qacts, lacts = qacts.set_index("celex"), lacts.set_index("celex")
    acts = qacts.index.intersection(lacts.index)
    local_mae = float((qacts.loc[acts, "hybridity_score"] - lacts.loc[acts, "hybridity_score"]).abs().mean())
    global_mae = float((qacts.loc[acts, "H_global"] - lacts.loc[acts, "H_global"]).abs().mean())
    local_rho = float(qacts.loc[acts, "hybridity_score"].corr(lacts.loc[acts, "hybridity_score"], method="spearman"))
    global_rho = float(qacts.loc[acts, "H_global"].corr(lacts.loc[acts, "H_global"], method="spearman"))
    qs, ls = qwen_analysis[0]["splits"], luna_analysis[0]["splits"]
    both, qonly, lonly = set(qs) & set(ls), set(qs) - set(ls), set(ls) - set(qs)
    shared = {act: {"qwen": {k: qs[act][k] for k in ("H_before", "H_after", "H_improvement")},
                    "luna": {k: ls[act][k] for k in ("H_before", "H_after", "H_improvement")}}
              for act in sorted(both)}
    return {
        "article_entropy_mae": article_mae, "act_local_entropy_mae": local_mae,
        "act_global_entropy_mae": global_mae, "local_act_rank_spearman": local_rho,
        "global_act_rank_spearman": global_rho, "common_act_count": len(acts),
        "splitting_jaccard": len(both) / len(set(qs) | set(ls)) if qs or ls else 1.0,
        "split_by_both": sorted(both), "split_qwen_only": sorted(qonly),
        "split_luna_only": sorted(lonly), "shared_split_act_reductions": shared,
        "post_split_relation_coverage": {"qwen": qwen_analysis[0]["meta"]["relation_coverage"],
                                          "luna": luna_analysis[0]["meta"]["relation_coverage"]},
    }


def compare(stage, luna_work=ROOT / "data/archives/luna",
            qwen_root=ROOT / "data/archives/qwen4", *, visuals=True):
    if stage.exists() and any(stage.iterdir()):
        raise FileExistsError("Use an empty stage")
    domains = (PROC, FDI)
    inputs = verify_inputs()
    luna_work = open_archive(luna_work)
    verify_archive(luna_work)
    qwen_bundle = open_qwen_bundle(qwen_root, domains)
    live = json.loads((luna_work / "live_summary.json").read_bytes())
    if live["status"] != "complete" or any(not live["domains"][domain]["coverage"]["final"] for domain in domains):
        raise ValueError("Luna classification and recovery must be complete")
    provenance = dict(luna_protocol_sha256=sha256(luna_work / "protocol.json"),
                      luna_live_summary_sha256=sha256(luna_work / "live_summary.json"),
                      qwen_bundle_provenance_sha256=sha256(qwen_root / "provenance.json"), domains={})
    inputs["prompts/classification_gpt41mini_v1.txt"] = inputs.pop("prompts/classification.txt")
    inputs["prompts/classification.txt"] = sha256(ROOT / "prompts/classification.txt")
    comparison, luna_run = {}, {}
    agreement_table_rows, distribution_rows, robustness_table_rows, shared_split_rows = [], [], [], []
    for domain in domains:
        print(f"Reconstructing {domain} from verified local responses", flush=True)
        resolved, report, metadata = replay_luna(luna_work, domain, live["domains"][domain]["coverage"])
        provenance["domains"][domain] = metadata
        qwen = calculate(domain, bundle=qwen_bundle)
        luna = calculate(domain, config=CONFIG, resolved=resolved)
        qwen_report = json.loads(read_bundle_file(*qwen_bundle, f"{domain}/summary.json"))
        qwen_counts = verified_coverage(domain, qwen_report, qwen[0])
        luna_counts = verified_coverage(domain, report, luna[0])
        if qwen_counts["source_words"] != luna_counts["source_words"] or qwen_report["articles"] != report["articles"]:
            raise ValueError(f"{domain}: different frozen target inventories")
        analyses = {"qwen": summarize_domain(domain, qwen), "luna": summarize_domain(domain, luna)}
        luna_run[domain] = dict(export_domain(stage, domain, luna, analysis=analyses["luna"]), coverage=luna_counts)
        export_domain(stage, domain, qwen, analysis=analyses["qwen"],
                      output_dir=stage / "data/output/qwen4")
        common = article_keys(qwen) & article_keys(luna)
        matched = {model: calculate_network(domain, result[0], result[4], cohort=common)
                   for model, result in (("qwen", qwen), ("luna", luna))}
        if not matched["qwen"][2].equals(matched["luna"][2]):
            raise ValueError(f"{domain}: matched diffusion graphs differ")
        native_analyses = analyses
        matched_analyses = {model: summarize_domain(domain, result) for model, result in matched.items()}
        shared_metrics = {model: result_metrics(matched_analyses[model]) for model in matched}
        words = word_overlap(matched["qwen"][4], matched["luna"][4])
        if any(int(matched[model][0].n_tokens_labeled.sum()) != words["assigned_by_both"] + words[f"assigned_only_by_{model}"]
               for model in matched):
            raise ValueError(f"{domain}: matched word coverage does not reconcile")
        print(f"Computing word agreement and act robustness for {domain}", flush=True)
        agreement = word_agreement(matched["qwen"][4], matched["luna"][4])
        agreement["functional_distribution_pct_by_sample"] = {
            "native": {"qwen": functional_distribution(qwen[4]), "luna": functional_distribution(luna[4])},
            "matched": agreement["functional_distribution_pct"],
        }
        agreement_table_rows.append({"domain": domain, **{key: agreement[key] for key in (
            "word_count_including_abstentions", "cohen_kappa_including_abstentions",
            "jointly_assigned_word_count", "cohen_kappa_jointly_assigned",
            "agreement_pct_among_jointly_assigned", "boundary_f1", "boundary_true_positive",
            "boundary_false_positive", "boundary_false_negative")}})
        for sample, models in agreement["functional_distribution_pct_by_sample"].items():
            for model, distribution in models.items():
                for label, pct in distribution.items():
                    distribution_rows.append(dict(domain=domain, sample=sample, model=model,
                                                  label=label, share_pct=pct))
        robustness = {
            "native": robustness_metrics(qwen, luna, native_analyses["qwen"], native_analyses["luna"]),
            "matched": robustness_metrics(matched["qwen"], matched["luna"],
                                           matched_analyses["qwen"], matched_analyses["luna"]),
        }
        for sample, metrics in robustness.items():
            robustness_table_rows.append(dict(domain=domain, sample=sample, **{key: metrics[key] for key in (
                "article_entropy_mae", "act_local_entropy_mae", "act_global_entropy_mae",
                "local_act_rank_spearman", "global_act_rank_spearman", "common_act_count",
                "splitting_jaccard")}, **metrics["post_split_relation_coverage"]))
            for act, pair in metrics["shared_split_act_reductions"].items():
                shared_split_rows.append(dict(domain=domain, sample=sample, celex=act,
                    **{f"{model}_{key}": pair[model][key] for model in ("qwen", "luna")
                       for key in ("H_before", "H_after", "H_improvement")}))
        sensitivity_diffusion, sensitivity_splitting = [], []
        for sample, results in (("native", {"qwen": qwen, "luna": luna}), ("matched", matched)):
            for model, result in results.items():
                print(f"Sensitivity grid: {domain}, {sample}, {model}", flush=True)
                sensitivity_diffusion.append(diffusion_sensitivity_data(domain, result[0], result[1], result[2],
                                                                         model=model, sample=sample))
                sensitivity_splitting.append(splitting_sensitivity_data(domain, result[0], result[1],
                                                                         model=model, sample=sample))
        comparison[domain] = dict(
            target_articles=report["articles"],
            native=dict(qwen=dict(result_metrics(analyses["qwen"]), coverage=qwen_counts),
                        luna=dict(result_metrics(analyses["luna"]), coverage=luna_counts)),
            matched=dict(cohort=sorted(common), qwen_only_articles=len(article_keys(qwen) - common),
                         luna_only_articles=len(article_keys(luna) - common), words=words, metrics=shared_metrics),
            cross_model_agreement=agreement, cross_model_robustness=robustness)
        domain_diffusion = pd.concat(sensitivity_diffusion, ignore_index=True)
        domain_splitting = pd.concat(sensitivity_splitting, ignore_index=True)
        if domain == domains[0]:
            all_diffusion, all_splitting = [domain_diffusion], [domain_splitting]
        else:
            all_diffusion.append(domain_diffusion)
            all_splitting.append(domain_splitting)
        print(f"{domain}: {len(common)} matched articles, {shared_metrics['luna']['n_acts_before']} acts", flush=True)
    output = stage / "data/output"
    robustness_dir = output / "robustness"
    robustness_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(all_diffusion, ignore_index=True).to_csv(robustness_dir / "qwen_luna_diffusion_sensitivity.csv", index=False)
    pd.concat(all_splitting, ignore_index=True).to_csv(robustness_dir / "qwen_luna_splitting_sensitivity.csv", index=False)
    pd.DataFrame(agreement_table_rows).to_csv(robustness_dir / "cross_model_agreement.csv", index=False)
    pd.DataFrame(distribution_rows).to_csv(robustness_dir / "cross_model_functional_distributions.csv", index=False)
    pd.DataFrame(robustness_table_rows).to_csv(robustness_dir / "cross_model_robustness.csv", index=False)
    pd.DataFrame(shared_split_rows).to_csv(robustness_dir / "shared_split_act_reductions.csv", index=False)
    for domain, result in comparison.items():
        matrix = result["cross_model_agreement"]["confusion_qwen_rows_luna_columns"]
        pd.DataFrame(matrix, index=result["cross_model_agreement"]["labels"],
                     columns=result["cross_model_agreement"]["labels"]).rename_axis("qwen").to_csv(
                         robustness_dir / f"{domain}_word_confusion.csv")
    write_json(output / "inference.json", provenance)
    write_json(output / "run.json", dict(mode="verified_luna", inputs=inputs, results=luna_run))
    write_json(stage / "comparison.json", dict(provenance=provenance, domains=comparison))
    if visuals:
        render_figures(stage, model="GPT-6 Luna")
        build_public(stage, model="GPT-6 Luna", folder=stage / "data/output/appalti_it")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--luna-work", type=Path, default=ROOT / "data/archives/luna")
    parser.add_argument("--qwen-bundle", type=Path, default=ROOT / "data/archives/qwen4")
    parser.add_argument("--no-visuals", action="store_true")
    options = parser.parse_args()
    compare(options.stage, options.luna_work, options.qwen_bundle, visuals=not options.no_visuals)
