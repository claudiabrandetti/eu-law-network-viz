"""Run API-free robustness checks for diffusion and splitting parameters."""

from __future__ import annotations

import itertools

import pandas as pd
import numpy as np

from scripts.analysis.analysis_core import LEVEL_COLUMNS, deterministic_partition, evaluate_partitions, diffuse


from scripts import ROOT
OUTPUT_ROOT = ROOT / "data" / "output" / "luna"
ROBUSTNESS_DIR = OUTPUT_ROOT / "robustness"
DOMAINS = ("appalti_it", "fdi_screening")


def domain_data(domain: str, root=OUTPUT_ROOT) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    output = root / domain
    articles = pd.read_csv(
        output / "reaggregated" / "nodes_lamfalussy_byarticle.csv",
        dtype={"celex": str, "articolo_id": str},
    )
    acts = pd.read_csv(
        output / "nodes_hybridity.csv",
        dtype={"celex": str},
    )
    acts = acts.loc[acts["n_articles"].gt(0)].copy()
    if articles.duplicated(["celex", "articolo_id"]).any():
        raise ValueError(f"Duplicate analytic articles in {domain}")
    if int(acts.n_articles.sum()) != len(articles):
        raise ValueError(f"Act/article analytic counts disagree in {domain}")
    edges = output / "diffusion_edges.csv"
    return articles, acts, pd.read_csv(edges)


def diffusion_sensitivity(root=OUTPUT_ROOT, domains=DOMAINS) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for domain in domains:
        _, acts, edges = domain_data(domain, root)
        for propagation_lambda, weighted in itertools.product(
            (0.25, 0.50, 0.75), (False, True)
        ):
            result, transition = diffuse(
                acts[["celex", *LEVEL_COLUMNS]],
                edges,
                restart_weight=propagation_lambda,
                weighted=weighted,
            )
            rows.append(
                {
                    "domain": domain,
                    "lambda": propagation_lambda,
                    "edge_weighting": "stored_weights" if weighted else "unweighted",
                    "n_acts": int(len(acts)),
                    "n_edges": int(len(edges)),
                    "n_rows_with_outgoing_edges": int(
                        (transition.sum(axis=1) > 0).sum()
                    ),
                    "mean_H_local": float(result["H_local"].mean()),
                    "mean_H_global": float(result["H_global"].mean()),
                    "mean_H_delta": float(
                        (result["H_global"] - result["H_local"]).mean()
                    ),
                    "canonical_setting": bool(
                        propagation_lambda == 0.50 and weighted
                    ),
                }
            )
    return pd.DataFrame(rows)


def diffusion_sensitivity_data(domain, articles, acts, edges, *, model, sample) -> pd.DataFrame:
    """Apply the existing diffusion grid to one reconstructed model sample."""
    rows = []
    for propagation_lambda, weighted in itertools.product((0.25, 0.50, 0.75), (False, True)):
        result, transition = diffuse(acts[["celex", *LEVEL_COLUMNS]], edges,
                                     restart_weight=propagation_lambda, weighted=weighted)
        rows.append(dict(domain=domain, model=model, sample=sample, **{
            "lambda": propagation_lambda,
            "edge_weighting": "stored_weights" if weighted else "unweighted",
            "n_articles": len(articles), "n_acts": len(acts), "n_edges": len(edges),
            "n_rows_with_outgoing_edges": int((transition.sum(axis=1) > 0).sum()),
            "mean_H_local": float(result.H_local.mean()),
            "mean_H_global": float(result.H_global.mean()),
            "mean_H_delta": float((result.H_global-result.H_local).mean()),
            "canonical_setting": propagation_lambda == 0.50 and weighted,
        }))
    return pd.DataFrame(rows)


def splitting_sensitivity(root=OUTPUT_ROOT, domains=DOMAINS) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for domain in domains:
        articles, acts, _ = domain_data(domain, root)
        for h_threshold, min_articles, min_block, min_improvement in itertools.product(
            (0.30, 0.35, 0.40),
            (6, 8, 10),
            (3, 4, 5),
            (0.25, 0.30, 0.35),
        ):
            candidates, accepted, baseline_mean, after_mean, reduction = evaluate_partitions(
                articles, acts, h_threshold, min_articles, min_block, min_improvement
            )
            rows.append(
                {
                    "domain": domain,
                    "hybridity_threshold": h_threshold,
                    "min_articles": min_articles,
                    "min_block": min_block,
                    "min_improvement": min_improvement,
                    "n_candidates": len(candidates),
                    "n_accepted_pre_validation": len(accepted),
                    "H_before_paired": baseline_mean,
                    "H_after_paired": after_mean,
                    "relative_reduction": reduction,
                    "canonical_thresholds": bool(
                        h_threshold == 0.35
                        and min_articles == 8
                        and min_block == 4
                        and min_improvement == 0.30
                    ),
                    "stage": "deterministic_pre_validation",
                }
            )
    return pd.DataFrame(rows)


def splitting_sensitivity_data(domain, articles, acts, *, model, sample) -> pd.DataFrame:
    """Apply the existing deterministic partition grid to one model sample."""
    rows = []
    # Partition geometry depends on the act and minimum block size, not on the
    # corpus eligibility thresholds. Cache it once and apply the original
    # acceptance threshold below to avoid repeating the same deterministic work.
    proposals = {}
    for min_block in (3, 4, 5):
        for act in acts.itertuples(index=False):
            proposal = deterministic_partition(articles.loc[articles.celex.eq(act.celex)],
                                               min_block=min_block, min_improvement=0.0)
            proposals[(act.celex, min_block)] = proposal
    for h_threshold, min_articles, min_block, min_improvement in itertools.product(
        (0.30, 0.35, 0.40), (6, 8, 10), (3, 4, 5), (0.25, 0.30, 0.35)
    ):
        candidates, accepted = set(), {}
        for act in acts.itertuples(index=False):
            if act.hybridity_score < h_threshold or act.n_articles < min_articles:
                continue
            candidates.add(act.celex)
            proposal = proposals[(act.celex, min_block)]
            if proposal is not None and proposal["H_improvement"] >= min_improvement:
                accepted[act.celex] = proposal
        baseline_mean = float(acts.hybridity_score.mean())
        after_mean = float(np.mean([accepted.get(act.celex, {}).get("H_after", act.hybridity_score)
                                    for act in acts.itertuples(index=False)]))
        reduction = (baseline_mean-after_mean)/baseline_mean if baseline_mean else None
        rows.append(dict(domain=domain, model=model, sample=sample, **{
            "hybridity_threshold": h_threshold, "min_articles": min_articles,
            "min_block": min_block, "min_improvement": min_improvement,
            "n_candidates": len(candidates), "n_accepted_pre_validation": len(accepted),
            "H_before_paired": baseline_mean, "H_after_paired": after_mean,
            "relative_reduction": reduction,
            "canonical_thresholds": h_threshold == 0.35 and min_articles == 8
                and min_block == 4 and min_improvement == 0.30,
            "stage": "deterministic_pre_validation",
        }))
    return pd.DataFrame(rows)


def write_summary(diffusion: pd.DataFrame, splitting: pd.DataFrame, folder, domains) -> None:
    lines = [
        "# Sensitivity analysis",
        "",
        "All calculations use cached classifications and make no API calls.",
    "Diffusion varies the propagation lambda (restart is 1-lambda) and assigns either stored weights or weight one to each deduplicated typed edge.",
        "Splitting varies the four deterministic partition thresholds for the paired local outcome.",
        "",
    ]
    for domain in domains:
        d_domain = diffusion.loc[diffusion["domain"].eq(domain)]
        s_domain = splitting.loc[splitting["domain"].eq(domain)]
        canonical_d = d_domain.loc[d_domain["canonical_setting"]].iloc[0]
        canonical_s = s_domain.loc[s_domain["canonical_thresholds"]].iloc[0]
        lines.extend(
            [
                f"## {domain}",
                "",
                f"- Canonical diffusion: mean H_global = {canonical_d['mean_H_global']:.4f} at lambda = 0.50 with stored weights.",
                f"- Across diffusion settings: mean H_global = {d_domain['mean_H_global'].min():.4f}–{d_domain['mean_H_global'].max():.4f}.",
                f"- Canonical deterministic thresholds: {int(canonical_s['n_accepted_pre_validation'])} proposals, paired reduction = {canonical_s['relative_reduction']:.1%}.",
                f"- Across threshold settings: {int(s_domain['n_accepted_pre_validation'].min())}–{int(s_domain['n_accepted_pre_validation'].max())} proposals; paired reduction = {s_domain['relative_reduction'].min():.1%}–{s_domain['relative_reduction'].max():.1%}.",
                "",
            ]
        )
    (folder / "README.md").write_text("\n".join(lines), encoding="utf-8")


def run_sensitivity(root, domains=DOMAINS) -> None:
    folder = root / "robustness"
    folder.mkdir(parents=True, exist_ok=True)
    diffusion = diffusion_sensitivity(root, domains)
    splitting = splitting_sensitivity(root, domains)
    diffusion.to_csv(folder / "diffusion_sensitivity.csv", index=False)
    splitting.to_csv(folder / "splitting_sensitivity.csv", index=False)
    write_summary(diffusion, splitting, folder, domains)
    print(
        f"Wrote {len(diffusion)} diffusion scenarios and "
        f"{len(splitting)} splitting scenarios to {folder}."
    )


