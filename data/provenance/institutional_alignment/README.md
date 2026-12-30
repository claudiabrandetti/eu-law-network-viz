# Institutional Alignment Protocol

## Purpose

This exploratory study examines whether distributions of provision-level functional labels vary in ways consistent with the documented institutional roles of framework legislation, technical measures, and ESMA guidelines. Institutional role is an external basis for comparative expectations, not ground truth for individual provisions and not a test of semantic accuracy.

## Frozen sample

The sample contains three documents in each of three groups and pairs each group within the MiFID, MAR, and EMIR families. The English official version is used throughout. EUR-Lex legal texts are retrieved from the Publications Office CELLAR service by their frozen CELEX identifiers; ESMA guidelines are retrieved from ESMA's official PDF pages. `source_manifest.json` records the retrieval URL, exact identifier, title, version, original-source SHA-256, extracted-text SHA-256, and segment inventory.

| Family | Framework | Technical measure | Guideline |
|---|---|---|---|
| MiFID | Directive 2014/65/EU, consolidated 2026-06-06 | Delegated Regulation (EU) 2017/565, consolidated 2022-08-02 | ESMA35-43-3172, 2023 revision |
| MAR | Regulation (EU) No 596/2014, consolidated 2026-06-05 | Delegated Regulation (EU) 2016/960, Official Journal text | ESMA/2016/1477, final English version dated 2016-11-10 |
| EMIR | Regulation (EU) No 648/2012, consolidated 2025-01-17 (EUR-Lex current version observed) | Delegated Regulation (EU) 2022/1855, Official Journal text | ESMA74-362-2281, final English guidelines dated 2023-10-23 |

The MAR pair concerns market soundings; the EMIR pair concerns reporting. Their technical measures are explicitly described by the Commission as regulatory technical standards. ESMA labels each guidance source `Guidelines & Recommendations`. The MiFID guideline relates to suitability requirements. These links support family coherence while leaving the substantive differences among the three families visible in paired results.

## Hypotheses and aggregation

H1 predicts a higher mean L1 word share for framework documents than technical measures. H2 predicts a higher mean L2 share for technical measures than frameworks. H3 predicts a higher mean L3 share for guidelines than frameworks and technical measures, tested separately. H4 predicts a higher L4 share in preselected institutional supervision/enforcement sections than in the remaining sections of the same eligible document.

Each official article is a legislative unit. Annexes are separate structural units and long units are split deterministically at numbered paragraph boundaries, then treated as fragments of their parent unit. Each numbered guideline paragraph is a unit. Paragraph IDs are stable internal IDs; the official paragraph number and the source heading path are preserved separately. The table of contents is excluded from guideline classification units. Technical tables and appendices within the official guideline body remain included and are treated as part of the full text.

Within each unit, assigned word counts produce an L1-L4 profile. The primary document profile is the arithmetic mean of scored unit profiles, following the equal-unit weighting convention in `analysis_core.py`; zero-assigned-word units do not enter the profile. Group profiles are arithmetic means of the three document profiles, giving each document equal weight. Pooled word-weighted profiles are sensitivity results. Semantic `unassigned` words and reason codes are reported separately from technical failures; they are excluded from L1-L4 shares.

Equal-weight structural units differ in granularity: one article and one guideline paragraph need not be comparable legal atoms, and the EMIR reporting guidelines contain many more numbered paragraphs than the other texts. The word-weighted sensitivity analysis shows how much the result depends on unit size, but does not remove this structural difference. Report unit counts and document-level results with every group contrast.

H1-H3 report aggregate group contrasts and paired family contrasts. H4 reports a separate within-document paired difference for every eligible document and an equal-document mean. All results are exploratory given three documents per group.

## L4 section selection

Candidates come only from official article headings that contain a predeclared supervision, investigation, inspection, compliance-monitoring, sanction, penalty, corrective-measure, or enforcement term. A candidate is included only when its heading itself explicitly names one of those activities. Generic authority designation, committee, cooperation, fees, and decision-publication headings are not enough. The complete candidate and inclusion/exclusion inventory is in `l4_sections.csv`; it was generated before classification. No guideline or technical measure is forced into H4 when no heading satisfies the rule.

Article and section headings are visible to the classifier through the target/context text. H4 therefore tests structural alignment and is not independent accuracy evidence. The H4 analysis records this limitation. A denominator sensitivity excluding exact heading-token scores can reduce a mechanical counting effect, but cannot remove the fact that the model saw those headings.

## Archived inference and reproduction

The final Luna archive is held in `data/archives/institutional_alignment_luna/records.zip` with exact-byte SHA-256 manifest, raw attempts, final `classifications.jsonl`, final run summary and compact recovery history. One unresolved validation error remains explicitly recorded. Prior whole-archive copies were redundant with the attempt logs and compact history. The same shared model configuration and prompt as the main study were used. Notebook 06 verifies the frozen source manifest and reconstructs the results without new inference. All source and heading selection information remains part of this frozen protocol.
