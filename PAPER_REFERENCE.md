# An LLM-Based Framework for Measuring Legal Complexity Through Functional Hybridity

## Research objective and contribution

The study operationalizes one dimension of legal complexity: the coexistence of regulatory functions within acts, changes in functional profiles under network diffusion, and the descriptive reduction of mixing under constrained regrouping of articles. Its contributions are provision-level functional taxonomy, indexed LLM classification and technical validation, normalized entropy, relation-weighted diffusion and deterministic decomposition and edge routing. Hybridity does not measure comprehension, compliance costs or legislative quality. Decomposition is an analytical proposal, not a legal reform.

## Functional taxonomy and configurations

The [current prompt](prompts/classification.txt) adapts Lamfalussy to provisions, independently of formal rank, issuing institution and binding status.

| Level | Function |
|---|---|
| L1 | Essential normative framework, scope, fundamental rights/obligations/prohibitions, policy choices, institutional architecture and general allocation/governance of powers. |
| L2 | Technical specification, operational implementation and specifically assigned technical/operational tasks. |
| L3 | Interpretive/practical guidance and convergence in application or supervisory practices, including specifically assigned guidance/convergence tasks. L3 need not be non-binding. |
| L4 | Compliance monitoring, supervision, investigation, corrective measures and enforcement, including specifically assigned powers/tasks. |

Specific assignment of a clear L2–L4 function takes precedence; fundamental normative or institutional choices remain L1 even when precise. Split distinct functions at meaningful clause/sentence boundaries. Use a dominant label only when supported by the text. Semantic abstention reasons are `NO_SUBSTANTIVE_CONTENT`, `INSUFFICIENT_CONTEXT`, `UNDETERMINED_FUNCTION`, and `MULTIPLE_FUNCTIONS` (at least two candidate levels); each requires an explanation. Technical errors and deterministic editorial/structural exclusions are separately tracked. Abstentions are not a fifth entropy class and may change measured entropy in either direction.

GPT-6 Luna (`gpt-6-luna`, temperature 0, reasoning effort `none`, strict JSON Schema, `store=False`) is the primary descriptive model for the paper figures and interactive procurement visualization. Qwen4-35B-A3B-GGUF (UD-Q4_K_S, revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad`, context 100,000 tokens, thinking disabled, temperature 0) is the open-weights comparator. This is a presentation choice, not a finding of superior accuracy. Both use the same frozen source units, current prompt, 8,000 completion-token allowance, and up to 40,000 characters of supporting context. Model configuration and identity hashes are in the `protocol.json` member of `data/archives/luna/records.zip` and `data/archives/qwen4/provenance.json`. Institutional Alignment uses Luna only. Historical GPT-4.1-mini results use a separate byte-preserved prompt and are retained losslessly in `data/archives/historical/records.zip` for reproducibility; comparing historical versus definitive results cannot isolate a model effect because the taxonomy changed.

## Samples and networks

**Public procurement.** A study-specific catalogue combines 28 Italian instruments and three EU directives. The Italian inputs preserve Normattiva navigation, versioned article pages and additional pages needed for multipart provisions. The collection procedure also supports a Gazzetta Ufficiale PDF fallback. The sample ledger determines textual inclusion. Structured bodies, paragraph boundaries and suffixes distinguish substantive articles from editorial material. The Italian inventory records 760 whole-article notices, one prior exclusion and one non-admitted article. Whole repeal or suppression notices are recorded as unassigned outside inference. The retained Italian texts and directive articles give 1,271 target articles. Two acts have no scored profile (D.Lgs. 163/2006 and D.Lgs. 50/2016).

The fixed network combines historical reference extraction, model attribution, documentary review and directive implementation links. The input ledgers and supporting evidence are in [procurement provenance](data/provenance/procurement/). These decisions belong to corpus construction. They are neither independent ground truth nor routing instructions. Only edges with two scored endpoints enter analysis. This excludes 25 of 88 distinct directed typed relations.

**FDI screening.** The EUR-Lex workflow cleans identifiers, handles corrigenda, filters instrument types and restricts relations and EuroVoc assignments to retained nodes. The prepared tables contain 62,244 nodes, 187,514 relations and 222,601 concept assignments. The query “foreign direct investment screening” and EuroVoc names are embedded with all-mpnet-base-v2. For query vector \(q\) and concept vector \(v_c\), the selection score is

\[
s_c=\frac{q^\top v_c}{\lVert q\rVert_2\lVert v_c\rVert_2}.
\]

Thematic selection retains the top 20 concepts among those with \(s_c\geq0.25\). An act needs at least two matching concept assignments. After CELEX deduplication, the induced graph contains 19 acts and 22 typed relations. Offline recomputation from the supplied tables and local model reproduced both sets. The frozen English texts supply 164 whole articles, separated by structural article boundaries, and preambles for legal-basis evidence. Acquisition of current web texts may yield other versions.

## Inference and eligibility

The historical model is gpt-4.1-mini-2025-04-14, with temperature zero and strict JSON Schema. Each request includes one indexed unit and up to 40,000 characters of supporting document context. The target is independent of that context limit. The standard output allowance is 8,000 tokens. One historical archived request for article 1 of Law 145/2018 uses 32,768. Word indices are one-based, inclusive and defined by whitespace splitting. Output tokens and indexed words are different quantities.

Articles longer than 3,200 words are packed at verified paragraph boundaries, using list items for oversized paragraphs. In this sample all such cases are Italian. The 1,271 procurement articles yield 1,322 units. FDI has 164 units. Fragments are restored in sequence with their original offsets. Numbered editorial notices and update notes omitted from the request are restored as unassigned. Explicit unassigned spans remain in the coverage denominator.

Validation checks completion, refusal, JSON keys, identifiers, labels, reasons, interval bounds and exhaustive coverage. The effective partition can consolidate same-label overlaps, remove empty unassigned intervals and mark verified structural positions such as paragraph numbers and update references. Ambiguous overlaps, out-of-range indices and substantive gaps cannot be scored. A separate recovery request can supply a complete response. Original attempts remain available. Missing responses or API failures prevent a complete rebuild. An unresolved invalid fragment excludes its entire article. In the historical run, article 204 of D.Lgs. 36/2023 was excluded. The definitive models have different exclusion inventories.

Historical GPT-4.1-mini counts:

| Unit or denominator | Procurement | FDI |
|---|---:|---:|
| Target articles | 1,271 | 164 |
| Failed articles | 1 | 0 |
| Fully unassigned target articles | 12 | 2 |
| Scored articles | 1,258 | 162 |
| All source words in scored articles | 604,953 | 34,940 |
| Unassigned words in scored articles | 9,620 | 67 |
| Assigned words in scored articles | 595,333 | 34,873 |

## Functional profiles and entropy

Let \(n_{iak}\) count words assigned to level \(k\) across all fragments of article \(a\) of act \(i\). For \(N_{ia}=\sum_{k=1}^4 n_{iak}>0\), the article profile is \(p_{iak}=n_{iak}/N_{ia}\). Tables report \(100p_{iak}\). Articles with zero assigned words have no score. For the set \(A_i\) of scored articles, the local profile is

\[
p_i=\frac{1}{|A_i|}\sum_{a\in A_i}p_{ia}.
\]

For any nonnegative vector \(x\) of positive mass, set \(u_k=x_k/\sum_j x_j\). The numerical implementation of normalized Shannon entropy is

\[
H(x)=\operatorname{clip}_{[0,1]}\left(
-\frac{\sum_{k=1}^{4}u_k\log_2(u_k+10^{-9})}{\log_2 4}
\right).
\]

The implementation sets absolute values below \(10^{-15}\) to zero. Article entropy is \(H(p_{ia})\). Act-level local hybridity is \(H_i=H(p_i)\). Each scored article has equal weight within an act. Each scored act has equal weight in the reported corpus mean. The table below instead averages the four shares over all scored articles in each corpus.

Historical GPT-4.1-mini article-mean shares:

| Mean share across articles | Procurement | FDI |
|---|---:|---:|
| L1 | 30.1594% | 28.5199% |
| L2 | 64.7045% | 52.5824% |
| L3 | 0.3429% | 2.2555% |
| L4 | 4.7932% | 16.6422% |

## Diffusion

A typed relation is a distinct source, target and type triple. Procurement weights are 1 for CITES and DEROGATES, 2 for AMENDS, REPEALS and BASED_ON, and 3 for IMPLEMENTED_BY. The last relation is stored from directive to implementing act and reversed for diffusion. Other directions follow the stored relation. Weights add for the same ordered pair. FDI assigns unit weight to each distinct ordered pair regardless of multiplicity of types.

Let \(W\) be the resulting adjacency matrix. \(T_{ij}=W_{ij}/\sum_j W_{ij}\) for nonempty rows, with zero rows otherwise. Stack local profiles in \(P\). With propagation coefficient \(\lambda=0.5\), solve

\[
Q=(1-\lambda)(I-\lambda T)^{-1}P,\qquad
g_{ik}=Q_{ik}/\sum_{\ell=1}^4 Q_{i\ell}.
\]

Global hybridity is \(H(g_i)\). Row normalization preserves local profiles at nodes with no outgoing diffusion links. The reported initial global mean includes all scored acts.

## Functional decomposition

An act is eligible when \(H_i\geq0.35\) and \(|A_i|\geq8\). The largest article share determines dominance, with ties resolved in level order. The initial groups are L1, L2/L3 and L4 when both the latter groups contain at least four articles. Otherwise L2/L3/L4 form one group. Empty groups are skipped. A group smaller than four joins the preceding block if available, otherwise it joins the next group. At least two blocks must survive.

For a proposed partition \(\mathcal B_i\), compute

\[
p_b=|b|^{-1}\sum_{a\in b}p_{ia},\qquad
H_i'=\sum_{b\in\mathcal B_i}\frac{|b|}{|A_i|}H(p_b),\qquad
r_i=\frac{H_i-H_i'}{H_i}.
\]

Acceptance requires \(r_i\geq0.30\). For rejected or ineligible acts set \(\widetilde H_i=H_i\), and for accepted acts set \(\widetilde H_i=H_i'\). For \(m\) original scored acts the paired estimates are

\[
\bar H=m^{-1}\sum_i H_i,\quad
\bar H'=m^{-1}\sum_i\widetilde H_i,\quad
R=(\bar H-\bar H')/\bar H.
\]

The relative change is a ratio of means. Unchanged acts stay in the denominator. The positive direction is partly imposed by partition acceptance. This descriptive exercise cannot establish effective legal simplification.

## Automatic redistribution

The algorithm retains intact endpoints and requires article evidence for each split endpoint. Italian and English rules match explicit references, attached legal bases and derogations, operative amendment and repeal clauses. An explicit enabling article in an intact EU source preamble takes priority for BASED_ON. A preamble cannot localize a split source. Annex-only amendments cannot locate a split target article. Implementation links require article concordances. Only identical typed block routes merge, retaining evidence IDs. Coverage counts each original typed relation once if any route survives. It does not measure exhaustive localization or accuracy.

Routing counts are model-specific; coverage is recomputed separately on native and matched samples. The new network uses the same diffusion conventions on intact and block profiles. Its global mean weights every resulting node equally, including isolated nodes. Changed populations, missing routes and different connectivity make that mean exploratory.


## Cross-model comparison protocol

The offline Qwen–Luna comparison uses the intersection of articles with a validated functional profile in both runs for word agreement. The confusion matrix is symmetric in scope, with Qwen rows and Luna columns and categories L1–L4 plus `unassigned`. Cohen's kappa is reported once over every target word in the matched articles and separately after conditioning on both systems assigning an L1–L4 label. Raw conditional agreement is also shown. Neither model is treated as reference truth. Functional distributions are word-weighted within the matched articles and include abstentions.

With confusion counts \(c_{ij}\), total \(N\), row totals \(r_i\) and column totals \(s_i\), the agreement statistics are

\[
p_o=\frac{\sum_i c_{ii}}{N},\quad p_e=\frac{\sum_i r_i s_i}{N^2},\quad \kappa=\frac{p_o-p_e}{1-p_e}.
\]

For the conditional measure, recompute all totals on the L1-L4 submatrix. The excluded-word percentage uses \(100(N_{\rm target}-N_{\rm assigned})/N_{\rm target}\), counting all failed-article words as excluded.

Provision boundary F1 treats each internal provision end position as a boundary and pools exact matches over matched articles. Let \(B_Q,B_L\) denote Qwen and Luna boundary sets indexed by article and word position. Then

\[
TP=|B_Q\cap B_L|,\quad FP=|B_L\setminus B_Q|,\quad FN=|B_Q\setminus B_L|,\quad F_1=\frac{2TP}{2TP+FP+FN}.
\]

The orientation of FP and FN is a reporting convention, not a reference annotation. A zero denominator is defined as F1 = 1. Article entropy MAE compares scored article entropy on the relevant shared article keys. Act local and global entropy MAE and Spearman ranking correlations compare shared acts. Splitting Jaccard compares accepted pre-validation act sets; each set difference is enumerated. The reduction comparison is restricted to acts accepted by both models and preserves each model's paired pre/post entropy. Relation coverage is the existing post-splitting routed typed-relation fraction and remains model-specific. These are robustness and agreement statistics, not evidence that either classifier is semantically correct.

The Qwen–Luna sensitivity sweep reuses the established grids and deterministic functions for diffusion and partitioning. It runs separately for each model on native and matched article samples. Partition counts and paired reductions are proposals before documentary routing validation. The historical GPT-4.1-mini sensitivity outputs remain generated from their archived classifications by the historical rebuild path.

## Definitive native coverage

All target words, including abstentions and entire technically excluded articles, form the denominator. Whole-article pure notices screened before target formation are documented separately.

| Corpus | Model | Target articles | Scored | Fully unassigned | Technical exclusions | Source words | Assigned | Unassigned | Technically excluded words | Excluded word % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| appalti_it | luna | 1271 | 1123 | 144 | 4 | 606668 | 533697 | 60555 | 12416 | 12.03% |
| appalti_it | qwen | 1271 | 1235 | 26 | 10 | 606668 | 566765 | 35336 | 4567 | 6.58% |
| fdi_screening | luna | 164 | 156 | 8 | 0 | 34992 | 33616 | 1376 | 0 | 3.93% |
| fdi_screening | qwen | 164 | 159 | 0 | 5 | 34992 | 31675 | 1336 | 1981 | 9.48% |

Sources: `data/output/comparison.json` (native coverage), per-model `classification_audit.json`, `failed_articles.csv`, and `unassigned_diagnostics.json` under `data/output/luna/` and `data/output/qwen4/`. The diagnostics count resolved units (including valid units within technically excluded articles); do not add them mechanically to article-level exclusion totals.


Unit-level unassigned diagnostics (counts of words, not spans; the resolved-unit denominator can include surviving fragments of excluded articles):

| Corpus | Model | Resolved words | Unresolved units | Deterministic no substantive content | LLM no substantive content | Insufficient context | Undetermined function | Multiple functions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| appalti_it | luna | 602003 | 4 | 2546 | 59617 | 50 | 0 | 0 |
| fdi_screening | luna | 34992 | 0 | 0 | 1376 | 0 | 0 | 0 |
| appalti_it | qwen4 | 602101 | 10 | 2558 | 32729 | 49 | 0 | 0 |
| fdi_screening | qwen4 | 33011 | 5 | 0 | 1336 | 0 | 0 | 0 |

## Definitive native and matched entropy, diffusion and decomposition

Matched samples recalculate act profiles and networks from the intersection of scored articles, not merely filter final act scores. Article mean shares weight articles equally.

| Corpus | Sample | Model | Articles | Acts | Local H | Global H | Accepted splits | Paired post-local H | Paired reduction | Represented relations | Post routes | Post pairs | Isolated/post nodes | Post-global H (exploratory) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| appalti_it | native | luna | 1123 | 29 | 0.4961 | 0.5191 | 12 | 0.3920 | 20.99% | 47/63 | 69 | 68 | 12/46 | 0.4386 |
| appalti_it | native | qwen | 1235 | 29 | 0.4934 | 0.5032 | 14 | 0.3727 | 24.47% | 47/63 | 71 | 70 | 13/46 | 0.4117 |
| appalti_it | matched | luna | 1114 | 29 | 0.4961 | 0.5194 | 12 | 0.3920 | 20.99% | 47/63 | 69 | 68 | 12/46 | 0.4392 |
| appalti_it | matched | qwen | 1114 | 29 | 0.4935 | 0.5049 | 14 | 0.3780 | 23.41% | 44/63 | 65 | 64 | 14/47 | 0.4218 |
| fdi_screening | native | luna | 156 | 19 | 0.3634 | 0.5101 | 3 | 0.3207 | 11.77% | 19/22 | 21 | 19 | 5/23 | 0.4339 |
| fdi_screening | native | qwen | 159 | 19 | 0.4135 | 0.5143 | 5 | 0.3356 | 18.83% | 15/22 | 16 | 16 | 9/25 | 0.3800 |
| fdi_screening | matched | luna | 151 | 19 | 0.3632 | 0.5062 | 3 | 0.3211 | 11.58% | 19/22 | 21 | 19 | 5/23 | 0.4326 |
| fdi_screening | matched | qwen | 151 | 19 | 0.4175 | 0.5156 | 2 | 0.3804 | 8.88% | 18/22 | 18 | 15 | 7/22 | 0.4500 |

| Corpus | Sample | Model | L1 % | L2 % | L3 % | L4 % |
| --- | --- | --- | --- | --- | --- | --- |
| appalti_it | native | luna | 40.64 | 53.22 | 0.46 | 5.67 |
| appalti_it | native | qwen | 35.54 | 58.99 | 0.92 | 4.56 |
| appalti_it | matched | luna | 40.52 | 53.31 | 0.46 | 5.71 |
| appalti_it | matched | qwen | 34.54 | 59.52 | 0.98 | 4.96 |
| fdi_screening | native | luna | 34.80 | 52.99 | 2.84 | 9.37 |
| fdi_screening | native | qwen | 36.46 | 50.17 | 1.65 | 11.71 |
| fdi_screening | matched | luna | 35.85 | 52.51 | 2.62 | 9.02 |
| fdi_screening | matched | qwen | 33.76 | 52.17 | 1.74 | 12.34 |

Word-weighted distribution including abstentions: percentages use words in scored articles, not all target words.

| Corpus | Sample | Model | L1 % | L2 % | L3 % | L4 % | Unassigned % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| appalti_it | native | qwen | 28.43 | 60.32 | 0.80 | 4.75 | 5.70 |
| appalti_it | native | luna | 36.62 | 50.88 | 0.47 | 4.59 | 7.44 |
| appalti_it | matched | qwen | 28.12 | 60.94 | 0.79 | 4.72 | 5.42 |
| appalti_it | matched | luna | 36.57 | 50.88 | 0.48 | 4.62 | 7.46 |
| fdi_screening | native | qwen | 23.76 | 57.36 | 0.92 | 13.92 | 4.05 |
| fdi_screening | native | luna | 24.85 | 58.49 | 3.22 | 11.19 | 2.25 |
| fdi_screening | matched | qwen | 23.69 | 57.10 | 0.94 | 14.18 | 4.10 |
| fdi_screening | matched | luna | 26.08 | 57.72 | 2.52 | 11.40 | 2.29 |

Sources: `data/output/comparison.json`, per-model tables and `splits.json` (documentary evidence and unresolved routes), and `data/output/robustness/cross_model_functional_distributions.csv`. Post-global estimates change node populations and omit unresolved routes, so are exploratory rather than a paired intervention effect.

## Cross-model word agreement and segmentation

| Corpus | Matched articles | Words | Jointly assigned | Same label | Luna only | Qwen only | Both unassigned | Conditional agreement | Kappa incl. abstention | Kappa jointly assigned | Boundary F1 | TP | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| appalti_it | 1114 | 572282 | 513588 | 398124 | 16025 | 27668 | 15001 | 77.52% | 0.5212 | 0.5716 | 0.5899 | 5462 | 2935 | 4660 |
| fdi_screening | 151 | 32408 | 30933 | 23849 | 734 | 145 | 596 | 77.10% | 0.5845 | 0.5951 | 0.5865 | 351 | 215 | 280 |

The full 5×5 word confusion matrices are in `data/output/robustness/*_word_confusion.csv`. Exact boundary F1 is not semantic accuracy.

## Cross-model robustness

| Corpus | Sample | Shared acts | Article MAE | Local MAE | Global MAE | Local Spearman | Global Spearman | Split Jaccard | Both split | Luna only | Qwen only |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| appalti_it | native | 29 | 0.1237 | 0.1023 | 0.0790 | 0.8218 | 0.8831 | 0.8571 | 12 | 0 | 2 |
| appalti_it | matched | 29 | 0.1237 | 0.0981 | 0.0763 | 0.9025 | 0.9300 | 0.7333 | 11 | 1 | 3 |
| fdi_screening | native | 19 | 0.1126 | 0.1346 | 0.0727 | 0.8131 | 0.7675 | 0.6000 | 3 | 0 | 2 |
| fdi_screening | matched | 19 | 0.1126 | 0.1337 | 0.0696 | 0.7347 | 0.8329 | 0.2500 | 1 | 2 | 1 |

Accepted act lists and shared reductions: `data/output/comparison.json` and `data/output/robustness/shared_split_act_reductions.csv`. Model-specific functional decomposition is not invariant to the classifier, even where act rankings remain associated.

## Sensitivity analysis

The established grid is the Cartesian product of local thresholds 0.30/0.35/0.40, minimum articles 6/8/10, minimum block sizes 3/4/5, and acceptance thresholds 0.25/0.30/0.35 (81 cases per model/corpus/sample). Diffusion varies lambda in 0.25/0.50/0.75 with stored or unit weights (six cases). These are parameter ranges, not confidence intervals.

| Corpus | Sample | Model | Splitting settings | Min reduction | Median | Max | Global H range |
| --- | --- | --- | --- | --- | --- | --- | --- |
| appalti_it | matched | luna | 81 | 15.21% | 21.87% | 26.11% | 0.5123–0.5251 |
| appalti_it | matched | qwen | 81 | 13.23% | 21.21% | 25.38% | 0.5013–0.5089 |
| appalti_it | native | luna | 81 | 15.23% | 21.88% | 26.11% | 0.5121–0.5249 |
| appalti_it | native | qwen | 81 | 15.47% | 23.56% | 27.48% | 0.5000–0.5074 |
| fdi_screening | matched | luna | 81 | 5.22% | 8.81% | 14.50% | 0.4620–0.5310 |
| fdi_screening | matched | qwen | 81 | 8.88% | 8.88% | 17.29% | 0.4876–0.5296 |
| fdi_screening | native | luna | 81 | 5.40% | 9.00% | 14.40% | 0.4648–0.5356 |
| fdi_screening | native | qwen | 81 | 8.97% | 14.51% | 18.83% | 0.4846–0.5299 |

Sources: the two `qwen_luna_*_sensitivity.csv` tables under `data/output/robustness/`.

## Institutional Alignment (exploratory)

The nine-document sample is balanced across MiFID, MAR and EMIR and institutional groups (framework, technical measure and guideline): see `data/provenance/institutional_alignment/README.md` and the frozen protocol/source manifests. H1/H2 test group differences in L1/L2; H3a and H3b compare guideline L3 against framework and technical measures respectively. Primary group means give each document equal weight; within documents scored archived structural-unit profiles receive equal weight. Assigned-word-weighted profiles are sensitivity results. H4 compares preselected heading-based L4 sections with remaining scored units within each framework document, including a heading-token-excluded sensitivity. The headings are visible to the model.

| Document | Scored units | L1 % | L2 % | L3 % | L4 % |
| --- | --- | --- | --- | --- | --- |
| emir_framework | 143 | 28.09 | 49.42 | 3.63 | 18.86 |
| emir_guideline | 584 | 8.38 | 86.86 | 2.81 | 1.95 |
| emir_technical | 10 | 11.96 | 88.04 | 0.00 | 0.00 |
| mar_framework | 41 | 46.93 | 33.90 | 4.41 | 14.76 |
| mar_guideline | 14 | 21.43 | 64.29 | 14.29 | 0.00 |
| mar_technical | 6 | 2.25 | 97.15 | 0.00 | 0.61 |
| mifid_framework | 95 | 39.46 | 43.90 | 2.74 | 13.90 |
| mifid_guideline | 111 | 9.35 | 77.93 | 8.39 | 4.33 |
| mifid_technical | 92 | 12.63 | 84.04 | 0.04 | 3.28 |

| Hypothesis | Family (all = group contrast) | Difference pp | Word-weighted difference pp |
| --- | --- | --- | --- |
| H1 | All | 29.21 | 25.75 |
| H1 | MiFID | 26.83 | 21.52 |
| H1 | MAR | 44.68 | 34.46 |
| H1 | EMIR | 16.13 | 21.27 |
| H2 | All | 47.33 | 46.81 |
| H2 | MiFID | 40.14 | 34.54 |
| H2 | MAR | 63.25 | 56.61 |
| H2 | EMIR | 38.61 | 49.28 |
| H3a | All | 4.90 | 4.92 |
| H3a | MiFID | 5.66 | 3.25 |
| H3a | MAR | 9.87 | 12.85 |
| H3a | EMIR | -0.82 | -1.34 |
| H3b | All | 8.48 | 8.99 |
| H3b | MiFID | 8.35 | 6.17 |
| H3b | MAR | 14.29 | 17.98 |
| H3b | EMIR | 2.81 | 2.83 |

| H4 document | Selected/remaining scored units | Difference pp | Heading-excluded difference pp |
| --- | --- | --- | --- |
| emir_framework | 16/127 | 58.84 | 58.81 |
| mar_framework | 2/39 | 89.61 | 89.60 |
| mifid_framework | 7/88 | 57.07 | 56.73 |

Equal-document H4 mean difference: 68.50 pp (68.38 pp after heading-token exclusion). Of 1,231 archived units, 1,230 are technically complete and 1096 have assigned words. Resolved units contain 293,831 source words, including 252,464 assigned and 41,367 explicitly unassigned words. The remaining unresolved unit is `emir_guideline::guideline_148_153` (58 source words, unassigned reason validation error). H1/H2/H3 are positive at the group level; H3a is negative for EMIR, so alignment is not uniform. H4 is positive for each eligible framework. These are descriptive institutional contrasts, not validation of individual provision labels, nor evidence of semantic accuracy. Source: `data/output/institutional_alignment/` (document profiles, contrasts, diagnostics and H4).

## Historical benchmark and limitations

The earlier results are reproduced separately from the archived GPT-4.1-mini prompt and responses; see `data/output/historical_gpt41mini_v1/run.json` and its sensitivity tables.

| Measure | Procurement | FDI |
|---|---:|---:|
| Scored acts | 29 | 19 |
| Directed typed relations | 63 | 22 |
| Distinct diffusion pairs | 61 | 17 |
| Mean local hybridity | 0.433268 | 0.484019 |
| Mean global hybridity | 0.456546 | 0.584452 |
| Eligible acts | 19 | 6 |
| Accepted partitions | 12 | 4 |
| Paired post-split local mean | 0.318561 | 0.413704 |
| Relative paired reduction | 26.47% | 14.53% |
| Represented typed relations | 55/63 | 15/22 |
| Coverage | 87.30% | 68.18% |
| Post-split typed routes | 70 | 16 |
| Post-split ordered pairs | 68 | 16 |
| Isolated nodes / all post-split nodes | 14/47 | 8/24 |
| Exploratory post-split global mean | 0.393103 | 0.453736 |


The corpora differ in language, selection, instrument types and edge conventions; procurement acquisition involves study-specific documentary review. Low L3 shares can reflect sampling or classifier behavior. Structural validity, inter-model agreement, sensitivity and institutional alignment cannot establish semantic accuracy. Unassigned and technically excluded text affect estimates. Unresolved redistribution routes prevent interpreting post-split network means as full-network paired effects. The institutional study has only three documents per group and varying structural-unit granularity; H4 uses visible headings and no independent annotation. No new experiments or human ground truth are claimed.

## Reproduction artifacts

The five data roots are `data/raw/` (acquisition tables), `data/snapshots/` (frozen documents and corpora), `data/archives/` (immutable model records), `data/provenance/` (manifests, documentary evidence and Institutional Alignment protocol) and `data/output/` (analytical artifacts). The canonical act-level table is `nodes_hybridity.csv` in each native model/domain output; the formerly identical `reaggregated/nodes_hybridity_byarticle.csv` is no longer emitted. Model-specific outputs remain self-contained even where their fixed input graph or article status tables match exactly.

The Luna, historical GPT-4.1-mini and Institutional Alignment checkpoint archives are lossless `records.zip` files in `data/archives/luna/`, `data/archives/historical/` and `data/archives/institutional_alignment_luna/`. Original member names and record bytes are preserved. The historical hash inventory retains its original logical names; these are archive identifiers, not filesystem dependencies. Qwen's original `checkpoint_sources.zip`, effective classification JSONL and verification summaries remain distinct inputs.

From the repository root, reproduce the approved analyses using empty destinations:

```sh
python -B -m scripts.analysis.compare_luna_qwen --stage reproduction/definitive
python -B -m scripts.classification.qwen consolidate --source-archive data/archives/qwen4/checkpoint_sources.zip --stage reproduction/qwen_replay
python -B -m scripts.utilities.rebuild_offline --stage reproduction/historical
```

Execute notebook 06 for Institutional Alignment. The code for acquisition, classification, analysis and offline/rendering utilities is organized under `scripts/acquisition/`, `scripts/classification/`, `scripts/analysis/` and `scripts/utilities/`; see [README.md](README.md) for the complete workflow. These commands do not initiate inference. The choice of GPT-6 Luna for the primary figures and site remains unchanged.
