# An LLM-Based Framework for Measuring Legal Complexity Through Functional Hybridity

## Research objective

The study asks how several regulatory functions coexist within legal acts, how the profiles change when related acts enter the measurement, and how much functional mixing remains under a constrained regrouping of articles. Hybridity operationalizes one dimension of legal complexity. It does not measure comprehension, compliance costs or legislative quality.

## Functional taxonomy

The classification adapts the Lamfalussy levels to spans of text. L1 covers framework principles, scope, core rights, institutional powers and delegation. L2 specifies binding operational details, procedures, thresholds and implementation. L3 covers non-binding guidance and supervisory convergence. L4 covers monitoring, inspection, sanctions and enforcement. A function is inferred from the provision's role. Neither the instrument's formal rank nor its issuing authority determines the label. The precise decision rules are in [the classification prompt](prompts/classification.txt).

## Samples and networks

**Public procurement.** A study-specific catalogue combines 28 Italian instruments and three EU directives. The Italian inputs preserve Normattiva navigation, versioned article pages and additional pages needed for multipart provisions. The collection procedure also supports a Gazzetta Ufficiale PDF fallback. The sample ledger determines textual inclusion. Structured bodies, paragraph boundaries and suffixes distinguish substantive articles from editorial material. The Italian inventory records 760 whole-article notices, one prior exclusion and one non-admitted article. Whole repeal or suppression notices are recorded as unassigned outside inference. The retained Italian texts and directive articles give 1,271 target articles. Two acts have no scored profile (D.Lgs. 163/2006 and D.Lgs. 50/2016).

The fixed network combines historical reference extraction, model attribution, documentary review and directive implementation links. The input ledgers and supporting evidence are in [procurement provenance](data/provenance/procurement/). These decisions belong to corpus construction. They are neither independent ground truth nor routing instructions. Only edges with two scored endpoints enter analysis. This excludes 25 of 88 distinct directed typed relations.

**FDI screening.** The EUR-Lex workflow cleans identifiers, handles corrigenda, filters instrument types and restricts relations and EuroVoc assignments to retained nodes. The prepared tables contain 62,244 nodes, 187,514 relations and 222,601 concept assignments. The query “foreign direct investment screening” and EuroVoc names are embedded with all-mpnet-base-v2. For query vector \(q\) and concept vector \(v_c\), the selection score is

\[
s_c=\frac{q^\top v_c}{\lVert q\rVert_2\lVert v_c\rVert_2}.
\]

Thematic selection retains the top 20 concepts among those with \(s_c\geq0.25\). An act needs at least two matching concept assignments. After CELEX deduplication, the induced graph contains 19 acts and 22 typed relations. Offline recomputation from the supplied tables and local model reproduced both sets. The frozen English texts supply 164 whole articles, separated by structural article boundaries, and preambles for legal-basis evidence. Acquisition of current web texts may yield other versions.

## Inference and eligibility

The archived model is gpt-4.1-mini-2025-04-14, with temperature zero and strict JSON Schema. Each request includes one indexed unit and up to 40,000 characters of supporting document context. The target is independent of that context limit. The standard output allowance is 8,000 tokens. One archived request for article 1 of Law 145/2018 uses 32,768. Word indices are one-based, inclusive and defined by whitespace splitting. Output tokens and indexed words are different quantities.

Articles longer than 3,200 words are packed at verified paragraph boundaries, using list items for oversized paragraphs. In this sample all such cases are Italian. The 1,271 procurement articles yield 1,322 units. FDI has 164 units. Fragments are restored in sequence with their original offsets. Numbered editorial notices and update notes omitted from the request are restored as unassigned. Explicit unassigned spans remain in the coverage denominator.

Validation checks completion, refusal, JSON keys, identifiers, labels, reasons, interval bounds and exhaustive coverage. The effective partition can consolidate same-label overlaps, remove empty unassigned intervals and mark verified structural positions such as paragraph numbers and update references. Ambiguous overlaps, out-of-range indices and substantive gaps cannot be scored. A separate recovery request can supply a complete response. Original attempts remain available. Missing responses or API failures prevent a complete rebuild. An unresolved invalid fragment excludes its entire article. Article 204 of D.Lgs. 36/2023 remains excluded for incomplete coverage.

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

Unchanged relations account for 29 procurement and three FDI cases. Automatic localization represents another 26 and 12 respectively. Procurement leaves three citations, three implementation links, one amendment and one repeal unresolved. FDI leaves two citations and five annex amendments unresolved. The new network uses the same diffusion conventions on intact and block profiles. Its global mean weights every resulting node equally, including isolated nodes. Changed populations, missing routes and different connectivity make that mean exploratory.

## Empirical results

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

## Sensitivity, limitations and reproducibility

The Cartesian product of local thresholds (0.30, 0.35, 0.40), minimum article counts (6, 8, 10), minimum block sizes (3, 4, 5) and acceptance thresholds (0.25, 0.30, 0.35) yields 81 equally represented paired reductions per corpus. Diffusion varies propagation over 0.25, 0.50 and 0.75 with stored or unit weights per diffusion edge. FDI already uses unit weights.

| Sensitivity statistic | Procurement | FDI |
|---|---:|---:|
| Minimum paired reduction | 15.26% | 11.92% |
| Median paired reduction | 24.65% | 14.53% |
| Maximum paired reduction | 31.36% | 20.39% |
| Mean global range across six settings | 0.4477–0.4642 | 0.5514–0.6040 |

These are parameter ranges, not confidence intervals. The samples differ in language, selection, legal instruments and edge conventions. The low L3 share may reflect sampling or classification behavior. Structural validity cannot demonstrate semantic validity. Complex lists, indirect references, nested quotations and version differences can impair localization. Independent annotation and replication with another model remain separate research tasks.

The [offline entry point](scripts/rebuild_offline.py) uses frozen inputs and identity-checked checkpoints. The [run summary](data/output/run.json), per-corpus classification audits, article and act tables, routing evidence and [sensitivity tables](data/output/robustness/) provide the numerical record. Display values are rounded only for reporting.
