# EU law network: functional hybridity

Companion research repository for **An LLM-Based Framework for Measuring Legal Complexity Through Functional Hybridity**. The workflow classifies provisions into four regulatory functions (L1–L4), aggregates assigned-word shares by article and act, measures normalized Shannon entropy, propagates profiles along legal relations, and evaluates deterministic decomposition and documentary edge routing. It does not claim semantic accuracy or actual legal simplification. [PAPER_REFERENCE.md](PAPER_REFERENCE.md) is the numerical and methodological reference for the paper.

## Repository map

| Path | Purpose |
|---|---|
| `notebooks/data_acquisition/` | 00 Italian procurement collection; 01 EUR-Lex table preparation; 02 EuroVoc thematic selection; 03 text enrichment. |
| `notebooks/04_layer_inference.ipynb` | Audit frozen model responses and coverage; no inference by default. |
| `notebooks/05_hybridity_analysis.ipynb` | Complete offline Luna–Qwen analysis including matched samples and sensitivity; historical mode is optional. |
| `notebooks/06_institutional_alignment.ipynb` | Source, protocol and H1–H4 reconstruction from the definitive archived Luna results. |
| `scripts/acquisition/` | Frozen corpus construction and Normattiva source handling. |
| `scripts/classification/` | Shared indexed request and validation logic, provider-specific Qwen and Luna workflows, and optional Institutional Alignment inference. |
| `scripts/analysis/` | Entropy, diffusion, splitting, routing, sensitivity, cross-model robustness, and Institutional Alignment. |
| `scripts/utilities/` | Immutable archive access, provenance verification, offline reconstruction and site generation. |
| `data/raw/`, `data/snapshots/` | EUR-Lex/EuroVoc input tables and frozen document snapshots. |
| `data/provenance/` | Study input/checkpoint hashes, procurement documentary review and source manifest. |
| `data/archives/historical/records.zip` | **Historical GPT-4.1-mini only**, lossless identity-keyed checkpoint archive (original logical manifest keys preserved). |
| `data/archives/luna/records.zip` | Definitive GPT-6 Luna procurement and FDI raw attempts, protocol, recovery inventory and final diagnostics. |
| `data/archives/qwen4/` | Qwen4 effective classifications and diagnostics; exact source checkpoint ZIP and manifest. |
| `data/archives/institutional_alignment_luna/records.zip` | Definitive nine-document archive, checkpoints, recovery history and manifest. |
| `data/provenance/institutional_alignment/` | Frozen alignment protocol and heading-based selection inventory. |
| `data/output/` | Model-specific native results, cross-model comparison, sensitivity and Institutional Alignment tables. |
| `figures/`, `visualization/`, `public/` | Deterministic primary Luna figures, visualization template and generated procurement site. |
| `tests/` | Offline automated regression and validation tests. |

`work/` and `reproduction/` are disposable local execution destinations, not scientific inputs. The former may be used for explicitly requested new inference; the latter is used for offline notebook exports. No API credentials, model server, external source retrieval or embeddings model is needed for the default offline workflow.

For example, the Institutional Alignment study has four components. The selection rules and protocol are in `data/provenance/institutional_alignment/`, the source texts in `data/snapshots/institutional_alignment/`, the model responses in `data/archives/institutional_alignment_luna/`, and the calculated tables in `data/output/institutional_alignment/`. The manifests in `data/provenance/` record the origin and integrity of the main study inputs.

## Setup

Use Python 3.13 (the verified development environment), preferably in a fresh virtual environment. Install the pinned requirements, which include packages used only for optional online acquisition, embedding and inference. Installation itself requires access to a package index unless wheels are already available locally.

```sh
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# POSIX: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -q
```

Run the seven numbered notebooks in order from this repository. Cell switches for re-fetching sources, reselecting the EuroVoc theme and inference are disabled by default. Notebook 01 generates the tables in `reproduction/processed/`. Run it before enabling reselection in notebook 02. The default analyses use frozen snapshots. Do not overwrite any archived source or classification. All stored paths are repository-relative.

## Data and corpus construction

Public procurement uses a study-specific Italian Normattiva catalogue plus EU directives, preserving official identifiers, text/version snapshots, article fragments, reviewed cross-references and documentary evidence. The fixed network includes study-specific review decisions; the acquisition process is not a fully generalizable Italian retrieval pipeline. FDI screening uses EUR-Lex and EuroVoc: prepared nodes, directed typed relations and concept assignments; cosine similarity of the query `foreign direct investment screening` and concept names with all-mpnet-base-v2, top 20 concepts with similarity >=0.25, at least two matching concepts per act; CELEX deduplication and induced network. Current online texts can differ from frozen versions. See the input/source manifests and [PAPER_REFERENCE.md](PAPER_REFERENCE.md).

The current prompt defines regulatory functions instead of formal instrument rank: L1 fundamental framework and institutional architecture; L2 operational specification; L3 guidance and convergence; L4 compliance monitoring and enforcement. Specifically assigned L2–L4 tasks are classified by function, and precise fundamental choices may remain L1. Four semantic abstention codes are distinct from technical failure (`NO_SUBSTANTIVE_CONTENT`, `INSUFFICIENT_CONTEXT`, `UNDETERMINED_FUNCTION`, `MULTIPLE_FUNCTIONS`). The legacy prompt `prompts/classification_gpt41mini_v1.txt` must remain byte-identical.

Indexed target words use whitespace splitting and inclusive 1-based intervals. Source articles larger than 3,200 words are split at verified structural boundaries and reaggregated. Responses undergo identity, exhaustive span coverage, bounds, schema, reason and overlap checks. Deterministic structural/editorial words and legitimate abstentions are excluded from functional shares; failed fragments exclude the entire article. Retain the source-word denominator, including all excluded words, for coverage reporting. See the actual model configurations, request hashes and original attempts in the archives.

## Reproduction without inference

Run commands as Python modules from the repository root. The Luna, historical and Institutional Alignment ZIPs preserve the exact bytes and original relative member names. Replay reads their members directly, verifying the frozen manifests; no manual extraction is required. Qwen's original source ZIP is read directly during independent consolidation; its compact effective JSONL and coverage summaries are retained as validated analytical inputs, not duplicate checkpoint trees.

Use empty destinations. The default comparison uses the final immutable archives, replays Luna recovery, validates Qwen records, reconstructs the native analytic tables, then recomputes matched article samples, confusion, boundary agreement, robustness and both sensitivity grids. No live requests are made.

```sh
python -B -m scripts.analysis.compare_luna_qwen --stage reproduction/definitive
```

Generated Luna native tables are in the stage's `data/output/appalti_it` and `data/output/fdi_screening`; Qwen native tables are under `data/output/qwen4/`. The versioned results in this repository place Luna under `data/output/luna/`. The stage's `comparison.json` corresponds to `data/output/comparison.json`; the stage's `data/output/robustness/` contains the comparative CSVs. The main model uses GPT-6 Luna for the regenerated procurement figures and site; `--no-visuals` skips rendering only. Qwen is a comparator, not a ground truth.

Additional independent archival checks:

```sh
python -B -m scripts.classification.qwen consolidate --source-archive data/archives/qwen4/checkpoint_sources.zip --stage reproduction/qwen_replay
python -B -m scripts.utilities.rebuild_offline --qwen-bundle data/archives/qwen4 --stage reproduction/qwen_native
python -B -m scripts.utilities.rebuild_offline --stage reproduction/historical
```

The historical rebuild uses only the historical prompt/checkpoints and keeps historical results distinct from current model outputs. The unified analysis computes per-article profiles, equal-article act profiles, local normalized entropy, relation-normalized diffusion (lambda 0.5), constrained dominance-based splitting, documentary routing and post-split network scores. The paired local reduction keeps the original act population; exploratory post-split global entropy instead uses the changed population and only represented routes. Sensitivity uses 81 pre-validation splitting settings and six diffusion settings, for each model and native/matched sample. Exact definitions and denominators are in PAPER_REFERENCE.

For Institutional Alignment, execute notebook 06; it verifies the official-source and classification hashes and reconstructs unit diagnostics, document/group profiles, H1–H3 family and aggregate contrasts and the H4 within-document/heading-excluded sensitivity. The nine-document independent sample supports exploratory institutional alignment only, not a provision-level ground truth. The detailed frozen protocol is in [data/provenance/institutional_alignment/README.md](data/provenance/institutional_alignment/README.md).

## Optional online acquisition and inference

The acquisition notebooks preserve optional source refresh and reselection settings; enabling them can require network access, source versions or downloading a local embeddings model. Never enable new inference to reproduce archived results. If a separate authorized new experiment is required, use new destinations with the explicit CLI options of `python -m scripts.classification.qwen`, `python -m scripts.classification.luna prepare`, `python -m scripts.classification.luna run` and `python -m scripts.classification.institutional_alignment`. Inspect `--help`, model configuration and budget before enabling requests. A local Qwen server is needed only for Qwen inference. Keep credentials in local environment variables and exclude all `.env*` files from distribution.

## Interactive visualization

The checked-in site uses the definitive Luna procurement results. Serve it locally (D3 is embedded in the template):

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory public
```

Open `http://127.0.0.1:8000/`. It displays initial and post-decomposition graphs, local/global entropy, article profiles and provision spans. The post-split view reports unresolved routes and changed node populations. Rebuild the versioned site from the versioned Luna tables with `python -m scripts.utilities.build_public`; the comparison command builds a fresh site directly from reconstructed tables. No manual result values should be edited in the HTML.

## Distribution, attribution and anonymity

The source snapshots are research copies, not authoritative legal advice or authentic official texts. Normattiva's [legal notice](https://www.normattiva.it/staticPage/legal) permits reproduction of texts with attribution, indication of non-authentic character and free availability. The [EUR-Lex legal notice](https://eur-lex.europa.eu/content/legal-notice/legal-notice.html?locale=en) permits reuse of most legal texts; EU-owned consolidated/editorial content is under CC BY 4.0, requiring attribution and indication of modifications. Institutional sources include ESMA guidelines (source identifiers and exact URLs in the protocol); check each document's copyright notice and third-party material before redistribution. The stored derived text, segmentation, classifications and analyses are research transformations. Original HTML/PDF layout, logos and third-party content may have separate rights. The raw EUR-Lex/EuroVoc graph table provenance and any applicable original dataset licence must be confirmed before external distribution; do not infer a licence for the repository merely because legal texts are public.

For an anonymous review package, export only the working-tree distribution files, exclude `.git`, `.venv`, `.env*`, `work/` and `reproduction/`, omit the identifying `CITATION.cff`, and do not link the public named repository or deployment. Review notebook metadata, source identifiers, any author references and binary document metadata before upload. Retain scientific source attribution and provenance; do not remove original source institutions. No external publication is performed by the workflow.
## Final structural verification

A distribution-only copy (without Git metadata, local credentials, caches or `work/`) was tested with the existing Python 3.13 environment. All 76 automated tests passed and all seven default offline notebooks completed every code cell without errors. The three compact ZIPs were checked against all 4,489 original files before the loose checkpoint trees were removed. The prior hash inventories remain valid. Qwen's independent ZIP-based consolidation regenerated all six bundle files exactly.

The 54 retained native analytical files for Luna and Qwen, the eight cross-model CSVs, the comparative JSON and Luna run/inference metadata, all seven Institutional Alignment artifacts and three generated site files matched the preceding results byte-for-byte. The five figure PNGs matched exactly; the PDFs rendered identically despite differing creation metadata. The historical GPT-4.1-mini run metadata and sensitivity tables matched the preceding archived historical outputs exactly. The four former identical act-level CSV aliases were removed; `nodes_hybridity.csv` is the canonical table. Identical cross-model graph and status tables are kept as part of independently consumable native outputs.

The notebook execution harness returned a nonzero Windows process-exit code after reporting all seven notebook passes and an empty failure list, during kernel shutdown. The seven saved executed notebooks contain no cell errors, all code cells have execution counts, and the reconstructed artifacts were independently verified. The current restructuring did not reinstall dependencies or perform a manual browser interaction test. The generated static site matches the previously verified definitive Luna site, and `vercel.json` is unchanged. The earlier clean-install and external-source-licence checks remain release considerations. No new inference or external publication was performed.
