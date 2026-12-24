# Functional hybridity in legal networks

## 1. Project overview

This repository accompanies *An LLM-Based Framework for Measuring Legal Complexity Through Functional Hybridity*. It includes the source snapshots, archived model responses, deterministic analysis and interactive procurement network. Start with [the scientific reference](PAPER_REFERENCE.md) for definitions, denominators and results.

## 2. Research objective

The study quantifies how regulatory functions coexist in legal acts and examines how their distribution changes under network diffusion and constrained article regrouping.

## 3. Methodological framework

Provisions receive a framework (L1), operational (L2), convergence (L3), enforcement (L4) or unassigned label. Assigned words define each article profile. Equal article weights define each act profile. Normalized Shannon entropy measures mixing. Network diffusion propagates profiles. Deterministic decomposition groups articles by dominant function and automatically redistributes supported relations. The main comparison pairs each act with its own post-decomposition summary.

## 4. Repository structure

| Location | Role |
|---|---|
| notebooks/data_acquisition/ | Alternative Normattiva and EUR-Lex paths |
| notebooks/04, 05 and 06 | Classification, analysis and separate validation workflows |
| prompts/classification.txt | Authoritative prompt |
| scripts/ | Shared implementation and command-line entry points |
| data/raw/ and data/processed/ | EU source and prepared graph tables |
| data/snapshots/ | Frozen source material, inclusion ledger and initial networks |
| data/provenance/ | Input hashes, source inventory and procurement evidence |
| data/classifications/ | Immutable attempts, including unsuccessful responses |
| data/output/ | Reproducible corpus results, robustness tables and run metadata |
| figures/ | Figure sources and rendered PDF and PNG files |
| visualization/ and public/ | HTML template and deployable procurement site |
| tests/ | Offline checks and independent numerical expectations |
| work/ | Ignored local experiments and fresh reproductions |

## 5. Installation and dependencies

Use Python 3.13 and run commands from the repository root. The offline analysis and tests were verified with Python 3.13.3 and the versions of pandas, NumPy, Beautiful Soup, Matplotlib and tqdm pinned in requirements.txt. The full installation also includes Jupyter, acquisition libraries, sentence-transformers and the optional inference client.

Create a virtual environment and select its interpreter as the notebook kernel. On Windows, run the following commands in PowerShell. On macOS or Linux, use `python3.13` for the first command and `.venv/bin/python` for the remaining commands.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

For subsequent commands, use the same interpreter in place of `python` or activate the environment first. Installation requires internet access unless packages are available locally. No credentials are needed to reproduce the study.

| Task | Resources |
|---|---|
| Rebuild, tests, archived inference inspection, source checks | Local files only |
| Recompute thematic selection | Prepared EU tables and locally cached all-mpnet-base-v2 |
| Refresh source texts | Internet access and acquisition libraries |
| New hosted classification | Internet, provider credentials and explicit opt-in |
| View the prepared site | Local HTTP server. External fonts are optional. |

## 6. Sources and corpus construction

**Procurement.** Notebook 00 checks a study-specific Italian catalogue and linked EU directives. It can collect candidate material online. The fixed network includes documentary decisions that fresh extraction cannot reconstruct independently. The procurement evidence ledgers preserve source references, hashes and prior attribution. The initial typed edges and implementation links in the snapshots are the analysis inputs. The inclusion ledger supplies article IDs and source text. No historical functional predictions or prior block assignments are needed.

**FDI screening.** Notebook 01 cleans the raw graph and EuroVoc links into work/processed/. Notebook 02 supports thematic or CELEX seed selection. The study uses theme mode, the query “foreign direct investment screening”, top 20 concepts, minimum cosine similarity 0.25 and at least two matching assignments. Local recomputation recovered the same 19 CELEX identifiers and 22 typed relations. Notebook 03 checks frozen boundaries and optionally enriches a new selection online. Working exports stay separate from the study snapshots.

For another theme, change the query and output name in 02, then use that directory in 03. Review coverage and identifiers before analysis. A new corpus needs an adapter in corpus.py providing act and article IDs, text, context and verified boundaries for long units. Supply typed endpoints, weights and diffusion conventions. Check language-specific routing before interpreting coverage. The analysis entry point registers only the two study domains.

## 7. Configuration

Choose PROC or FDI in 04. In 05 select (PROC,), (FDI,) or both. Paths are resolved from the project root or a notebook subdirectory. Frozen inputs are verified against data/provenance/study_inputs.json. The default rebuild also checks the entire response archive against classifications.json. The provenance builder is for deliberately curated inputs. Do not refresh hashes to bypass an integrity failure.

## 8. Notebook execution order

- To reproduce archived results, open 05_hybridity_analysis.ipynb and run all cells. Each execution creates a new work/analysis-* directory.
- To inspect classification first, run 04_layer_inference.ipynb with LIVE disabled. It exports effective spans and diagnostics to a new working directory.
- For acquisition, use 00_procurement_extraction.ipynb or follow 01_data_cleaning.ipynb, 02_subgraph_extraction.ipynb and 03_text_enrichment.ipynb in order. External retrieval is disabled by default. Set RESELECT only after preparing the tables and caching the model.
- Reserve 06_ground_truth.ipynb for the separate validation study.

## 9. Functional classification

The archived model and request configuration are recorded in data/output/inference.json. The supporting context limit does not truncate indexed targets. Character offsets in routing evidence are zero-based and end-exclusive. Classification indices are one-based inclusive word positions. Technical fragments are reassembled before article scoring. Explicitly unassigned words are reported separately. A failed fragment excludes its entire article.

For new hosted inference only, set OPENAI_API_KEY through the environment or an untracked .env file, configure the call and spending limits, check the rate constants in classification.py and explicitly enable LIVE. Use a separate working cache and inspect pending markers before resuming. Recovery requests retain the original record. The cost guard is an estimate. Changing the text, configuration, prompt or request changes checkpoint identity.

**Open-weights replication.** Reuse targets, inference_units, request, parse_response and validated_units. Implement the provider adapter separately and record the actual model revision, tokenizer, decoding settings and usage. Preserve the same unit IDs, schema and prompt. Use an independent cache and matching Config in 05. Report structural failures and coverage before comparing scores. The hosted runner does not implement a local model backend.

**Validation handoff.** Run the following command from the root before opening 06 in notebooks/. It generates the ignored local copy `notebooks/prompt.txt` from `prompts/classification.txt`. It repairs Windows line-ending differences and stops if the local text has been edited. Keep only the canonical prompt under version control.

~~~sh
python -B scripts/classification.py --prepare-validation
~~~

The unchanged notebook uses data/processed/nodes_light.csv and an optional nodes_texts.csv cache. Metadata exist for 32014L0065, 32014R0600 and 32017R0565. Their full texts are absent from the study snapshots. The notebook can fetch missing texts and initiate paid inference. Review its independent extraction and scoring logic before comparing results. For the study sample, join by celex and articolo_id in the article table and use heatmaps.json for exact provision spans. Keep annotations separate from procurement review evidence.

## 10. Offline reproduction

Use an absent or empty destination. Repeating the command requires another empty directory. Neither the published output tables nor a model installation is required.

~~~sh
python -B scripts/rebuild_offline.py --stage work/reproduction
~~~

The command verifies source hashes, reconstructs classifications from archived responses, checks intervals, reaggregates fragments, calculates both networks and generates the sensitivity tables, figures and site. A missing checkpoint or unresolved API error stops the rebuild. The optional --domain argument selects appalti_it or fdi_screening. The --no-figures flag skips plotting.

## 11. Expected outputs

Read data/output/run.json under the selected destination. The repository includes the same scientific outputs for inspection.

| Measure | Procurement | FDI |
|---|---:|---:|
| Scored articles / acts | 1,258 / 29 | 162 / 19 |
| Mean local / global | 0.4333 / 0.4565 | 0.4840 / 0.5845 |
| Accepted partitions | 12 | 4 |
| Paired post-split local mean | 0.3186 | 0.4137 |
| Relative paired reduction | 26.47% | 14.53% |
| Represented typed relations | 55/63 | 15/22 |
| Exploratory post-split global mean | 0.3931 | 0.4537 |

Each corpus contains diagnostic and exclusion tables, reaggregated article and act profiles, diffusion inputs and scores, heatmaps.json and splits.json. The latter records block membership, documentary evidence, unresolved relations, post-split routes and node scores. The procurement figures read only regenerated tables and JSON.

## 12. Sensitivity analysis

The rebuild writes 81 threshold combinations and six diffusion settings per corpus to data/output/robustness/. The canonical flags identify the main specification. The paired reduction ranges from 15.26% to 31.36% for procurement and 11.92% to 20.39% for FDI.

## 13. Interactive visualization

Serve only the public directory and open http://127.0.0.1:8000/ in a browser. Use work/reproduction/public for a fresh build.

~~~sh
python -m http.server 8000 --bind 127.0.0.1 --directory public
~~~

The graph reports incomplete post-split coverage. Select a procurement act and article to inspect the provisions and unassigned words. Edit visualization/network_template.html for template changes. Regenerate the root site from the official tables with the following command.

~~~sh
python -B scripts/build_public.py
~~~

## 14. Automated tests

~~~sh
python -B -m unittest discover -s tests
~~~

The suite uses mocked provider responses and a fresh temporary reconstruction. Simulated failures can appear in the console. Regression checks cover metrics, coverage, evidence offsets, article profiles and sensitivity. No API key is required.

## 15. Reproducibility and limitations

Archived inference is the reproducible baseline. New model executions may differ. The procurement catalogue is study-specific. Semantic selection depends on the model and source snapshot. Missing routes and a changed node population limit global post-split comparisons. Local reductions are conditioned on acceptance and do not establish legal simplification. See [the methodological reference](PAPER_REFERENCE.md).

### Preparing a future anonymous review copy

Export a separate allowlisted tree without Git history, remotes, environment files, private settings, caches outside the study archive, working folders or logs. Omit the generated prompt alias. Review CITATION.cff, author attribution, deployment settings, public URLs and file metadata in that copy under the applicable submission rules. The original 06 notebook contains personal paths in saved outputs. Clear its outputs and inspect metadata in the review copy or exclude it if outside scope. Check provider identifiers, archived errors, source paths, PDF metadata and notebook outputs for identifying information. Preserve scientific inputs and provenance. Run the tests and a clean rebuild again before release.
