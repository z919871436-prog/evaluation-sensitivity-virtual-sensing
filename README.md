# Testing evaluation sensitivity for future model choice in virtual sensing

Scientific source and aggregate-input resources for the associated paper.

This software documents evaluation-protocol sensitivity, held-out sensitivity prediction, ordering and default regret, and a fixed future-model-choice experiment. It includes the computational methods and stored aggregate inputs for figure/table reproduction. It does not demonstrate external validation or reliable selection gains.

## Structure

- `src/original/`: splits, Ridge/RF/LSTM evaluation, sensitivity aggregation, held-out prediction and ordering.
- `src/actionability/`: eligibility, preprocessing, five models, selectors, regret, bootstrap and numerical checks. `workflow/` contains the historical execution dependencies.
- `src/acquisition/` and `config/`: task construction, schemas, source identities and registry.
- `src/legacy/`: ancillary window/stride and guard-gap analysis, including a private environmental input adapter.
- `environment/`: original dependency versions and separate rendering requirements.
- `scripts/`: figure and table renderers.
- `source_data/` and `derived_results/`: stored aggregate records; no raw measurements.
- `docs/`: data boundary, workflow and known portability limits.

## Environment

Use an isolated Python environment. The experimental runtime and presentation runtime differ; consult `environment/original_runtime.txt`, `runtime_versions.json`, and requirements files before installation. The requirements lock records direct packages, not a complete transitive lock. Installation duration and cross-platform compatibility have not been independently measured. Consult the recorded hardware/runtime details for each workflow; the original and actionability implementations have different execution configurations.

```text
python -m venv .venv
python -m pip install -r environment/requirements-lock.txt
python -B scripts/static_check.py
```

Activate the isolated environment before installing. Static checking parses code and checks display-input files only. It does not import experimental modules or fit models.

## Source acquisition and access

See `data_acquisition/README.md` and `config/task_registry.csv` for original repositories, selected files, target/predictor fields, cadence, and recorded source/task-view hashes. Retrieve the specified source version directly and respect its terms. Public download availability does not imply redistribution permission. No third-party raw dataset is bundled.

The ancillary private environmental measurements are absent. Their schema is documented in `docs/DATA_BOUNDARY.md`; access follows the manuscript Data Availability conditions. This package grants no additional access or redistribution rights.

## Workflow and expected outputs

Follow `docs/WORKFLOW.md`. Scientific drivers are supplied for inspection and controlled staging; they are not turnkey commands from this directory. Missing historical execution bindings must be resolved before a full rerun. Do not bypass integrity checks. A clean-environment raw-to-result rerun has not been demonstrated.

After establishing a separate output workspace, presentation-only commands are:

```text
python -B scripts/render_all_figures.py
python -B scripts/render_tables.py
```

These read stored aggregate CSVs and produce figure PDF/SVG/PNG and complete HTML tables. Create output directories `figures`, `previews`, `tables` and `qa` before rendering. The scripts retain historical asset keys; `docs/FIGURE_NUMBERING.csv` maps these to manuscript numbering. The release-preparation check reproduced aggregate outputs in an isolated directory; see `docs/REPRODUCTION_STATUS.md` for the comparison results. The existing tables contain approved display rounding; full-precision companion CSVs remain authoritative.

## Reproducibility limits

The data acquisition, execution-root bindings and full historical run layout require staging. Static syntax success is not evidence that those workflows execute end to end. The included workflow source retains compatibility identifiers and audit-output strings; see the workflow document before staging. No full-run runtime guarantee is provided. Repository and persistent identifiers will be added after publication.

## Licence and attribution

Licensed under the BSD 3-Clause License. Copyright (c) 2026 Gezhi Zhao. See `LICENSE`. This software licence does not grant rights to external datasets or software dependencies, which retain their own terms.

## Citation

Gezhi Zhao is the software author. Cite the associated paper by Gezhi Zhao, Yi-Fei Tan, Hezerul Bin Abdul Karim and Ching King Chia, **Testing evaluation sensitivity for future model choice in virtual sensing** (unpublished manuscript, 2026), and this software. `CITATION.cff` provides machine-readable attribution. No paper DOI is currently asserted.
