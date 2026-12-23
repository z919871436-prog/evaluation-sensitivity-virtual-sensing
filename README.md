# Testing evaluation sensitivity for future model choice in virtual sensing

**Software v1.1.0 · BSD-3-Clause**

Gezhi Zhao, Yi-Fei Tan, Hezerul Bin Abdul Karim and Ching King Chia

This repository contains the original three-class comparisons, held-out prediction, ordering and default regret, fixed five-class selection, and three exploratory extensions. Start with the saved results to inspect the paper. Use the synthetic series to exercise training. Neither demonstration establishes independent validation on new future blocks.

## System requirements

The tested host ran 64-bit Windows 11 (build 26100). Training used Python 3.10.20, NumPy 2.0.1, pandas 2.3.3, SciPy 1.15.3, scikit-learn 1.7.2, threadpoolctl 3.6.0 and PyTorch 2.5.1 on CPU, one worker, with deterministic algorithms. Analysis used Python 3.12.14, NumPy 2.2.6, pandas 2.2.3, SciPy 1.15.3, Matplotlib 3.10.3 and Pillow 13.0.0. The optional historical-view reader uses a separate Python 3.12 environment with NumPy 2.3.5 and pandas 3.0.1. Linux and macOS were not tested. A GPU is unnecessary.

Figures use locally available Arial and Matplotlib's DejaVu Sans. Without Arial, the renderer falls back to DejaVu Sans. Font substitution can change text extents. No fonts or dependencies are redistributed. Keep Python assertions enabled. Run each command from the extracted repository root in a writable working copy. Use a short path on Windows.

## Installation guide

Use separate Python installations and environments for the dependency sets. The commands below use the Windows Python launcher and a host pip with the --python option. With another launcher, substitute the corresponding interpreter paths. For other platforms select the CPU build of PyTorch. The version pins describe tested packages, not every transitive dependency.

~~~powershell
py -3.12 -m venv --without-pip analysis
py -3.12 -m pip --python analysis/Scripts/python.exe install --only-binary=:all: -r requirements-analysis.txt
py -3.10 -m venv --without-pip training
py -3.12 -m pip --python training/Scripts/python.exe install --only-binary=:all: -r requirements-training.txt
~~~

Observed creation and installation took 50.58 s for analysis (cached wheels) and 198.80 s for training (cache plus downloads, including a 203 MB PyTorch wheel). These are measurements on one host. Installation needs the matching Python interpreters and package-index access unless the packages are cached. Demos need no provider downloads.

## Demo

### Stored results and displays

~~~powershell
analysis/Scripts/python.exe -B scripts/static_check.py
analysis/Scripts/python.exe -B extension/diagnostics.py
analysis/Scripts/python.exe -B extension/reproduce.py
analysis/Scripts/python.exe -B extension/check.py
analysis/Scripts/python.exe -B extension/tables.py
analysis/Scripts/python.exe -B extension/render.py
analysis/Scripts/python.exe -B extension/display.py
~~~

A measured run of the six extension steps took 28.01 s in total. The eight statistical CSVs in `extension/rebuilt/` contain 240 choices, 1,032 family metrics, 24 Figure 7 rows, 37 interval rows, 415 omissions, 13 marginal tails, 11 differences of own tails and seven associations. Further checks cover six diagnostic aggregates per family, 90 domain records, 192 rank comparisons, 144 choice comparisons, 936 validation losses and 192 span records. The public demo takes target KS from saved values. Reference files are comparison targets only. No models are trained by these commands.

Two Markdown files reconstruct Supplementary Tables 1–24, including the family ID join. The first thirteen recover the existing reader tables at their published precision. The remaining eleven use the design and stored or reconstructed summaries. The eleven figures are written to `extension/artwork/` as editable SVG, PDF and PNG. Additional previews are not additional figures. See [coverage by object and source](docs/coverage.csv) and [methods](docs/EXTENSION.md). The original scripts and original numbering remain available.

### Synthetic training and selection

~~~powershell
training/Scripts/python.exe -B extension/train.py --mode plan
training/Scripts/python.exe -B extension/train.py --mode quick --output quick
training/Scripts/python.exe -B extension/train.py --mode synthetic --output demo
~~~

Plan checks the 24-family manifest without fitting. Quick runs the eight inner Ridge jobs and one all-history refit, predicts and scores, and explicitly marks the result partial (observed 5.47 s). Synthetic runs the full five-class demonstration (observed 26.30 s). Timings include interpreter startup and vary with hardware. Each output directory must be new.

Seed 3901 generates 480 observations at a nominal 900 s with a gap, a missing predictor, a missing target and a categorical channel. This family is outside the study. Only the demonstration restricts seeds to Ridge 0 and stochastic models 101. The original four candidates, two origins, R/C/P/H parents, support exclusions, sample floors and neural stopping limits remain active. Expect 180 E1 fits, 20 fixed fits and 20 E2 fits with width 3. The demo also checks the width-1 support, width-4 routing, matched-arm construction, train-only scaling, tie handling, checkpoint restoration and changed-target scoring.

Inspect `demo/SYNTHETIC/contract.json`, the procedure directories with per-fit records, selections, prediction receipts and seed losses, then `scores.json` and `postscore.json`. A successful run ends with `demo/done.json`. Never count an incomplete directory as a result. Do not share working directories containing targets, identifiers or fitted models.

## Instructions for use / full reproduction and data boundary

**Your own time series.** Use the generated `demo/task.json` and `demo/records.csv` as schema examples. Set the target, predictors, numeric subset and positive cadence in seconds. Use a strictly increasing numeric time_s column, one synchronous observation per row, numeric target and empty fields for missing values. Other predictors are categorical. Preserve column names as strings. The target cannot be a predictor. Keep calibration, history and future long enough for all eligibility and split tests. Custom runs use the full original seed sets and can be expensive.

~~~powershell
training/Scripts/python.exe -B extension/train.py --mode custom --data-root private/my_series --output private/custom_run
~~~

**Study inputs.** See the [family registry](config/task_registry.csv), [acquisition notes](data_acquisition/README.md), [data boundary](docs/DATA_BOUNDARY.md) and [extension guide](docs/EXTENSION.md). Obtain source releases from providers, honour access conditions and reconstruct each registered task view. No third-party or private raw measurements, individual predictions, historical weights or reference task pickles are supplied. Restricted ancillary records do not enter the 24-family selection study. Aggregate inputs cannot recover those measurements.

The following optional commands require the exact trusted local task views. They show the path for a separate full execution. The audit reads completed-study targets only for retrospective checks. Do not feed audit results to selection. Use a private workspace for these commands.

~~~powershell
py -3.12 -m venv --without-pip staging
py -3.12 -m pip --python staging/Scripts/python.exe install --only-binary=:all: -r requirements-staging.txt
staging/Scripts/python.exe -B extension/stage_views.py --data-root private/task_views --audit private/diagnostic_check.json
staging/Scripts/python.exe -B extension/stage_views.py --data-root private/task_views --output private/registered
training/Scripts/python.exe -B extension/train.py --mode study --data-root private/registered --output private/study_run
~~~

The historical task views were checked locally for identity, eligibility, endpoints and three raw-input diagnostics. The public study training path was checked by manifest and synthetic execution only. It requires the registered fixed baseline and verifies new procedure losses and selections separately from the supplied analysis. No independent provider-to-training rerun of the 24 families was performed. The 149.88 h historical record covers the original additional experiments on their original configuration. It excludes the earlier experiments and the matched-arm campaign and is not a runtime estimate.

## Citation and licence

Zhao, G., Tan, Y.-F., Abdul Karim, H. B., & Chia, C. K. (2026). *Testing evaluation sensitivity for future model choice in virtual sensing* (v1.1.0) [Software]. Zenodo. [https://doi.org/10.5281/zenodo.25431937](https://doi.org/10.5281/zenodo.25431937)

See [CITATION.cff](CITATION.cff) for author affiliations and ORCID iDs. The earlier [v1.0.0 archive](https://doi.org/10.5281/zenodo.23502697) covers the original analyses only.

Copyright (c) 2026 Gezhi Zhao. The [BSD-3-Clause licence](LICENSE) covers the software. It grants no rights to third-party databases, fonts or dependencies. See [dependency attribution](environment/third_party_software_manifest.csv). Provider terms continue to apply. The derived study summaries are supplied for reproducibility. No individual-level data licence is implied.

