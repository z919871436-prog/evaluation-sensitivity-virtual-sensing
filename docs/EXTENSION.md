# Scientific implementation and verification boundary

## From the original study to the extension

All original Python modules, the historical dependency specifications, the original aggregate source tables and the licence are retained. The original [workflow](WORKFLOW.md) and [status](REPRODUCTION_STATUS.md) describe the earlier software. Its acquisition and campaign scripts retain historical directory conventions and require local source bindings. The new commands in the root guide are portable entry points for the extensions. They do not require execution of the older supervisors.

* In src/original, prepare and split_dry_run define task windows and splits, runner executes Ridge, RF and LSTM, aggregate_and_verify aggregates contrasts, run_m04b implements held-out prediction and run_m05 implements model ordering and cross-fitted default regret. The original E comparison covers 24 families, M covers 23.
* In src/actionability, eligibility and preprocessing build the fixed comparison. Models, decision, numerical and statistics_frozen define the five candidate classes, selectors, regret checks and original statistics. The original ancillary window and guard comparisons live in src/legacy.
* Within extension, eligibility, numerical, design/protocol_rules and model_ops preserve the original scientific functions. Preparation extracts support, scaling and encoding from the execution broker. Engine retains the worker's estimators, CPU optimizer, initialization, clipping and precision. It uses synchronous prediction callbacks and an in-memory best state instead of process polling and checkpoint transport. Train implements the campaign loops, decision gates and post-prediction scoring. This is an in-process scientific boundary, not an OS security sandbox or a restart daemon.
* The paired comparison code in matched retains the split, sampling, calibration and aggregation steps. It starts reconstruction at 1,872 saved native MAEs joined to the matched job manifest. Its upstream training campaign is outside this release. No new matched model is fitted.

## Constructing registered inputs

1. Match each family, provider URL, historical source and access class in config/task_registry.csv. Obtain any necessary provider permission. Confirm the selected station, time range, resolution and channel identity against the original source. Some acquisition dependencies are multi-file. A checksum for a selected artifact need not match a newly downloaded container.
2. Inspect src/acquisition/harden.py and harden_new.py for the original channel joins, masks and timestamp parsing. Use prepare_feasibility.py for the ordered F task views, and ingest.py with config/sd02_task_specification.json for N sources. Preserve native timestamp rules, backward-only joins where specified and missingness. The adapters refer to historical staging directories and source records that must be supplied or mapped locally. They are not automatic public downloaders. Use config/task_specification.json and extension/design/families.json for the final predictor order and target. Preserve F025 channel 00400 and other leading zeros as text.
3. For the historical route supply trusted FAMILY.pkl dataframes with time, target and predictor columns, in the registered order and original serialization. Never unpickle arbitrary downloads. The optional staging reader checks the registered bytes first and exports elapsed seconds relative to row zero, target and predictors, with a file manifest. The training reader uses round-trip floating-point parsing. An independently recreated pickle may differ by serialization or package version. An identity mismatch blocks the registered path. Use custom mode for compatible new series, keeping that result outside the study. The registered audit requires the same trusted inputs but exports only aggregate checks.
4. The historical route uses the saved fixed-class validation and seed losses for the baseline. It refits only E1 and changed E2 jobs. Study outputs are separate from stored-result reconstruction. After all predictions are closed, the study path compares its seed losses, rule identities and regrets with the published-input layer. The stored-result demo never overwrites its source CSVs. It expects complete, unmodified inputs. The check script compares outputs with reference CSVs.
5. A full independent rerun would also require re-creating the original source bindings and fixed baseline and, for the matched diagnostic from scratch, the separate matched training history. Nothing in the demos certifies that rerun.

## Estimation and isolation

**Eligibility.** The first eligible calibration prefix has at least 128 valid pairs spanning at least 127 nominal intervals. Its target interquartile range Q must be positive. The remainder is divided chronologically at four fifths. Construct eligible width-four supports within each block using complete predictors, a finite endpoint target and no gap greater than 1.5 nominal intervals. The eligibility mask uses target availability. Only calibration target values enter Q. No future target values enter the fitting packet.

**E1.** R uses random validation endpoints drawn with PCG64 seed 11. C holds out the last fifth. P removes C training supports intersecting validation, and H uses all eligible historical endpoints. Every parent independently evaluates four configurations per class at 80% and 100% historical prefixes. Split each prefix at 70% and 85%, purge overlapping four-row supports and enforce at least 100/20/20 endpoints for fit, stopping and scoring. Numeric scaling and sorted vocabularies use unique fit-support rows. Target scaling uses fit endpoints. Unknown categories encode as all zero. The stopping callback sees predictions and compares native MAE with the prior best minus 1e-12 Q. Restore the best epoch after ten stale epochs or a cap of 100. The configuration mean uses both origins for each seed. Choose the first within 1e-12 times the maximum candidate loss of the minimum. Transfer the ceiling of the two best epochs' mean for the chosen configuration separately for each seed. Initialize each parent refit afresh. The held-out H predictions are shared across selectors.

**E2.** The cadence cap is min(4, 1 + floor(1800 / nominal seconds)). Use the original width-four endpoints throughout. Width one is contemporaneous. Nominal span is (W − 1) times cadence. Actual spans use timestamps and can differ. inputs/E2_span.csv retains both for eight subsets per family, including task-session counters. Shortening never admits a new endpoint. Thirteen unchanged families reuse the original computations, including all 676 view/model/seed entries. Eleven changed families require 572 fits. Fixed neural fits use 30 epochs. This is a short-window sensitivity analysis, with no claim of optimal duration.

**Scoring and E3.** Fit order follows Ridge, RF, HGB, MLP, LSTM. Ridge seed is 0, the others use 101, 203 and 307. Average scalar seed MAEs, never predictions. B2 and B3 take the exact first minimum in C or P. PRR minimizes maximum then mean excess and then C loss, applying 1e-12 times the maximum retained loss at each step and using class order for remaining ties. RCP retains R/C/P and CP retains only C/P. CP is evaluated on the fixed procedure. Store decisions and H predictions before reading future truth for scoring. Compute regret within each procedure as (selected MAE − minimum class MAE) / max(minimum class MAE, 1e−6 Q). A positive B2−PRR favours PRR. A positive RCP−CP favours CP.

## Seven retrospective diagnostics

The associations concern RCP−CP. They describe observed differences and do not establish causal mechanisms.

| Input timing | Quantity and computation | Verification starting point |
|---|---|---|
| History | R train/validation support intersection divided by unique validation support size | support counts or original task views |
| History | Average discordance across R/C, R/P and C/P | fixed validation losses |
| Future predictors | Average channel distance on unique H and F supports, empirical KS for numeric inputs and total variation for categorical inputs | channel distances or original task views |
| Future labels | Two-sample empirical KS at H and F target endpoints | saved KS or original task views |
| Future errors | Five-class mean of (F MAE − C MAE) / Q | validation and future losses |
| Future errors | C versus F ranking discordance | validation and future losses |
| Future errors | Count-matched older minus recent MAE divided by Q | matched native MAEs |

Rank discordance averages the ten class pairs. Equal signs score zero, opposite signs one, and a tie on one side scores one half. The matched design splits H at the middle endpoint and excludes crossing supports. Each arm samples the same count, capped at 10,000, under partitions 11, 23 and 37. Average seed MAE within arm, then normalized differences across partitions and classes.

## Reconstruction

Reproduce uses paired family resampling, 10,000 draws per original stream with PCG64 seeds 20261014 (fixed comparison), 370101 (E1), 370201 (E2), 370202 (changed-window subset), 370301 (E3) and 370302 (associations). Percentile endpoints use linear interpolation. Spearman ranks use average ties. Marginal tails use each rule's own largest quarter, including fractional boundary weight. Influence removes one family at a time. Identity and count comparisons are exact. Numeric software checks use relative tolerance 1e−12 and absolute tolerance 1e−14, independently of the scientific tie rules.

Render draws Figs. 1–3, 5 and 7 and Supplementary Figs. 1 and 3. Display calls the original renderer for Figs. 4 and 6 and maps its SUPPFIG1 and SUPPFIG3 to Supplementary Figs. 2 and 4. It joins Table 1 by family name with a provider URL check. Tables 2–13 preserve original reader rows, including S12A for Table 13. Tables 14–24 use tables.py. Figure 2 retains “Positive contrasts favour random evaluation.” Source Data indices identify the 59 paper files and the analysis equivalents. Omitted archives duplicate original data or contain editorial inventories.

