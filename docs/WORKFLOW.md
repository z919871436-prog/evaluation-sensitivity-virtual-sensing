> Historical v1.0.0 scope. See the [current guide](../README.md) for the extension and its separate checks.

# Reproduction sequence and limitations

1. Acquire exact source releases using the registry; verify selected-file and task-view identities. Build task views with the acquisition adapters. Sources requiring authorization remain subject to provider rules.
2. Original analysis: `prepare.py` constructs splits/transforms, `runner.py` fits the three model classes, `aggregate_and_verify.py` aggregates E/M, `run_m04b.py` performs held-out prediction, and `run_m05.py` performs ordering/default-regret analysis. These sources retain their historical relative directory layout and require the referenced design/eligibility manifests. They are not executable from the portable tree without staging.
3. Actionability: `eligibility.construct` builds R/C/P/H/F indices; `preprocessing` uses history-only fits. `workflow/prepare_family.py` exports views, then future predictors only after commitments, and scoring labels only after prediction commitment. `models.fit/predict`, `decision.aggregate/select`, `metrics`, `statistics_frozen` and `numerical` implement the reported calculations. `provenance.py` supplies the shared commitment helper.
4. Historical drivers retain launch-control dependencies. Configure fresh destination roots and compatible input manifests in an isolated reproduction workspace; never reuse an archived launch authorization. A portable orchestration replacement and independent installation/run check remain required before claiming turnkey reproducibility. Do not weaken data-access ordering to make a demo run.
5. Ancillary analysis: `legacy/prepare.py`, `run.py`, `analyze.py` with `common.py`; private raw records are not supplied.
6. Presentation commands use included derived records. Create the expected output directories before rendering. Full fitting, bootstrap, influence and regret computations were not executed for this candidate.

Known missing bindings include structural-index files, authority roots, design/hash manifests and historical job layout. Algorithm source is supplied; this document does not represent a successful full scientific rerun. The existing generated-array interface example passes; a complete raw-to-result demonstration and installation duration remain unverified. No replacement data have been fabricated.
