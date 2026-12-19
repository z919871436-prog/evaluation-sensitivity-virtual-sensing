> Historical v1.0.0 scope. See the [current guide](../README.md) for the extension and its separate checks.

# Reproduction status

Static syntax and source-input checks pass. All 37 Python files retain their approved source bytes. The existing generated-array example passes all seven tests in the recorded Python 3.10 environment (about 16 seconds wall-clock including interpreter startup in this check). It includes a tiny Ridge fit on generated arrays. This is not scientific validation of the paper.

Using the stored aggregate inputs, all six main and four ancillary figures reproduce as 30 byte-identical PDF/SVG/PNG assets. The 34 complete HTML table parts and table index also match their retained references. The figure renderer reported no text-bounds warnings. Figure and table script wall-clock times were approximately 14 and 12 seconds respectively on this machine; these are observations, not hardware-independent promises. No models on paper datasets, headline summaries or uncertainty intervals were recalculated.

A complete clean-environment raw-to-result rerun has not been demonstrated. Historical directory layouts, input manifests, structural indices and commitment controls still require staging. Installation duration is unmeasured. The existing environment was used, not a newly installed clean environment. Consult WORKFLOW.md and environment records before attempting a full reproduction.
