# Data and derived-material attribution

The original Python source in this repository is MIT-licensed. That license does not relicense third-party data.

**Source:** AGBD-Lite, a subset of AGBD, published by the Photogrammetry and Remote Sensing Lab, ETH Zurich, at <https://huggingface.co/datasets/prs-eth/AGBD-Lite>.

**Authors and citation:** Ghjulia Sialelli, Torben Peters, Jan D. Wegner and Konrad Schindler (2025). *AGBD: A Global-scale Biomass Dataset*. ISPRS Annals X-G-2025, 829–838. <https://doi.org/10.5194/isprs-annals-X-G-2025-829-2025>.

**License:** [Creative Commons Attribution–NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/). [Full legal terms](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en). Attribution and noncommercial restrictions apply. No endorsement by the dataset authors is implied.

**Changes made here:** selected centre-pixel forest observations, removed invalid optical observations and spatial-edge buffers, computed 3×3-window optical/radar/terrain features, introduced new spatial partitions, trained independent regressors, and calculated predictions, uncertainty audits and conditional carbon-density values. The source HDF5 is not bundled; the derived feature table is bundled.

The European follow-up under `europe/` uses the same dataset license: its feature table, prediction/calibration tables and data-derived charts are also CC BY-NC 4.0.

These terms apply to `data/biomass_features.csv.gz`, derived numerical results and prediction tables under `results/`, and data-derived figures under `assets/`, including when those figures are embedded in documentation. Preserve this attribution and license information with redistribution of those materials. The source revision and checksums are recorded in `data/provenance.json`.

For the v0.2 research release, the data-derived trained artifacts under `europe/research/results/`, the example image/feature files, and their predictions are distributed with the same CC BY-NC 4.0 attribution/noncommercial terms. This does not change the MIT license for the original Python implementation.

The industry audit under `europe/industry/` additionally recovers scalar metadata from [AGBD_raw](https://huggingface.co/datasets/prs-eth/AGBD_raw), revision `4cdb0d2a6b82574dd0db060d09a966438b66b18c`, from the same authors and under CC BY-NC 4.0. Recovered metadata, feature summaries, prediction comparisons and simulation results retain these attribution/noncommercial terms. The AGBref v2 coverage audit describes a separate CC BY 4.0 reference; that reference archive is not redistributed here. See `metadata_provenance.json` and `external_reference_audit.json` for provenance.
