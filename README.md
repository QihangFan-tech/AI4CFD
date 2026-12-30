# When Coarse-Grid Velocity Fits Misrank Learned RANS Closures for Predicting Wall-Force Changes

This package reproduces the PH29 numerical comparisons, LaTeX tables and vector plots from archived results. It covers one development reference, six preregistered Spalart–Allmaras (SA) references and one shear-stress transport (SST) reference. The two SST caps reuse the same data.

## Run the analysis

From the root of this package, use Python 3.9 in an isolated environment.

```sh
python -m pip install -r analysis/requirements.txt
python -B -X utf8 analysis/rebuild.py rebuilt
```

The calculation needs no network access after installation. It uses NumPy 1.26.4 and Matplotlib 3.5.2. Leave assertions enabled. The default destination, if omitted, is `analysis/rebuilt/`. The program reads the summaries, checks the records and writes the following outputs.

- `arithmetic.json` contains the numerical comparisons, input digests, endpoint ties, SST decomposition and model decisions. The copy in `analysis/` gives the expected results. Compare floating-point values using a tolerance of 1e-10 for cross-platform runs.
- `figures/` contains the four PDF figures. Plotting uses Times New Roman if installed and DejaVu Serif otherwise. Fonts and renderer versions may change the appearance.
- `tables/` contains 13 LaTeX source files for the 14 numbered tables, plus an auxiliary development decomposition in `transfer.tex`. The study design in Table 1 is written directly in the manuscript. The auxiliary decomposition supplies the unnumbered numerical example in Section 5.3.

## Trace the evidence

| Manuscript | Records and checks |
| --- | --- |
| Sections 3–4 | `analysis/history.json` and `analysis/supplement/wp2_history_extract.json` document the baseline. `v21_6seed_multiref_prereg.json` contains **all six** 22-component reference vectors under `seeds.*.w_star`. The code reconstructs them from the recorded seed, basis and perturbation norms. `v21_6seed_reference_vectors.json` contains the basis, baseline and four complete cases. |
| Sections 5.1–5.4 | `analysis/kdd2027_plot_data.json` supplies the processed SA and development diagnostics. The multireference summaries and the separate I3/O3 addendum and results preserve the failed coarse endpoints. The development traction split covers 34 endpoints. |
| Section 5.5 and Tables A7–A10 | `v21_sst_crossfamily_*` and `v21_sst_relaxcap_*` carry the protocols, frozen parameters and results at 0.60 and 2.00. The original run has no fine M result. The relaxed run has M, U and P on both grids. The logged G1 applies the original deployment cutoff of 0.5994 in both runs. The global multiplier for the 2.00 optimization is zero. |
| Section 6 and Tables 4 and A6 | The velocity comparisons use the arithmetic mean of two endpoint norms. `v21_sa_incff_full_precision.json` supplies the endpoint errors. The code solves each linear tie equation and checks the results against `v21_sa_endpoint_s_star.json`. Choices use velocity alone before reading the fine force loss. The near-tie example shows the provisional choice. |
| Appendix C | `analysis/supplement/sa_decision_rules.json` records the earlier SA decision code and provenance. `v21_o2_tight_cert_summary.json` supplies the O2 tolerance test. `v21_14k_uc_control_*` and `analysis/supplement/dev_tolerances.csv` document the development controls. |

The 23 original files in `v3_repro_bundle/` comprise 19 JSON records and four CFD driver scripts. The drivers document the solver workflow. Running them requires the original DAFoam/OpenFOAM installation, project modules, accepted cases and mesh templates. This package supports **offline replication from the archived summaries**. It does not distribute all solver fields or the DNS dataset.

## Integrity

With GNU coreutils run `sha256sum -c SHA256SUMS.txt` from the package root. The manifest covers every file except itself. The analysis also checks the cross-references between scripts, protocols, freezes and results. These checks establish consistency of the records. The local timestamps alone do not establish external registration.

