# SRC joint shear strength

Public companion data and reproduction code for the study of horizontal shear in steel reinforced concrete column joints with SRC, RC, or steel beams.

## Supplementary materials

[Table S1 – study-held-out errors](supplement/TableS1_study_errors.pdf) · [Table S2 – candidate comparison](supplement/TableS2_candidates.pdf) · [Table S3 – complete drift histories](supplement/TableS3_complete_histories.pdf) · [Table S4 – baseline coefficients of determination](supplement/TableS4_baseline_r2.pdf) · [Fig. S1 – macro-model base reaction](supplement/FigS1_macro_response.pdf).

## Reproduce the published comparisons

From the repository root, using Python 3.12:

```sh
python -m pip install -r requirements.txt
python code/tables.py
python code/figures.py
```

Tables are written as full-precision CSV files in `output/tables/`. The figure command requires XeLaTeX with TikZ and newtx on PATH for Fig. 1. Arial was used in the publication. Vector PDFs and editable sources are written to `output/figures/` and `output/figure-source/`; Fig. S1 is written to `output/supplement/`. Figures 4 and 7 use the supplied vector plates in `assets/`. Predictions in this release are frozen; reproducing these comparisons uses the supplied case-level values.

## Data guide

- [Experimental registry](data/experimental_registry.csv) gives the source and disposition of 296 test records. [Source locators](data/study_source_locators.csv) and [input evidence](data/study_input_evidence.csv) document the 109 fitted specimens. Some bibliography and source-location fields retain the original language. [Column-face peaks](data/column_face_peaks.csv), [lower-bound checks](data/column_face_lower_bound_check.csv) and [paired code comparisons](data/chu_jgj_cn_pairs.csv) provide the separate shear references.
- [Case-level comparisons](data/evaluation_pairs.csv) include 109 tests held out by study, 78 OpenSees validation designs, and 36 Abaqus designs evaluated under both final and parent-held fits. Join by `id`, `cohort`, and `route`. CN and US denote calibrated code-informed component models. DIRECT denotes the statistical comparison. All shear values are in kN. MAPD is the mean absolute percentage difference from the specified reference.
- [Model inputs](data/model_inputs.csv) and [component inputs](data/component_inputs.json) use the same specimen or design IDs. Dimensions are in mm, areas in mm² and strengths in MPa. Missing fields retain their archived missing values. The model-input table and the literature-reconstructed variable table preserve their respective measurement conventions.
- [OpenSees endpoints](data/opensees_endpoints.csv) cover 180 training and 78 validation cases. The table records termination, final displacement and reference shear. An empty peak-displacement field indicates that this optional value was not recovered from a matching curve peak. [Engineering-scale histories](data/engineering_scale_histories.csv) give the actual end drift, attained maximum shear and drift at maximum for all 36 designs. Full-scale comparisons use the maximum attained interface shear. In the cell codes, I and E denote interior and exterior joints.
- [Loading-point histories](data/loading_point/) pair the force–displacement checks with the experimental readings. [Quasi-static checks](data/quasistatic/) include the D500 balance and A1000 loading-rate comparisons. [Candidate predictions](data/candidate_predictions.csv) provide both fits for reproducing Table S2.
