# Vessel-wall geometry sets the concentration threshold for ARIA

Code, simulated data and figures for the manuscript *"Vessel-wall geometry sets the
concentration threshold for amyloid-related imaging abnormalities"*
(Benjamin Goodluck Otuya, Department of Human Physiology, Ahmadu Bello University, Zaria).

The paper models the wall of a cortical arteriole as an annulus, solves the trans-wall
escape conductance of the matrix that amyloid has not replaced, and converts that
conductance into a concentration threshold `C*(phi) = kappa * G(phi) / phi`, where the
single constant `kappa` is calibrated once, at `C*(0.15) = 404 ug/mL`.

This repository holds the model, the sweep outputs and the figures. It does **not** hold
the manuscript, the Supplementary Information or the submission correspondence: that text
is under review and is available from the journal, not from here.

## What is in this repository

```
002_model/
  wall_model.py            polar annulus, Laplace solved by finite volumes (NR=150, NTH=540)
  sweep.py                 main sweep: 15 conditions x 10 realisations x 14 burden steps (210 states)
  analysis.py              contours, C*, the 3.4-fold / 10-fold burdens, Savitzky-Golay reads
  decomposition.py         drainage-versus-burden decomposition (Table 2)
  check_grid.py            mesh convergence (Table S1)
  sweep_poly.py            polydisperse deposit sizes (Fig. S2)
  compare_poly.py
  sweep_shape.py           elongated deposits, aspect ratio 3 and 6 (Fig. S3)
  compare_shape.py
  build_surrogate_data.py  Latin hypercube in (phi, rd/t, aspect) -> 1,960 solves, 1,953 kept
  surrogate.py             XGBoost emulator, 5-fold CV, external check, TreeSHAP, ring classifier
  make_figures.py          Fig. 1-3
  make_fig_s1.py           Fig. S1 (all fifteen conditions)
  make_graphical_abstract.py

  results/                 summary.json, surrogate_metrics.json, surrogate_data.csv,
                           shap_importance.csv, shap_ring_importance.csv, the table CSVs,
                           master.npz (the solved states)
  figures/                 Fig1-FigS4 as PNG and PDF
```

## Reproducing the paper

```bash
cd 002_model
python wall_model.py                 # single-solve sanity check
python sweep.py                      # the 210-state sweep (~ minutes), writes results/summary.json
python analysis.py                   # contours and thresholds
python decomposition.py
python make_figures.py
python make_fig_s1.py
python sweep_poly.py && python compare_poly.py
python sweep_shape.py && python compare_shape.py
python check_grid.py
python build_surrogate_data.py       # 1,953 states, LHS seed 20261208
python surrogate.py                  # emulator + SHAP, writes metrics
python make_graphical_abstract.py
```

Every number quoted in the paper comes from `results/summary.json` and
`results/surrogate_metrics.json`, which these scripts write.

## Environment

Python 3.15, numpy, scipy, matplotlib, pandas, scikit-learn, xgboost, shap.
No data are downloaded; everything is solved from the geometry in `002_model`.

## What the repository does not contain, and why

- The manuscript and Supplementary Information, because the paper is under review. A
  public copy here would be a de facto preprint with no DOI and no journal record, and it
  would compete with the submitted version if the paper needs revision.
- The cover letter and the journal-selection notes, because they contain suggested
  reviewers and correspondence that belongs to the editorial process.
- The build scripts that generate the DOCX files, because they contain the manuscript
  prose as string literals; removing the DOCX while keeping those scripts would publish
  the text anyway. They are kept locally and can be supplied to an editor on request.

## What the model does not do

No time dimension, no immune or receptor biology, no axial intramural drainage, and the
burden `phi` is not measurable in a living patient. The manuscript states this in its
limitations, and its route comparison is a consistency argument rather than a test.
Nothing in this repository is a clinical tool and it should not be used as one.

## Licence

Code: MIT. Figures and tables: CC BY 4.0.