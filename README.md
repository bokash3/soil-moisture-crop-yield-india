# Code and data for: Does soil moisture improve crop yield prediction beyond vegetation indices? Evidence from chickpea and wheat in 129 Indian districts

Al-Sarfi, A. M., Sable, A. H., Al-Hejri, A. M., Bokash, M.

This repository holds the analysis code, the input data and the reference results
of the article. Everything after the Earth Engine extraction runs offline.

## Quick start

Python 3.14 was used for the article. From this folder:

    python -m venv .venv
    .venv\Scripts\activate            (Windows)
    source .venv/bin/activate         (Linux, macOS)
    pip install -r requirements.txt
    python run_all.py --headline      (main results, about 5 minutes)
    python run_all.py                 (full analysis, about 35 minutes)
    python code/compare_with_reference.py

`run_all.py` writes tables to `outputs/tables`, figures to `outputs/figures` and
one log per script to `outputs/logs`. The last command compares the new tables
with those in `reference_tables`.

## Contents

| Path | Content |
|---|---|
| `code/01` to `code/31` | analysis scripts, numbered in the order they were written |
| `run_all.py` | runs the offline scripts in the correct order |
| `data/raw` | ICRISAT District Level Database export, 1990-2019 |
| `data/interim/district_crosswalk_final.csv` | ICRISAT district to FAO GAUL 2015 code, 352 districts |
| `data/processed/*_monthly_district.csv`, `modis_rabi_district.csv` | Earth Engine extracts, district means |
| `data/processed/analysis_dataset_rabi.csv` | district-season panel behind the main results |
| `reference_tables` | tables from the run reported in the article |
| `DATA_DICTIONARY.md` | variables and units |
| `DATA_SOURCES.md` | sources, licences and required attributions |

## Which script gives which result

| Article | Script | Table |
|---|---|---|
| Section 2.2, S1 (screening, sample) | 01, 11 | T01a-T01d, T11 |
| Section 2.3, S2 (detrending choice) | 01, 03 | T01e, T01f, T03a |
| Section 3.1, Fig. S1 (variance, regional reference) | 15 | T15a-T15c |
| Section 3.2, Fig. 3a (target, validation design) | 02 | T02a, T02b |
| Section 3.2, Fig. 3b (representation) | 13 | T13a, T13b |
| Section S4 (parsimony) | 14 | T14a, T14b |
| Section 3.2, S6 (general and rabi masks) | 17, 24, 25 | T17, T24, T25 |
| Section 3.3, Table 1, Fig. 4 (main result) | 27 | T27a, T27b |
| Section 3.4, Fig. 5, Table S3 (redundancy) | 27 | T27c |
| Section 3.5, Fig. 6, S7 (conditional analysis) | 26 | T26a-T26c; permutation p values in `outputs/logs/26_conditional_rabi.txt` |
| Section 3.6, Table 2 (commonality) | 22 | T21a, T22a, T22b |
| Table S2 (cross-validated product comparison) | 21 | T21b, T21c |
| Section S8 (irrigation proxy) | 23 | T23a-T23c |
| Sections 3.3, 3.7, 4.6 (RMSE, leave one state out, detrending alternatives, season resampling) | 30 | T30a-T30c |
| Section 4.6 (season resampling, gradient boosting) | 31 | T31 |
| Figs. 1 and 2; Figs. 3 to 6 and S1 | 28; 29 | - |

Scripts 12, 18 and 19 are earlier versions of the analysis (climate-only
sample and general cropland mask). They are kept because the article quotes the
1990-2019 result and the comparison between masks.

Figure files keep the numbering of the longer manuscript: F3 is Fig. S1, F4 is
Fig. 3, F5 is Fig. 4, F6 is Fig. 5 and F7 is Fig. 6.

## Notes on reproducing

* Script 02 tests its two anomaly targets with linear detrending
  (`anom_rel_lin`, `anom_abs_lin`). Every main analysis uses the cubic smoothing
  spline (`anom_rel_spl`).
* In `T02a`, the rows for the absolute anomaly (`anom_abs`) change by up to
  about 0.02 in R2 between machines. The article does not quote them.
* The full analysis was rerun from this package on Linux with Python 3.14.6 and
  the versions in `requirements.txt`. Apart from the rows named above, all tables
  matched `reference_tables`. T24 comes from the Earth Engine script 24 and was
  not regenerated.
* Set `OMP_NUM_THREADS=1` if you run a script by hand. `run_all.py` already does;
  with small samples, multithreaded gradient boosting is much slower.

## Repeating the Earth Engine extraction (optional)

Scripts 05, 09, 16, 20 and 24 need `pip install earthengine-api`, a Google Earth
Engine account and `earthengine authenticate`. Script 05 asks once for your
Cloud project id and stores it in `.ee_project`; do not share that file.
Scripts 06 to 08 rebuild the crosswalk from the output of script 05.

FAO GAUL boundaries are not redistributed here. Without Earth Engine, script 28
draws the districts of Fig. 1 as points instead of polygons.

## Licence

Code: MIT (`LICENSE`). Derived data: CC BY 4.0, subject to the terms of the
original sources listed in `DATA_SOURCES.md`. Please cite the article and this
repository (`CITATION.cff`).
