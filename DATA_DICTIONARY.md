# Data dictionary

Year Y means the season Y/Y+1: sowing in October-November of Y, harvest in
March-April of Y+1. Each row is one crop in one district and season.

## `data/processed/analysis_dataset_rabi.csv`

| Column | Meaning |
|---|---|
| `district_id`, `state`, `district`, `dist_code`, `state_code` | ICRISAT identifiers; `district_id` is "State \| District" |
| `year`, `rabi_season`, `harvest_year` | season |
| `crop` | CHICKPEA or WHEAT |
| `area_1000ha`, `production_1000t`, `yield_kg_ha` | area (1000 ha), production (1000 t), yield (kg/ha) |
| `trend_*` | fitted yield trend (kg/ha): `lin` linear, `quad` quadratic, `spl` cubic smoothing spline, `ma` moving average, `loess` LOWESS |
| `anom_abs_*` | yield minus trend (kg/ha) |
| `anom_rel_*` | the same as a percentage of the trend; `anom_rel_spl` is the main target |
| `sblock`, `tblock` | spatial (groups of states) and temporal blocks for nested validation |
| `rabi_fraction` | share of district cropland with a rabi phenological signature |

Climate and soil-water columns are `<window>_<variable>`.

Windows: `w1_presow` Sep-Oct, `w2_veg` Nov-Dec, `w3_repro` Jan-Feb,
`w4_matur` Mar-Apr, `season` Sep-Apr.

| Variable | Meaning, unit |
|---|---|
| `tmean_c`, `tmax_c`, `tmin_c`, `trange_c` | air temperature, deg C |
| `precip_mm` | precipitation, mm (sum) |
| `aet_mm`, `pet_mm` | actual and potential evaporation, mm (sum) |
| `water_deficit_mm` | potential evaporation minus precipitation, mm |
| `esr` | evaporative stress ratio, actual / potential |
| `vpd_mean_kpa`, `vpd_max_kpa` | vapour pressure deficit at mean and maximum temperature, kPa |
| `rh_pct` | relative humidity, % |
| `srad_mj_day` | solar radiation, MJ per m2 per day |
| `swvl1` to `swvl4` | ERA5-Land soil water by layer, m3/m3 |
| `sm_rootzone` | thickness-weighted soil water over 0-100 cm, m3/m3 |
| `gdd`, `heat_excess` | degree days above 5 and 30 deg C, from monthly means |
| `sm_depletion`, `sm_depletion_frac` | pre-sowing minus maturity root-zone water, and as a fraction of the former |

Vegetation columns start with `ndvi_`, `evi_` (general cropland mask) or
`rndvi_`, `revi_` (rabi mask).

| Suffix | Meaning |
|---|---|
| `oct` to `apr` | monthly maximum-value composite |
| `peak` | maximum of Jan-Mar |
| `trough` | minimum of Oct-Nov (general mask only) |
| `amplitude` | peak minus trough |
| `integral` | sum of Nov-Apr |
| `greenup`, `senescence` | Jan minus Nov; Feb minus Apr (general mask only) |

`z_*` columns are the predictors used by the models: the variable's anomaly
from its own district-and-crop mean, divided by its standard deviation.

## Earth Engine extracts in `data/processed`

One row per district and season; columns are `<month>_<variable>`.

* `era5_monthly_district.csv`: original ERA5-Land units (K, m, J/m2, m3/m3)
* `modis_monthly_district.csv`: NDVI and EVI, general cropland mask
* `modis_rabi_district.csv`: NDVI and EVI, rabi mask, and `rabi_fraction`
* `smap_monthly_district.csv`: SMAP L4 soil moisture, volumetric (m3/m3) and
  wetness (0-1), and soil temperature (K)

## `data/interim/district_crosswalk_final.csv`

ICRISAT district, matched FAO GAUL 2015 district name and code (`adm2_code`),
centroid, area (km2), matching tier and similarity score.
