"""
================================================================================
SCRIPT 16 - CROPLAND-MASKED VEGETATION INDICES PER DISTRICT
Project : Conditional value of satellite soil moisture for crop yield prediction

WHAT SCRIPT 15 SETTLED
The regional ceiling is R2 = 0.35 for chickpea and 0.40 for wheat, and district
anomalies correlate at +0.28 within a state against +0.07 between states. The
signal is real, spatially coherent and climate-shaped. Current models reach
0.03 to 0.06, so they are capturing roughly a tenth of what is there. The
limitation is the predictors, not the data.

WHAT IS MISSING, AND WHY IT IS THIS
Every predictor so far describes the ATMOSPHERE. None describes the CROP. A
vegetation index is the plant's own integrated response to everything that
happened to it - water, heat, nutrients, pests, sowing date - and in the crop
yield literature it is usually the single strongest predictor available. Its
absence is the most likely reason for the gap.

TWO FIXES IN ONE EXTRACTION
1. Vegetation indices: monthly maximum-value composites of NDVI and EVI over
   the rabi growing period.
2. Cropland masking: every pixel that is not cropland is discarded before
   averaging. Script 10 showed why this matters - a district polygon mean can
   be dominated by terrain the crop never occupies.

The mask is built once from land cover classified as cropland in at least half
of the available years, rather than year by year. A year-varying mask would let
land-cover change leak into the yield anomaly as a spurious trend, which is
exactly the kind of artefact this project has been removing everywhere else.

THE COST, STATED HONESTLY
MODIS begins in 2000, so seasons 1990-1999 have no vegetation index. The paper
therefore carries two samples: the full 30-season record without vegetation
indices, and a 20-season record with them. Both are reported; neither is hidden.

WHY THIS MAKES THE CENTRAL TEST HARDER, WHICH IS THE POINT
A vegetation index absorbs part of the crop's water-stress response. Adding it
raises the bar that soil moisture has to clear to show incremental value. If
soil water still adds skill on top of the crop's own observed condition, that
is a far stronger claim than adding it on top of rainfall alone.

Inputs  : data/interim/district_crosswalk_final.csv
Outputs : data/interim/modis/season_YYYY.csv    (resumable)
          data/processed/modis_monthly_district.csv
================================================================================
"""

from pathlib import Path
import sys
import time
import pandas as pd

try:
    import ee
except ImportError:
    sys.exit("earthengine-api is not installed.  pip install earthengine-api")

# ------------------------------------------------------------------ CONFIG ---
ROOT = Path(__file__).resolve().parents[1]
F_CROSS = ROOT / "data" / "interim" / "district_crosswalk_final.csv"
DIR_SEASON = ROOT / "data" / "interim" / "modis"
DIR_PROC = ROOT / "data" / "processed"
for d in (DIR_SEASON, DIR_PROC):
    d.mkdir(parents=True, exist_ok=True)

START_YEAR, END_YEAR = 2000, 2019       # rabi season Y = Oct(Y) .. Apr(Y+1)
WINDOW = [("Y", 10), ("Y", 11), ("Y", 12),
          ("Y1", 1), ("Y1", 2), ("Y1", 3), ("Y1", 4)]
MONTH_TAG = ["oct", "nov", "dec", "jan", "feb", "mar", "apr"]

VI_COLLECTION = "MODIS/061/MOD13A1"     # 500 m, 16-day
LANDCOVER = "MODIS/061/MCD12Q1"         # 500 m, annual
BOUNDARIES = "FAO/GAUL/2015/level2"
SCALE = 1000                            # reduction scale, metres
CROP_CLASSES = [12, 14]                 # IGBP: croplands, cropland/natural mosaic
MASK_MIN_FRACTION = 0.5                 # cropland in at least half the years
MAX_RETRIES = 3


def banner(t):
    print("\n" + "=" * 86)
    print(t)
    print("=" * 86)


def ee_start():
    pf = ROOT / ".ee_project"
    pid = pf.read_text(encoding="utf-8").strip() if pf.exists() else ""
    try:
        ee.Initialize(project=pid) if pid else ee.Initialize()
    except Exception as e:
        raise SystemExit(f"Earth Engine failed to start: {str(e)[:180]}\n"
                         "Run script 05 once to store your project id.")
    print(f"Earth Engine ready (project: {pid or 'default'})")


# =============================================================== 1. SETUP =====
banner("STEP 1 | SETUP")
ee_start()

if not F_CROSS.exists():
    raise SystemExit(f"Missing {F_CROSS}. Run scripts 06-08 first.")
cross = pd.read_csv(F_CROSS)
codes = sorted(int(c) for c in cross.adm2_code.dropna().unique())
print(f"districts : {len(codes)}")
print(f"seasons   : {START_YEAR} to {END_YEAR}  ({END_YEAR - START_YEAR + 1})")
print(f"window    : {' '.join(MONTH_TAG)}")

fc = (ee.FeatureCollection(BOUNDARIES)
      .filter(ee.Filter.inList("ADM2_CODE", codes))
      .select(["ADM2_CODE"]))
print(f"polygons  : {fc.size().getInfo()}")

# ======================================================= 2. CROPLAND MASK =====
banner("STEP 2 | BUILD A STABLE CROPLAND MASK")

lc = ee.ImageCollection(LANDCOVER).select("LC_Type1")
n_lc = lc.size().getInfo()
is_crop = lc.map(lambda im: im.remap(CROP_CLASSES, [1] * len(CROP_CLASSES), 0))
crop_frac = is_crop.mean()
mask = crop_frac.gte(MASK_MIN_FRACTION)

print(f"land cover years available : {n_lc}")
print(f"classes treated as cropland: {CROP_CLASSES} (IGBP)")
print(f"a pixel is cropland if it qualifies in >= {MASK_MIN_FRACTION:.0%} of years")

frac_stats = crop_frac.updateMask(mask).reduceRegions(
    collection=fc, reducer=ee.Reducer.count(), scale=SCALE, tileScale=4)
try:
    counts = [f["properties"] for f in frac_stats.limit(5).getInfo()["features"]]
    print(f"sample cropland pixel counts: "
          f"{[int(c.get('count', 0)) for c in counts]}")
except Exception as e:
    print(f"(pixel count preview skipped: {str(e)[:60]})")

# ============================================================ 3. EXTRACT ======
banner("STEP 3 | EXTRACT, ONE SEASON AT A TIME")
print("Monthly maximum-value composites, cropland pixels only.\n")

vi = ee.ImageCollection(VI_COLLECTION).select(["NDVI", "EVI"])


def season_image(year):
    parts = []
    for tag, (which, month) in zip(MONTH_TAG, WINDOW):
        y = year if which == "Y" else year + 1
        start = ee.Date.fromYMD(y, month, 1)
        # Maximum-value compositing is the standard way to suppress residual
        # cloud and aerosol contamination in a MODIS vegetation index.
        img = (vi.filterDate(start, start.advance(1, "month"))
               .max()
               .multiply(0.0001)          # MODIS VI scale factor
               .updateMask(mask)
               .rename([f"{tag}_ndvi", f"{tag}_evi"]))
        parts.append(img)
    return ee.Image.cat(parts)


t0 = time.time()
done, failed = [], []
for year in range(START_YEAR, END_YEAR + 1):
    out_f = DIR_SEASON / f"season_{year}.csv"
    if out_f.exists():
        print(f"  {year}-{str(year + 1)[-2:]}  already saved, skipped")
        done.append(out_f)
        continue

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            stats = season_image(year).reduceRegions(
                collection=fc, reducer=ee.Reducer.mean(),
                scale=SCALE, tileScale=8)
            feats = stats.getInfo()["features"]
            rows = []
            for f in feats:
                p = dict(f["properties"])
                p["adm2_code"] = p.pop("ADM2_CODE")
                p["year"] = year
                p["rabi_season"] = f"{year}-{str(year + 1)[-2:]}"
                rows.append(p)
            d = pd.DataFrame(rows)
            d.to_csv(out_f, index=False)
            vcols = [c for c in d.columns
                     if c not in ("adm2_code", "year", "rabi_season")]
            filled = d[vcols].notna().mean().mean() if vcols else 0
            print(f"  {year}-{str(year + 1)[-2:]}  {len(d):4d} districts  "
                  f"{len(vcols):3d} variables  {100 * filled:5.1f}% filled  "
                  f"[{time.time() - t0:6.1f}s]")
            done.append(out_f)
            break
        except Exception as e:
            msg = str(e)[:90]
            if attempt < MAX_RETRIES:
                print(f"  {year}  attempt {attempt} failed ({msg}) - retrying")
                time.sleep(8 * attempt)
            else:
                print(f"  {year}  FAILED: {msg}")
                failed.append(year)

print(f"\nseasons saved  : {len(done)}")
print(f"seasons failed : {len(failed)}  {failed if failed else ''}")
if failed:
    print("Re-run this script; completed seasons are skipped automatically.")

# ============================================================= 4. COMBINE =====
banner("STEP 4 | COMBINE AND CHECK")

if not done:
    raise SystemExit("Nothing extracted.")

mod = pd.concat([pd.read_csv(f) for f in sorted(done)], ignore_index=True)
mod = mod.merge(cross[["district_id", "state", "icrisat_district", "adm2_code"]],
                on="adm2_code", how="left")
front = ["district_id", "state", "icrisat_district", "adm2_code", "year", "rabi_season"]
mod = mod[front + [c for c in mod.columns if c not in front]]

print(f"rows      : {len(mod)}")
print(f"districts : {mod.district_id.nunique()}")
print(f"seasons   : {mod.rabi_season.nunique()}")

vcols = [c for c in mod.columns if c not in front]
miss = (100 * mod[vcols].isna().mean()).sort_values(ascending=False)
print(f"\nvariables with no missing values: {int((miss == 0).sum())} of {len(vcols)}")
if (miss > 0).any():
    print("variables with gaps (top 8) - usually districts with little cropland:")
    print(miss[miss > 0].head(8).round(2).to_string())

banner("STEP 5 | SANITY CHECKS")
for c in ["jan_ndvi", "feb_ndvi", "oct_ndvi"]:
    if c in mod.columns:
        s = mod[c].dropna()
        print(f"{c:10s} {s.min():6.3f} .. {s.max():6.3f}   mean {s.mean():6.3f}")
print("\nNDVI is expected between about 0.1 and 0.9. Rabi crops peak in")
print("January and February, so jan_ndvi and feb_ndvi should be the highest")
print("of the season and clearly above oct_ndvi, which falls between crops.")

if {"jan_ndvi", "oct_ndvi"}.issubset(mod.columns):
    diff = (mod.jan_ndvi - mod.oct_ndvi).mean()
    print(f"\nmean(jan_ndvi - oct_ndvi) = {diff:+.3f}")
    print("A clearly positive value confirms the mask is following the rabi")
    print("crop rather than whatever else is green in the district.")

out = DIR_PROC / "modis_monthly_district.csv"
mod.to_csv(out, index=False)
print(f"\nwritten : {out}")

banner("SCRIPT 16 COMPLETE")
print("Done.")
