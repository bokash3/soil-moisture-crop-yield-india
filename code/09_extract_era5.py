"""
================================================================================
SCRIPT 09 - EXTRACT ERA5-LAND CLIMATE AND SOIL MOISTURE PER DISTRICT
Project : Conditional value of satellite soil moisture for crop yield prediction

WHAT THIS DOES
For every rabi season and every matched district, extracts monthly means of
ERA5-Land climate variables over the sowing-to-harvest window, aggregated to
the GAUL polygon the district was matched to in scripts 06-08.

WHY MONTHLY AND NOT DAILY
The hypotheses are phenological, not sub-weekly: stored moisture before
sowing, conditions during vegetative growth, water and heat stress during
flowering and grain filling. Monthly fields resolve those windows while
keeping the extraction small enough to run and re-run easily.

THE RABI WINDOW
ICRISAT year Y means the agricultural year Y/Y+1. Chickpea and wheat are sown
in Oct-Nov of Y and harvested in Mar-Apr of Y+1, so the window runs Sep(Y) to
Apr(Y+1). September is included deliberately: in a stored-moisture system the
water available at sowing is set by how the monsoon ended, and that is the
variable the central hypothesis is about.

WHY ERA5-LAND IS THE FIRST OF THREE SOIL-MOISTURE TIERS
Its soil water is produced by a land surface model driven by precipitation,
with NO satellite soil-moisture observation assimilated. It is therefore the
discriminating baseline: if satellite products (ESA CCI, SMAP) add nothing
beyond this, the reported gains in the literature are better processing of
rainfall rather than independent information about plant-available water.

KNOWN ISSUE IN THE SOURCE
The dataset documentation records that three evaporation bands are swapped
with each other (bare soil, open water, vegetation transpiration). Those three
are deliberately NOT requested here; total and potential evaporation are used
instead and are unaffected.

Inputs  : data/interim/district_crosswalk_final.csv
Outputs : data/interim/era5/season_YYYY.csv        (one per season, resumable)
          data/processed/era5_monthly_district.csv (combined)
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
DIR_SEASON = ROOT / "data" / "interim" / "era5"
DIR_PROC = ROOT / "data" / "processed"
for d in (DIR_SEASON, DIR_PROC):
    d.mkdir(parents=True, exist_ok=True)

START_YEAR, END_YEAR = 1990, 2019          # rabi season Y = Sep(Y) .. Apr(Y+1)
WINDOW = [("Y", 9), ("Y", 10), ("Y", 11), ("Y", 12),
          ("Y1", 1), ("Y1", 2), ("Y1", 3), ("Y1", 4)]
MONTH_TAG = ["sep", "oct", "nov", "dec", "jan", "feb", "mar", "apr"]

COLLECTION = "ECMWF/ERA5_LAND/MONTHLY_AGGR"
BOUNDARIES = "FAO/GAUL/2015/level2"        # full resolution for zonal stats
SCALE = 11132                              # ERA5-Land native, metres

WANTED = [
    "temperature_2m", "temperature_2m_max", "temperature_2m_min",
    "dewpoint_temperature_2m",
    "total_precipitation_sum",
    "surface_solar_radiation_downwards_sum",
    "potential_evaporation_sum", "total_evaporation_sum",
    "volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2",
    "volumetric_soil_water_layer_3", "volumetric_soil_water_layer_4",
]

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
print(f"districts to extract : {len(codes)}")
print(f"seasons              : {START_YEAR} to {END_YEAR}  ({END_YEAR - START_YEAR + 1})")
print(f"window               : {' '.join(MONTH_TAG)}")

fc = (ee.FeatureCollection(BOUNDARIES)
      .filter(ee.Filter.inList("ADM2_CODE", codes))
      .select(["ADM2_CODE"]))
n_fc = fc.size().getInfo()
print(f"polygons located     : {n_fc}")
if n_fc != len(codes):
    print(f"!! {len(codes) - n_fc} district codes were not found in {BOUNDARIES}")
    print("   They will simply be absent from the output; check before modelling.")

coll = ee.ImageCollection(COLLECTION)
available = set(ee.Image(coll.first()).bandNames().getInfo())
bands = [b for b in WANTED if b in available]
absent = [b for b in WANTED if b not in available]
print(f"\nbands requested : {len(WANTED)}")
print(f"bands available : {len(bands)}")
if absent:
    print(f"not in this collection (skipped): {absent}")
if not bands:
    raise SystemExit("None of the requested bands exist. Check the collection id.")

# ============================================================ 2. EXTRACT ======
banner("STEP 2 | EXTRACT, ONE SEASON AT A TIME")
print("Each season is saved as soon as it arrives, so an interrupted run resumes.\n")


def season_image(year):
    """Stack the window's monthly images into one multi-band image."""
    parts = []
    for tag, (which, month) in zip(MONTH_TAG, WINDOW):
        y = year if which == "Y" else year + 1
        start = ee.Date.fromYMD(y, month, 1)
        img = coll.filterDate(start, start.advance(1, "month")).first()
        img = ee.Image(img).select(bands).rename([f"{tag}_{b}" for b in bands])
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

    ok = False
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            stats = season_image(year).reduceRegions(
                collection=fc, reducer=ee.Reducer.mean(),
                scale=SCALE, tileScale=4)
            feats = stats.getInfo()["features"]
            rows = []
            for f in feats:
                p = dict(f["properties"])
                p["adm2_code"] = p.pop("ADM2_CODE")
                p["year"] = year
                p["rabi_season"] = f"{year}-{str(year + 1)[-2:]}"
                rows.append(p)
            df = pd.DataFrame(rows)
            df.to_csv(out_f, index=False)
            filled = df.drop(columns=["adm2_code", "year", "rabi_season"]).notna().mean().mean()
            print(f"  {year}-{str(year + 1)[-2:]}  {len(df):4d} districts  "
                  f"{df.shape[1] - 3:3d} variables  {100 * filled:5.1f}% filled  "
                  f"[{time.time() - t0:6.1f}s]")
            done.append(out_f)
            ok = True
            break
        except Exception as e:
            msg = str(e)[:90]
            if attempt < MAX_RETRIES:
                print(f"  {year}  attempt {attempt} failed ({msg}) - retrying")
                time.sleep(5 * attempt)
            else:
                print(f"  {year}  FAILED after {MAX_RETRIES} attempts: {msg}")
                failed.append(year)
    if not ok:
        continue

print(f"\nseasons saved  : {len(done)}")
print(f"seasons failed : {len(failed)}  {failed if failed else ''}")
if failed:
    print("Re-run this script; completed seasons are skipped automatically.")

# ============================================================= 3. COMBINE =====
banner("STEP 3 | COMBINE")

if not done:
    raise SystemExit("Nothing extracted yet.")

era = pd.concat([pd.read_csv(f) for f in sorted(done)], ignore_index=True)
era = era.merge(cross[["district_id", "state", "icrisat_district", "adm2_code"]],
                on="adm2_code", how="left")

front = ["district_id", "state", "icrisat_district", "adm2_code", "year", "rabi_season"]
era = era[front + [c for c in era.columns if c not in front]]

print(f"rows      : {len(era)}   expected ~{len(codes) * (END_YEAR - START_YEAR + 1)}")
print(f"columns   : {era.shape[1]}")
print(f"districts : {era.district_id.nunique()}")
print(f"seasons   : {era.rabi_season.nunique()}")

var_cols = [c for c in era.columns if c not in front]
miss = (100 * era[var_cols].isna().mean()).sort_values(ascending=False)
print(f"\nvariables entirely present : {int((miss == 0).sum())} of {len(var_cols)}")
if (miss > 0).any():
    print("variables with missing values (top 10):")
    print(miss[miss > 0].head(10).round(2).to_string())

banner("STEP 4 | SANITY CHECKS")
tcol = next((c for c in era.columns if c.endswith("jan_temperature_2m")), None)
if tcol:
    t = era[tcol].dropna()
    print(f"{tcol}: {t.min():.1f} to {t.max():.1f}")
    print("  (ERA5-Land temperature is in KELVIN; ~285-300 K is right for a")
    print("   north Indian January. Conversion happens in the next script.)")
pcol = next((c for c in era.columns if c.endswith("dec_total_precipitation_sum")), None)
if pcol:
    p = era[pcol].dropna()
    print(f"{pcol}: {p.min():.4f} to {p.max():.4f}  (metres, not mm)")
scol = next((c for c in era.columns if c.endswith("oct_volumetric_soil_water_layer_2")), None)
if scol:
    s = era[scol].dropna()
    print(f"{scol}: {s.min():.3f} to {s.max():.3f}  (m3/m3, expect 0-0.6)")

out = DIR_PROC / "era5_monthly_district.csv"
era.to_csv(out, index=False)
print(f"\nwritten : {out}")

banner("SCRIPT 09 COMPLETE")
print("Done.")
