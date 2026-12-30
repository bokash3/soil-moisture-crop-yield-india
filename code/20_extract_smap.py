"""
================================================================================
SCRIPT 20 - SATELLITE SOIL MOISTURE: SMAP L4 PER DISTRICT
Project : Conditional value of satellite soil moisture for crop yield prediction

WHY THIS IS THE STEP THAT MATTERS
Everything so far used ERA5-Land soil water. That product contains NO satellite
soil-moisture observation: it is precipitation routed through a land surface
model. It was always meant to be the discriminating baseline, not the subject.

With it alone, the honest title of the paper would be "does MODELLED soil water
add skill". The question the study exists to answer is different:

    does SATELLITE OBSERVATION carry information beyond rainfall
    processed through a land surface model?

SMAP L4 answers it. It assimilates L-band brightness temperatures from the SMAP
radiometer into a land model, so the difference between SMAP L4 and ERA5-Land
is, to a good approximation, the observational content itself.

THE COMPARISON IS PAIRED, WHICH IS WHY FIVE SEASONS SUFFICE
No new model is being estimated. The same rows, the same folds, the same
baseline and the same feature positions are used; only the source of the soil
water changes. A paired contrast of this kind needs far less data than an
independent estimate would, because everything else cancels.

WHAT THE FIVE SEASONS CONTAIN
Rabi 2015-16 through 2019-20. Script 01 found 2015-16 to be the worst chickpea
season in the entire thirty-year record at -20.0%, so the SMAP window is not a
quiet stretch: it includes the single most informative season available.

TWO KNOWN ISSUES, BOTH HANDLED
The SMAP instrument had outages from 19 June to 23 July 2019 and from 6 August
to 20 September 2022. Both fall in the kharif monsoon, OUTSIDE the rabi window
extracted here, so neither affects this analysis. It is stated
for completeness.

SMAP L4 is itself a model-assimilation product, so it is not pure observation.
That is why the contrast against ERA5-Land is framed as observational CONTENT
rather than as observation versus model.

Inputs  : data/interim/district_crosswalk_final.csv
Outputs : data/interim/smap/season_YYYY.csv    (resumable)
          data/processed/smap_monthly_district.csv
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
DIR_SEASON = ROOT / "data" / "interim" / "smap"
DIR_PROC = ROOT / "data" / "processed"
for d in (DIR_SEASON, DIR_PROC):
    d.mkdir(parents=True, exist_ok=True)

START_YEAR, END_YEAR = 2015, 2019       # rabi Y = Sep(Y) .. Apr(Y+1)
WINDOW = [("Y", 9), ("Y", 10), ("Y", 11), ("Y", 12),
          ("Y1", 1), ("Y1", 2), ("Y1", 3), ("Y1", 4)]
MONTH_TAG = ["sep", "oct", "nov", "dec", "jan", "feb", "mar", "apr"]

COLLECTION = "NASA/SMAP/SPL4SMGP/008"
BOUNDARIES = "FAO/GAUL/2015/level2"
SCALE = 11000                           # SMAP L4 is on a 9 km grid

# Surface and root-zone water content, plus the wetness forms, which are
# already normalised by each grid cell's porosity and wilting point and so
# travel better across soil types than raw volumetric water.
WANTED = ["sm_surface", "sm_rootzone", "sm_profile",
          "sm_surface_wetness", "sm_rootzone_wetness", "sm_profile_wetness",
          "surface_temp", "soil_temp_layer1"]

MAX_RETRIES = 3


def banner(t):
    print("\n" + "=" * 86)
    print(t)
    print("=" * 86)


def ee_start(retries=4):
    pf = ROOT / ".ee_project"
    pid = pf.read_text(encoding="utf-8").strip() if pf.exists() else ""
    transient = ("connection aborted", "remotedisconnected", "timed out",
                 "timeout", "temporarily unavailable", "connection reset",
                 "max retries", "503", "502", "500")
    for attempt in range(1, retries + 1):
        try:
            ee.Initialize(project=pid) if pid else ee.Initialize()
            print(f"Earth Engine ready (project: {pid or 'default'})")
            return
        except Exception as e:
            msg = str(e)
            if any(t in msg.lower() for t in transient) and attempt < retries:
                wait = 10 * attempt
                print(f"  connection problem ({attempt}/{retries}): {msg[:70]}")
                print(f"  retrying in {wait}s ...")
                time.sleep(wait)
                continue
            raise SystemExit(f"\nEarth Engine failed to start.\n{msg[:200]}\n")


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

coll = ee.ImageCollection(COLLECTION)
available = set(ee.Image(coll.first()).bandNames().getInfo())
bands = [b for b in WANTED if b in available]
absent = [b for b in WANTED if b not in available]
print(f"\nbands requested : {len(WANTED)}")
print(f"bands available : {len(bands)}  -> {bands}")
if absent:
    print(f"not in this collection (skipped): {absent}")
if not bands:
    raise SystemExit("No requested band exists. Check the collection id.")

first = ee.Date(coll.first().get("system:time_start")).format("YYYY-MM-dd").getInfo()
last = ee.Date(coll.sort("system:time_start", False).first()
               .get("system:time_start")).format("YYYY-MM-dd").getInfo()
print(f"collection spans: {first} to {last}")

# ============================================================ 2. EXTRACT ======
banner("STEP 2 | EXTRACT, ONE SEASON AT A TIME")
print("Monthly means of 3-hourly fields, aggregated to the district polygon.\n")


def season_image(year):
    parts = []
    for tag, (which, month) in zip(MONTH_TAG, WINDOW):
        y = year if which == "Y" else year + 1
        start = ee.Date.fromYMD(y, month, 1)
        img = (coll.filterDate(start, start.advance(1, "month"))
               .select(bands).mean()
               .rename([f"{tag}_smap_{b}" for b in bands]))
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
                scale=SCALE, tileScale=4)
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
            vc = [c for c in d.columns
                  if c not in ("adm2_code", "year", "rabi_season")]
            filled = d[vc].notna().mean().mean() if vc else 0
            print(f"  {year}-{str(year + 1)[-2:]}  {len(d):4d} districts  "
                  f"{len(vc):3d} variables  {100 * filled:5.1f}% filled  "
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

# ============================================================= 3. COMBINE =====
banner("STEP 3 | COMBINE AND CHECK")
if not done:
    raise SystemExit("Nothing extracted.")

sm = pd.concat([pd.read_csv(f) for f in sorted(done)], ignore_index=True)
sm = sm.merge(cross[["district_id", "state", "icrisat_district", "adm2_code"]],
              on="adm2_code", how="left")
front = ["district_id", "state", "icrisat_district", "adm2_code",
         "year", "rabi_season"]
sm = sm[front + [c for c in sm.columns if c not in front]]

print(f"rows      : {len(sm)}   expected {len(codes) * len(done)}")
print(f"districts : {sm.district_id.nunique()}   seasons {sm.rabi_season.nunique()}")

vcols = [c for c in sm.columns if c not in front]
miss = (100 * sm[vcols].isna().mean()).sort_values(ascending=False)
print(f"variables fully present: {int((miss == 0).sum())} of {len(vcols)}")
if (miss > 0).any():
    print(miss[miss > 0].head(6).round(2).to_string())

banner("STEP 4 | SANITY CHECKS")
for c in ["oct_smap_sm_rootzone", "jan_smap_sm_rootzone",
          "oct_smap_sm_surface", "jan_smap_sm_rootzone_wetness"]:
    if c in sm.columns:
        s = sm[c].dropna()
        print(f"{c:34s} {s.min():7.3f} .. {s.max():7.3f}   mean {s.mean():6.3f}")

print("\nVolumetric water content is m3/m3 and should sit between roughly 0.02")
print("and 0.55; wetness is a 0-1 fraction of the cell's own available range.")

if {"oct_smap_sm_rootzone", "apr_smap_sm_rootzone"}.issubset(sm.columns):
    dep = (sm.oct_smap_sm_rootzone - sm.apr_smap_sm_rootzone).mean()
    print(f"\nmean drawdown October to April: {dep:+.3f} m3/m3")
    print("This should be clearly positive: the rabi season runs the profile")
    print("down from its post-monsoon peak, which is the mechanism the whole")
    print("study rests on. ERA5-Land put this at +0.128 over Sep-Apr.")

out = DIR_PROC / "smap_monthly_district.csv"
sm.to_csv(out, index=False)
print(f"\nwritten : {out}")

banner("SCRIPT 20 COMPLETE")
print("Done.")
