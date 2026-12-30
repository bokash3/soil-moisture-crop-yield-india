"""
================================================================================
SCRIPT 24 - A RABI-SPECIFIC CROPLAND MASK
Project : Conditional value of soil water for crop yield anomaly prediction

WHY THIS RUN EXISTS
The general cropland mask of script 16 is too coarse for a rabi crop.

Script 16 masked to land classified as cropland at some point in the year. In
central India only a third to two thirds of net cropped area is sown in rabi;
the rest lies fallow after kharif. A district mean therefore blends the target
crop with bare soil and with whatever stays green year round. The resulting
seasonal profile - 0.470 in October, 0.435 in November, 0.482 in January -
is not a rabi crop. A chickpea canopy reaches NDVI of 0.7-0.8 at flowering.

That matters because the paper's central framing is that soil water adds skill
BEYOND the crop's own observed canopy state. If the canopy index is a diluted
district average, the baseline is weaker than claimed and the framing
overreaches. No wording fixes this; the mask has to be sharper.

THE PHENOLOGICAL DISCRIMINANT
Rabi-cropped land has a specific annual signature: green in January-February,
bare in the pre-monsoon window of May-June after the rabi harvest and before
the monsoon breaks. Kharif-only land is the reverse, and perennials such as
sugarcane and orchards stay green throughout. A pixel is therefore kept only if

    mean NDVI(Jan-Feb)  -  mean NDVI(May-Jun)  >=  RABI_AMPLITUDE_MIN
    and mean NDVI(Jan-Feb)                     >=  RABI_PEAK_MIN
    and it is cropland in the land-cover product

May-June is used as the baseline rather than October because October in India
still carries standing kharif cotton, pigeonpea and rice - which is why the
original check in script 16 was misleading.

The mask is a multi-year climatology, not year-specific, for the same reason as
before: a mask that changes annually lets land-cover change enter the yield
anomaly as a spurious trend.

A USEFUL BY-PRODUCT
The share of a district's cropland that passes the rabi test is exported as
`rabi_fraction`. It is an independent descriptor of how rabi-oriented each
district is, and is a candidate covariate for the conditional analysis.

WHAT TO EXPECT, AND HOW TO JUDGE IT
If the mask works, mean January NDVI should rise well above the 0.482 of the
diluted mask, and the January-minus-May amplitude should be large. If the
correlation with yield anomaly also rises above the +0.225 of the diluted
index, the vegetation baseline is genuinely stronger and the central test
becomes harder - which is the outcome to hope for, not to fear. If the
soil-water contrast survives that harder test, the finding is considerably
more secure. If it does not, that is the honest answer and must be reported.

Inputs  : data/interim/district_crosswalk_final.csv
Outputs : data/interim/modis_rabi/season_YYYY.csv        (resumable)
          data/processed/modis_rabi_district.csv
          outputs/tables/T24_mask_diagnostics.csv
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
DIR_SEASON = ROOT / "data" / "interim" / "modis_rabi"
DIR_PROC = ROOT / "data" / "processed"
DIR_TAB = ROOT / "outputs" / "tables"
for d in (DIR_SEASON, DIR_PROC, DIR_TAB):
    d.mkdir(parents=True, exist_ok=True)

START_YEAR, END_YEAR = 2000, 2019
WINDOW = [("Y", 10), ("Y", 11), ("Y", 12),
          ("Y1", 1), ("Y1", 2), ("Y1", 3), ("Y1", 4)]
MONTH_TAG = ["oct", "nov", "dec", "jan", "feb", "mar", "apr"]

VI_COLLECTION = "MODIS/061/MOD13A1"
LANDCOVER = "MODIS/061/MCD12Q1"
BOUNDARIES = "FAO/GAUL/2015/level2"
SCALE = 1000

CROP_CLASSES = [12, 14]
MASK_MIN_FRACTION = 0.5

# Phenological thresholds. Deliberately permissive: the aim is to remove
# kharif-only and perennial land, not to select the purest chickpea fields.
CLIM_Y0, CLIM_Y1 = 2001, 2019
RABI_PEAK_MIN = 0.35          # Jan-Feb climatological NDVI
RABI_AMPLITUDE_MIN = 0.12     # Jan-Feb minus May-Jun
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
                print(f"  connection problem ({attempt}/{retries}); retrying in "
                      f"{10 * attempt}s")
                time.sleep(10 * attempt)
                continue
            raise SystemExit(f"\nEarth Engine failed to start.\n{msg[:200]}\n")


# =============================================================== 1. SETUP =====
banner("STEP 1 | SETUP")
ee_start()

if not F_CROSS.exists():
    raise SystemExit(f"Missing {F_CROSS}. Run scripts 06-08 first.")
cross = pd.read_csv(F_CROSS)
codes = sorted(int(c) for c in cross.adm2_code.dropna().unique())
print(f"districts : {len(codes)}   seasons : {START_YEAR}-{END_YEAR}")

fc = (ee.FeatureCollection(BOUNDARIES)
      .filter(ee.Filter.inList("ADM2_CODE", codes))
      .select(["ADM2_CODE"]))
print(f"polygons  : {fc.size().getInfo()}")

vi = ee.ImageCollection(VI_COLLECTION)

# ======================================================== 2. BUILD MASKS =====
banner("STEP 2 | BUILD THE MASKS")

lc = ee.ImageCollection(LANDCOVER).select("LC_Type1")
is_crop = lc.map(lambda im: im.remap(CROP_CLASSES, [1] * len(CROP_CLASSES), 0))
cropland = is_crop.mean().gte(MASK_MIN_FRACTION)
print(f"cropland: IGBP classes {CROP_CLASSES} in >= {MASK_MIN_FRACTION:.0%} of years")


def clim(m_start, m_end):
    """Climatological mean NDVI for a month range across CLIM_Y0..CLIM_Y1."""
    return (vi.select("NDVI")
            .filter(ee.Filter.calendarRange(CLIM_Y0, CLIM_Y1, "year"))
            .filter(ee.Filter.calendarRange(m_start, m_end, "month"))
            .mean().multiply(0.0001))


ndvi_rabi = clim(1, 2)        # January-February: rabi canopy peak
ndvi_bare = clim(5, 6)        # May-June: post-harvest, pre-monsoon baseline
amplitude = ndvi_rabi.subtract(ndvi_bare)

rabi_mask = (cropland
             .And(ndvi_rabi.gte(RABI_PEAK_MIN))
             .And(amplitude.gte(RABI_AMPLITUDE_MIN)))

print(f"rabi test: Jan-Feb NDVI >= {RABI_PEAK_MIN} and "
      f"(Jan-Feb minus May-Jun) >= {RABI_AMPLITUDE_MIN}")
print(f"climatology period: {CLIM_Y0}-{CLIM_Y1}")

# ============================================== 3. HOW MUCH SURVIVES? ========
banner("STEP 3 | MASK DIAGNOSTICS PER DISTRICT")
print("rabi_fraction = rabi-cropped pixels / cropland pixels\n")

counts = (ee.Image.cat([
    cropland.rename("crop_px"),
    rabi_mask.rename("rabi_px"),
    ndvi_rabi.updateMask(rabi_mask).rename("ndvi_janfeb_rabi"),
    amplitude.updateMask(rabi_mask).rename("amplitude_rabi"),
]))

try:
    stats = counts.select(["crop_px", "rabi_px"]).reduceRegions(
        collection=fc, reducer=ee.Reducer.sum(), scale=SCALE, tileScale=8)
    means = counts.select(["ndvi_janfeb_rabi", "amplitude_rabi"]).reduceRegions(
        collection=stats, reducer=ee.Reducer.mean(), scale=SCALE, tileScale=8)
    feats = means.getInfo()["features"]
    diag = pd.DataFrame([f["properties"] for f in feats])
    diag = diag.rename(columns={"ADM2_CODE": "adm2_code"})
    diag["rabi_fraction"] = diag["rabi_px"] / diag["crop_px"].replace(0, pd.NA)
    diag = diag.merge(cross[["district_id", "state", "icrisat_district",
                             "adm2_code"]], on="adm2_code", how="left")
    diag.to_csv(DIR_TAB / "T24_mask_diagnostics.csv", index=False)

    rf = diag["rabi_fraction"].dropna()
    print(f"rabi_fraction   : {rf.min():.3f} .. {rf.max():.3f}   "
          f"mean {rf.mean():.3f}   median {rf.median():.3f}")
    print(f"districts with < 5% rabi-cropped pixels: {int((rf < 0.05).sum())}")
    nj = diag["ndvi_janfeb_rabi"].dropna()
    print(f"Jan-Feb NDVI on retained pixels : {nj.min():.3f} .. {nj.max():.3f}   "
          f"mean {nj.mean():.3f}")
    print("  (the diluted mask in script 16 gave a January mean of 0.482)")
    am = diag["amplitude_rabi"].dropna()
    print(f"Jan-Feb minus May-Jun amplitude : mean {am.mean():.3f}")
except Exception as e:
    print(f"diagnostics skipped: {str(e)[:110]}")
    diag = None

# ============================================================ 4. EXTRACT =====
banner("STEP 4 | EXTRACT WITH THE RABI MASK")

vi2 = vi.select(["NDVI", "EVI"])


def season_image(year):
    parts = []
    for tag, (which, month) in zip(MONTH_TAG, WINDOW):
        y = year if which == "Y" else year + 1
        start = ee.Date.fromYMD(y, month, 1)
        img = (vi2.filterDate(start, start.advance(1, "month"))
               .max().multiply(0.0001)
               .updateMask(rabi_mask)
               .rename([f"{tag}_rndvi", f"{tag}_revi"]))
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

print(f"\nseasons saved {len(done)}   failed {len(failed)} {failed if failed else ''}")
if not done:
    raise SystemExit("Nothing extracted.")

# ============================================================= 5. COMBINE ====
banner("STEP 5 | COMBINE AND COMPARE WITH THE DILUTED MASK")

mod = pd.concat([pd.read_csv(f) for f in sorted(done)], ignore_index=True)
mod = mod.merge(cross[["district_id", "state", "icrisat_district", "adm2_code"]],
                on="adm2_code", how="left")
if diag is not None:
    mod = mod.merge(diag[["adm2_code", "rabi_fraction"]], on="adm2_code", how="left")

front = ["district_id", "state", "icrisat_district", "adm2_code",
         "year", "rabi_season"]
mod = mod[front + [c for c in mod.columns if c not in front]]

print(f"rows {len(mod)}   districts {mod.district_id.nunique()}   "
      f"seasons {mod.rabi_season.nunique()}")

vcols = [c for c in mod.columns if c.endswith("_rndvi") or c.endswith("_revi")]
miss = (100 * mod[vcols].isna().mean()).sort_values(ascending=False)
print(f"variables fully present: {int((miss == 0).sum())} of {len(vcols)}")
if (miss > 0).any():
    print("districts with too little rabi-cropped land produce gaps:")
    print(miss[miss > 0].head(6).round(2).to_string())

banner("STEP 6 | SEASONAL PROFILE, SHARPENED AGAINST DILUTED")
old = {"oct": 0.470, "nov": 0.435, "dec": 0.455, "jan": 0.482,
       "feb": 0.460, "mar": 0.365, "apr": 0.263}
print(f"{'month':6s} {'diluted':>9s} {'rabi mask':>10s} {'change':>8s}")
new_prof = {}
for m in MONTH_TAG:
    c = f"{m}_rndvi"
    if c in mod.columns:
        v = mod[c].mean()
        new_prof[m] = v
        print(f"{m:6s} {old.get(m, float('nan')):9.3f} {v:10.3f} "
              f"{v - old.get(m, float('nan')):+8.3f}")

if new_prof:
    peak_m = max(new_prof, key=new_prof.get)
    trough_m = min(new_prof, key=new_prof.get)
    amp = new_prof[peak_m] - new_prof[trough_m]
    print(f"\npeak {peak_m} = {new_prof[peak_m]:.3f}   "
          f"trough {trough_m} = {new_prof[trough_m]:.3f}   amplitude {amp:.3f}")
    print("(diluted mask: peak jan 0.482, trough apr 0.263, amplitude 0.219)")
    if new_prof.get("jan", 0) > 0.55:
        print("\nJanuary NDVI is now well above the diluted value. The mask is")
        print("following a rabi canopy rather than a district average, and the")
        print("vegetation baseline in the ablation is correspondingly stronger.")
    else:
        print("\nJanuary NDVI has not risen much. Consider raising")
        print("RABI_AMPLITUDE_MIN, or accept that MODIS at 500 m over smallholder")
        print("fields cannot resolve a pure rabi canopy and say so in the paper.")

out = DIR_PROC / "modis_rabi_district.csv"
mod.to_csv(out, index=False)
print(f"\nwritten : {out}")

banner("SCRIPT 24 COMPLETE")
print("Done.")
