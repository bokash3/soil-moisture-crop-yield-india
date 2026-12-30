"""
================================================================================
SCRIPT 05 - EXPORT GAUL DISTRICT LIST FOR INDIA        [Python, earthengine-api]
Project : Conditional value of satellite soil moisture for crop yield prediction

WHAT THIS DOES
Pulls the name, code, state, area and centroid of every level-2 administrative
unit in India from the FAO GAUL 2015 boundary layer, and writes them straight
to a local CSV. This list is matched against the ICRISAT district list before
any environmental variable is extracted, because attaching one district's
climate to another district's yield is an error no later diagnostic catches.

WHY GAUL 2015
It predates most of the district splits of the 2010s, so its units sit closer
to the administrative geography the ICRISAT yield series was reported under
(1990-2019) than a present-day boundary file would.

WHY NO DRIVE EXPORT
The table is small (about 600 rows), so it is fetched directly into Python.
That avoids the Drive round-trip entirely: run the script, get the file.

--------------------------------------------------------------------------------
ONE-TIME SETUP (do this once, then never again)

  1. Register for Earth Engine at https://code.earthengine.google.com/
     Choose "Register a Noncommercial / Academic project".
     Note the project id you are given - it usually looks like  ee-yourname

  2. In PowerShell, with the virtual environment active:
        pip install earthengine-api
        earthengine authenticate
     A browser window opens; sign in and paste the token back if asked.

  3. Put your project id in PROJECT_ID below, then run:
        python 05_export_gaul_districts.py
--------------------------------------------------------------------------------
Outputs : data/external/gaul_india_districts.csv
          outputs/tables/T05_gaul_states.csv
================================================================================
"""

from pathlib import Path
import sys
import time
import pandas as pd

try:
    import ee
except ImportError:
    sys.exit("earthengine-api is not installed.\n"
             "Run:  pip install earthengine-api")

# ------------------------------------------------------------------ CONFIG ---
PROJECT_ID = ""          # e.g. "ee-yourname". Leave empty to try auto-detection.

# The full-resolution layer is exact but slower. The simplified one is ~10x
# faster and is plenty for name matching and centroid checks. Switch to the
# full layer later, when polygons are actually used for zonal statistics.
USE_SIMPLIFIED = True

ROOT = Path(__file__).resolve().parents[1]
DIR_EXT = ROOT / "data" / "external"
DIR_TAB = ROOT / "outputs" / "tables"
for d in (DIR_EXT, DIR_TAB):
    d.mkdir(parents=True, exist_ok=True)


def banner(t):
    print("\n" + "=" * 84)
    print(t)
    print("=" * 84)


# ========================================================= 1. CONNECT =========
banner("STEP 1 | CONNECT TO EARTH ENGINE")


def _project_file():
    return ROOT / ".ee_project"


def _remembered_project():
    f = _project_file()
    if f.exists():
        pid = f.read_text(encoding="utf-8").strip()
        return pid or None
    return None


def initialise():
    """Initialise Earth Engine, remembering the project id after the first run.

    Earth Engine now requires a Cloud project for every call. Rather than make
    the user edit this file, the id is asked for once and cached in .ee_project
    next to the script, so later runs start silently.
    """
    pid = PROJECT_ID or _remembered_project()

    if not pid:
        try:
            ee.Initialize()
            print("initialised without an explicit project id")
            return
        except Exception:
            pass

    if not pid:
        print("\nEarth Engine needs your Cloud project id.")
        print("Find it at https://code.earthengine.google.com/ - it is shown in the")
        print("top-right corner, and usually looks like  ee-yourname")
        pid = input("\nProject id: ").strip()
        if not pid:
            raise SystemExit("No project id given. Nothing to do.")

    try:
        ee.Initialize(project=pid)
    except Exception as e:
        raise SystemExit(
            f"\nEarth Engine refused project '{pid}'.\n"
            f"Reason: {str(e)[:200]}\n\n"
            "Check that:\n"
            "  1. the id is copied exactly as shown in the Code Editor\n"
            "  2. registration finished (you can open the Code Editor and run code)\n"
            "  3. you have authenticated:  earthengine authenticate\n"
            f"\nTo forget a wrong id, delete the file  {_project_file()}\n")

    print(f"initialised with project: {pid}")
    try:
        _project_file().write_text(pid, encoding="utf-8")
        print(f"project id remembered in {_project_file().name} "
              "(delete that file to change it)")
    except Exception:
        pass


try:
    initialise()
except ee.EEException:
    print("not authenticated yet - opening the sign-in flow ...")
    ee.Authenticate()
    initialise()

ASSET = ("FAO/GAUL_SIMPLIFIED_500m/2015/level2" if USE_SIMPLIFIED
         else "FAO/GAUL/2015/level2")
print(f"boundary layer : {ASSET}")

# ============================================================ 2. FILTER =======
banner("STEP 2 | SELECT INDIA")

gaul2 = ee.FeatureCollection(ASSET)
india = gaul2.filter(ee.Filter.eq("ADM0_NAME", "India"))

n = india.size().getInfo()
print(f"level-2 units in India : {n}")
if n == 0:
    raise SystemExit("No Indian units returned. Check the asset id and your access.")

props = india.first().propertyNames().getInfo()
print(f"properties available   : {sorted(p for p in props if not p.startswith('system'))}")

states = sorted(india.aggregate_array("ADM1_NAME").distinct().getInfo())
print(f"\nGAUL state names ({len(states)}):")
for s in states:
    print(f"  - {s}")
pd.DataFrame({"gaul_state": states}).to_csv(DIR_TAB / "T05_gaul_states.csv", index=False)

# =========================================================== 3. FETCH =========
banner("STEP 3 | FETCH DISTRICT TABLE")
print("Fetched one state at a time so a slow request cannot lose the whole job.\n")


def to_row(f):
    """Server-side: strip geometry, keep identifiers plus area and centroid."""
    geom = f.geometry(maxError=1000)
    return ee.Feature(None, {
        "ADM1_NAME": f.get("ADM1_NAME"),
        "ADM2_NAME": f.get("ADM2_NAME"),
        "ADM1_CODE": f.get("ADM1_CODE"),
        "ADM2_CODE": f.get("ADM2_CODE"),
        "area_km2": geom.area(maxError=1000).divide(1e6),
        "lon": ee.List(geom.centroid(maxError=1000).coordinates()).get(0),
        "lat": ee.List(geom.centroid(maxError=1000).coordinates()).get(1),
    })


rows, failed = [], []
t0 = time.time()
for i, st in enumerate(states, 1):
    sub = india.filter(ee.Filter.eq("ADM1_NAME", st)).map(to_row)
    try:
        feats = sub.getInfo()["features"]
        rows.extend(f["properties"] for f in feats)
        print(f"  [{i:2d}/{len(states)}] {st:28s} {len(feats):4d} districts")
    except Exception as e:
        failed.append(st)
        print(f"  [{i:2d}/{len(states)}] {st:28s} FAILED: {str(e)[:60]}")

print(f"\nfetched {len(rows)} districts in {time.time() - t0:.1f} s")
if failed:
    print(f"!! failed states: {failed}")
    print("   Re-run the script; failures are usually transient timeouts.")

if not rows:
    raise SystemExit("Nothing fetched. Check your connection and Earth Engine access.")

# ============================================================ 4. TIDY =========
banner("STEP 4 | TIDY AND CHECK")

gaul = pd.DataFrame(rows)
gaul = gaul.rename(columns={"ADM1_NAME": "gaul_state", "ADM2_NAME": "gaul_district",
                            "ADM1_CODE": "adm1_code", "ADM2_CODE": "adm2_code"})
gaul["area_km2"] = gaul["area_km2"].round(1)
gaul["lon"] = gaul["lon"].round(4)
gaul["lat"] = gaul["lat"].round(4)
gaul = gaul.sort_values(["gaul_state", "gaul_district"]).reset_index(drop=True)

print(f"rows        : {len(gaul)}")
print(f"states      : {gaul.gaul_state.nunique()}")
print(f"area range  : {gaul.area_km2.min():.0f} - {gaul.area_km2.max():.0f} km2")
print(f"lon range   : {gaul.lon.min():.2f} - {gaul.lon.max():.2f}")
print(f"lat range   : {gaul.lat.min():.2f} - {gaul.lat.max():.2f}")

dupes = gaul[gaul.duplicated(["gaul_state", "gaul_district"], keep=False)]
print(f"duplicate state+district pairs : {len(dupes)}")
if len(dupes):
    print(dupes[["gaul_state", "gaul_district", "adm2_code"]].to_string(index=False))

outside = gaul[(gaul.lon < 66) | (gaul.lon > 99) | (gaul.lat < 5) | (gaul.lat > 38)]
if len(outside):
    print(f"\n!! {len(outside)} centroids fall outside India's bounding box:")
    print(outside[["gaul_state", "gaul_district", "lon", "lat"]].to_string(index=False))

print("\ndistricts per state:")
print(gaul.groupby("gaul_state").size().sort_values(ascending=False).to_string())

# =========================================================== 5. EXPORT ========
banner("STEP 5 | EXPORT")
out = DIR_EXT / "gaul_india_districts.csv"
gaul.to_csv(out, index=False)
print(f"written : {out}")
print(f"rows    : {len(gaul)}")
print("\nNothing is matched yet. The next script pairs this table against")
print("data/interim/district_list_for_matching.csv and flags every unit whose")
print("match is not certain, for manual review before any climate data is used.")

banner("SCRIPT 05 COMPLETE")
print("Done.")
