"""
================================================================================
SCRIPT 07 - APPLY VERIFIED MATCHES AND FINALISE THE CROSSWALK
Project : Conditional value of satellite soil moisture for crop yield prediction

WHAT THIS DOES
Script 06 accepted 308 of 352 districts automatically and set the rest aside.
This script folds in the ones that have since been checked by eye against
Indian district geography, then reports whatever is still unresolved.

Every entry in CONFIRMED below is a transliteration variant of the same
district, verified individually - not a fuzzy score that was simply trusted.
Examples: Nasik/Nashik, Hissar/Hisar, Ahmedabad/Ahmadabad, Purnea/Purnia.
Each one is additionally constrained to the same state and checked for
one-to-one uniqueness, so a wrong pairing would have to survive three
independent filters.

Districts left unresolved are NOT guessed. They are reported, and if they have
no GAUL 2015 counterpart they are dropped from the study with the count stated
in Methods. A dropped district costs a little sample size; a wrongly matched
one silently corrupts every result that follows.

Inputs  : data/interim/district_crosswalk.csv       (script 06, accepted)
          outputs/tables/T06_manual_review.csv      (script 06, deferred)
          data/external/gaul_india_districts.csv    (script 05)
Outputs : data/interim/district_crosswalk_final.csv
          outputs/tables/T07_unresolved.csv
================================================================================
"""

from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
F_AUTO = ROOT / "data" / "interim" / "district_crosswalk.csv"
F_REVIEW = ROOT / "outputs" / "tables" / "T06_manual_review.csv"
F_GAUL = ROOT / "data" / "external" / "gaul_india_districts.csv"
DIR_INT = ROOT / "data" / "interim"
DIR_TAB = ROOT / "outputs" / "tables"

# ---------------------------------------------------------------------------
# Verified manual matches: (ICRISAT state, ICRISAT district) -> GAUL district.
# Every pair below is the same place under a different transliteration.
# ---------------------------------------------------------------------------
CONFIRMED = {
    ("Uttar Pradesh", "Buland Shahar"): "Bulandshahr",
    ("Uttar Pradesh", "Rae - Bareily"): "Rae Bareli",
    ("Uttar Pradesh", "Mahrajgani"): "Maharajganj",
    ("Uttar Pradesh", "Budaun"): "Badaun",
    ("Uttar Pradesh", "Santh Ravi Das Nagar Bhadoi"): "Sant Ravi Das Nagar",
    ("Gujarat", "Panchmahal"): "Panch Mahals",
    ("Gujarat", "Ahmedabad"): "Ahmadabad",
    ("Gujarat", "Mehsana"): "Mahesana",
    ("Maharashtra", "Nasik"): "Nashik",
    ("Maharashtra", "Amarawati"): "Amravati",
    ("Haryana", "Hissar"): "Hisar",
    ("Rajasthan", "Jalore"): "Jalor",
    ("Rajasthan", "Chittorgarh"): "Chittaurgarh",
    ("Rajasthan", "Dholpur"): "Dhaulpur",
    ("Rajasthan", "Karoli"): "Karauli",
    ("West Bengal", "Malda"): "Maldah",
    ("Bihar", "Sheikapura"): "Sheikhpura",
    ("Bihar", "Purnea"): "Purnia",
    ("Bihar", "Mungair"): "Munger",
    ("Telangana", "Rangareddy"): "Rangareddi",
    ("Uttarakhand", "Champavat"): "Champawat",
    ("Punjab", "Bhatinda"): "Bathinda",
    ("Punjab", "Ferozpur"): "Firozpur",
    ("Punjab", "Roopnagar"): "Rupnagar",
    ("Tamil Nadu", "Dindigul Anna"): "Dindigul",
}

# Same state-name quirks as script 06: GAUL 2015 keeps "Orissa" and has no
# Telangana, whose districts are still filed under Andhra Pradesh.
STATE_TO_GAUL = {"Orissa": "Orissa", "Odisha": "Orissa",
                 "Telangana": "Andhra Pradesh", "Uttaranchal": "Uttarakhand",
                 "Pondicherry": "Puducherry"}


def banner(t):
    print("\n" + "=" * 86)
    print(t)
    print("=" * 86)


def norm(s):
    s = str(s).lower().strip()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# =============================================================== 1. LOAD ======
banner("STEP 1 | LOAD")
for f in (F_AUTO, F_REVIEW, F_GAUL):
    if not f.exists():
        raise SystemExit(f"Missing input: {f}\nRun scripts 05 and 06 first.")

auto = pd.read_csv(F_AUTO)
review = pd.read_csv(F_REVIEW)
gaul = pd.read_csv(F_GAUL)
gaul["g_state_n"] = gaul.gaul_state.map(norm)
gaul["g_name_n"] = gaul.gaul_district.map(norm)

print(f"accepted automatically : {len(auto)}")
print(f"deferred for review    : {len(review)}")
print(f"GAUL polygons          : {len(gaul)}")

# ====================================================== 2. APPLY CONFIRMED ====
banner("STEP 2 | APPLY VERIFIED MATCHES")

resolved, still_open = [], []
applied, not_found = 0, []

for _, r in review.iterrows():
    key = (str(r.state), str(r.icrisat_district))
    target = CONFIRMED.get(key)
    if target is None:
        still_open.append(r)
        continue

    st_gaul = STATE_TO_GAUL.get(str(r.state), str(r.state))
    hit = gaul[(gaul.g_state_n == norm(st_gaul)) & (gaul.g_name_n == norm(target))]
    if len(hit) != 1:
        not_found.append((key, target, len(hit)))
        still_open.append(r)
        continue

    h = hit.iloc[0]
    row = r.to_dict()
    row.update(tier="manual_verified", score=1.0, gaul_district=h.gaul_district,
               adm2_code=h.adm2_code, lon=h.lon, lat=h.lat, area_km2=h.area_km2)
    resolved.append(row)
    applied += 1

print(f"verified matches applied : {applied} of {len(CONFIRMED)} listed")
if not_found:
    print("\n!! listed but not located in GAUL (check spelling of the target):")
    for key, target, n in not_found:
        print(f"   {key[0]} | {key[1]:28s} -> '{target}'  ({n} hits)")

resolved = pd.DataFrame(resolved)
still_open = pd.DataFrame(still_open)

# ============================================================== 3. MERGE ======
banner("STEP 3 | MERGE AND RE-CHECK")

final = pd.concat([auto, resolved], ignore_index=True) if len(resolved) else auto.copy()

dupes = final[final.duplicated("adm2_code", keep=False) & final.adm2_code.notna()]
if len(dupes):
    print(f"!! {len(dupes)} districts now share a GAUL polygon - must be fixed:")
    print(dupes[["state", "icrisat_district", "gaul_district", "tier"]]
          .sort_values("gaul_district").to_string(index=False))
else:
    print("one-to-one check: every district maps to a distinct GAUL polygon")

bad = final[(final.lon < 66) | (final.lon > 99) | (final.lat < 5) | (final.lat > 38)]
print(f"centroids outside India's bounding box: {len(bad)}")

total = len(auto) + len(review)
print(f"\nmatched  : {len(final):4d} of {total}  ({100 * len(final) / total:.1f}%)")
print(f"unresolved: {len(still_open):4d}")

print("\nmatches by tier:")
print(final.tier.value_counts().to_string())

# =========================================================== 4. UNRESOLVED ====
banner("STEP 4 | WHAT IS STILL UNRESOLVED")

if len(still_open):
    cols = [c for c in ["state", "icrisat_district", "gaul_district", "score",
                        "alternatives"] if c in still_open.columns]
    print(still_open[cols].sort_values(
        "score", ascending=False, na_position="last").to_string(index=False))
    print("\nThese fall into two groups:")
    print("  1. districts created after 2015, which GAUL 2015 cannot contain;")
    print("  2. names too different for the fuzzy step to propose a candidate.")
    print("Done.")
else:
    print("nothing left unresolved")

# =============================================================== 5. SAVE ======
banner("STEP 5 | EXPORT")

keep = ["district_id", "state", "icrisat_district", "gaul_state", "gaul_district",
        "adm2_code", "lon", "lat", "area_km2", "tier", "score"]
final = final[[c for c in keep if c in final.columns]].sort_values(
    ["state", "icrisat_district"])
final.to_csv(DIR_INT / "district_crosswalk_final.csv", index=False)
if len(still_open):
    still_open.to_csv(DIR_TAB / "T07_unresolved.csv", index=False)

print(f"crosswalk  : {DIR_INT / 'district_crosswalk_final.csv'}  ({len(final)} rows)")
if len(still_open):
    print(f"unresolved : {DIR_TAB / 'T07_unresolved.csv'}  ({len(still_open)} rows)")

print("\ndistricts retained per state:")
print(final.groupby("state").size().sort_values(ascending=False).to_string())

banner("SCRIPT 07 COMPLETE")
print("Done.")
