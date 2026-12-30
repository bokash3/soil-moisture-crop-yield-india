"""
================================================================================
SCRIPT 08 - RESOLVE THE REMAINING DISTRICTS
Project : Conditional value of satellite soil moisture for crop yield prediction

WHAT THIS DOES
Script 07 matched 333 of 352 districts and left 19 aside. Each of those 19 has
since been checked individually against Indian district geography, and the
pairings are applied here. Nothing already matched is altered.

This runs as a separate file rather than an edit to script 07, so there is no
risk of an older copy being executed by mistake.

WHY EACH REMAINING PAIR IS SAFE
They fall into four groups, none of which is a guess:
  * transliteration  - Hooghly/Hugli, Burdwan/Barddhaman, Yeotmal/Yavatmal
  * abbreviation     - G.B.Nagar/Gautam Buddha Nagar, S.B.S Nagar/Nawan Shehar
  * renamed after 2015 - Kadapa YSR/Cuddapah, Amroha/Jyotiba Phule Nagar
  * older geographic name in GAUL - Khandwa/East Nimar, Khargone/West Nimar

Two pairs carry a genuine ambiguity and are protected by the one-to-one check:
Kanpur Nagar/Kanpur (Kanpur Dehat is a separate district) and Garhwal/Pauri
Garhwal (Tehri Garhwal is separate). If either collided with an existing match
the script reports it and refuses to accept it.

Inputs  : data/interim/district_crosswalk_final.csv   (script 07, 333 rows)
          outputs/tables/T07_unresolved.csv           (script 07, 19 rows)
          data/external/gaul_india_districts.csv      (script 05)
Output  : data/interim/district_crosswalk_final.csv   (overwritten, 352 rows)
================================================================================
"""

from pathlib import Path
import re
import shutil
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
F_CROSS = ROOT / "data" / "interim" / "district_crosswalk_final.csv"
F_OPEN = ROOT / "outputs" / "tables" / "T07_unresolved.csv"
F_GAUL = ROOT / "data" / "external" / "gaul_india_districts.csv"
DIR_TAB = ROOT / "outputs" / "tables"

# A value may be a list: candidates are tried in order. This covers cases where
# GAUL's choice of name is not certain in advance.
RESOLVED = {
    ("West Bengal", "Cooch Behar"): "Kochbihar",
    ("West Bengal", "Hooghly"): "Hugli",
    ("West Bengal", "Burdwan"): "Barddhaman",
    ("West Bengal", "24 - Paraganas North"): "North 24 Parganas",
    ("Uttarakhand", "Garhwal"): "Pauri Garhwal",
    ("Madhya Pradesh", "Sheopur Kalan"): "Sheopur",
    ("Madhya Pradesh", "Khandwa"): ["East Nimar", "Khandwa"],
    ("Madhya Pradesh", "Khargone"): ["West Nimar", "Khargone"],
    ("Gujarat", "Kutch"): "Kachchh",
    ("Bihar", "Bhabhua Kaimur"): ["Bhabua", "Kaimur"],
    ("Andhra Pradesh", "Kadapa YSR"): "Cuddapah",
    ("Punjab", "S.B.S Nagar"): ["Nawan Shehar", "Nawanshahr"],
    ("Punjab", "Shri Mukatsar Sahib"): "Muktsar",
    ("Maharashtra", "Yeotmal"): "Yavatmal",
    ("Uttar Pradesh", "G.B.Nagar"): "Gautam Buddha Nagar",
    ("Uttar Pradesh", "Amroha J.B.Fulenagar"): "Jyotiba Phule Nagar",
    ("Uttar Pradesh", "Kheri"): "Lakhimpur Kheri",
    ("Uttar Pradesh", "Kanpur Nagar"): "Kanpur",
    ("Uttar Pradesh", "Kushi Nagar Padrauna"): "Kushinagar",
}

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
for f in (F_CROSS, F_OPEN, F_GAUL):
    if not f.exists():
        raise SystemExit(f"Missing input: {f}\nRun scripts 05-07 first.")

cross = pd.read_csv(F_CROSS)
open_ = pd.read_csv(F_OPEN)
gaul = pd.read_csv(F_GAUL)
gaul["g_state_n"] = gaul.gaul_state.map(norm)
gaul["g_name_n"] = gaul.gaul_district.map(norm)

print(f"already matched : {len(cross)}")
print(f"still open      : {len(open_)}")
print(f"pairings listed : {len(RESOLVED)}")

shutil.copy(F_CROSS, F_CROSS.with_suffix(".backup.csv"))
print(f"backup written  : {F_CROSS.with_suffix('.backup.csv').name}")

taken = set(cross.adm2_code.dropna().astype(int))

# ============================================================== 2. APPLY ======
banner("STEP 2 | APPLY THE REMAINING PAIRINGS")

added, missing, collided = [], [], []

for _, r in open_.iterrows():
    key = (str(r.state), str(r.icrisat_district))
    target = RESOLVED.get(key)
    if target is None:
        missing.append((key, "no pairing listed"))
        continue

    candidates = [target] if isinstance(target, str) else list(target)
    pool = gaul[gaul.g_state_n == norm(STATE_TO_GAUL.get(str(r.state), str(r.state)))]

    hit, used = None, None
    for cand in candidates:
        h = pool[pool.g_name_n == norm(cand)]
        if len(h) == 1:
            hit, used = h.iloc[0], cand
            break
    if hit is None:
        missing.append((key, "tried " + " / ".join(candidates)))
        continue

    if int(hit.adm2_code) in taken:
        clash = cross[cross.adm2_code == hit.adm2_code].iloc[0]
        collided.append((key, hit.gaul_district, clash.icrisat_district))
        continue

    taken.add(int(hit.adm2_code))
    row = r.to_dict()
    row.update(tier="manual_verified", score=1.0, gaul_district=hit.gaul_district,
               adm2_code=hit.adm2_code, lon=hit.lon, lat=hit.lat,
               area_km2=hit.area_km2)
    added.append(row)
    print(f"  {r.state:16s} {r.icrisat_district:24s} -> {hit.gaul_district}")

print(f"\napplied  : {len(added)}")
print(f"collided : {len(collided)}")
print(f"missing  : {len(missing)}")

if collided:
    print("\n!! REJECTED - the GAUL polygon is already used by another district:")
    for key, g, other in collided:
        print(f"   {key[0]} | {key[1]} -> {g}  (already taken by {other})")

if missing:
    print("\n!! NOT FOUND in GAUL:")
    for key, note in missing:
        print(f"   {key[0]} | {key[1]:26s} ({note})")
    for key, _ in missing:
        st = STATE_TO_GAUL.get(key[0], key[0])
        names = sorted(gaul.loc[gaul.g_state_n == norm(st), "gaul_district"])
        print(f"\n   GAUL districts available in {st} ({len(names)}):")
        print("   " + ", ".join(names))
        break

# ============================================================== 3. MERGE ======
banner("STEP 3 | MERGE AND VERIFY")

final = pd.concat([cross, pd.DataFrame(added)], ignore_index=True) if added else cross

dupes = final[final.duplicated("adm2_code", keep=False) & final.adm2_code.notna()]
print(f"districts sharing a GAUL polygon : {len(dupes)}")
if len(dupes):
    print(dupes[["state", "icrisat_district", "gaul_district"]]
          .sort_values("gaul_district").to_string(index=False))

bad = final[(final.lon < 66) | (final.lon > 99) | (final.lat < 5) | (final.lat > 38)]
print(f"centroids outside India          : {len(bad)}")

total = len(cross) + len(open_)
print(f"\nmatched : {len(final)} of {total}  ({100 * len(final) / total:.1f}%)")
print("\nby tier:")
print(final.tier.value_counts().to_string())

# ============================================================= 4. EXPORT ======
banner("STEP 4 | EXPORT")
final = final.sort_values(["state", "icrisat_district"])
final.to_csv(F_CROSS, index=False)
print(f"crosswalk : {F_CROSS}  ({len(final)} rows)")

leftover = [k for k, _ in missing] + [k for k, _, _ in collided]
if leftover:
    pd.DataFrame(leftover, columns=["state", "icrisat_district"]).to_csv(
        DIR_TAB / "T08_still_unresolved.csv", index=False)
    print(f"unresolved: {DIR_TAB / 'T08_still_unresolved.csv'}  ({len(leftover)} rows)")
else:
    print("unresolved: none")

print("\ndistricts per state:")
print(final.groupby("state").size().sort_values(ascending=False).to_string())

banner("SCRIPT 08 COMPLETE")
if len(final) == total and not leftover:
    print("Every ICRISAT district now has a verified GAUL polygon.")
    print("The crosswalk is closed; environmental extraction can begin.")
else:
    print("Done.")
