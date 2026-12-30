"""
================================================================================
SCRIPT 04 - PREPARE DISTRICT LIST FOR SPATIAL MATCHING
Project : Conditional value of satellite soil moisture for crop yield prediction

WHY THIS STEP EXISTS
Every environmental variable has to be aggregated to the SAME administrative
units as the yield data. That requires matching ICRISAT district names to a
boundary dataset (GAUL level 2 in Earth Engine). The names do not match
directly: ICRISAT carries historical aliases such as "Khandwa / East Nimar",
spelling variants, and state names that changed (Orissa / Odisha).

A silent mismatch here is the single most dangerous error in the whole project:
it would attach one district's rainfall to another district's yield, and no
downstream diagnostic would catch it. So the names are normalised, aliases are
split out, and the output is written for review BEFORE any climate data is
touched.

Input   : data/processed/panel_v2.csv
Outputs : data/interim/district_list_for_matching.csv
          outputs/tables/T04_name_issues.csv
================================================================================
"""

from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "panel_v2.csv"
DIR_INT = ROOT / "data" / "interim"
DIR_TAB = ROOT / "outputs" / "tables"
for d in (DIR_INT, DIR_TAB):
    d.mkdir(parents=True, exist_ok=True)

# State names that differ between ICRISAT and GAUL / current usage.
STATE_ALIASES = {"Orissa": "Odisha", "Uttaranchal": "Uttarakhand",
                 "Pondicherry": "Puducherry"}


def banner(t):
    print("\n" + "=" * 84)
    print(t)
    print("=" * 84)


def normalise(name):
    """Lower-case, strip punctuation and collapse whitespace for matching."""
    s = str(name).lower().strip()
    s = re.sub(r"[^a-z0-9/ ]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


banner("STEP 1 | LOAD PANEL")
panel = pd.read_csv(PANEL)
units = (panel.groupby(["district_id", "state", "district"])
         .agg(crops=("crop", "nunique"), rows=("year", "size"),
              yr_min=("year", "min"), yr_max=("year", "max"))
         .reset_index())
print(f"unique district units : {len(units)}")
print(f"states                : {units.state.nunique()}")

banner("STEP 2 | NORMALISE NAMES AND SPLIT ALIASES")

units["state_std"] = units.state.replace(STATE_ALIASES)
units["has_alias"] = units.district.astype(str).str.contains("/")
units["name_primary"] = units.district.astype(str).str.split("/").str[0].str.strip()
units["name_alt"] = (units.district.astype(str).str.split("/").str[1]
                     .fillna("").str.strip())
units["match_key"] = units.state_std.map(normalise) + " | " + units.name_primary.map(normalise)
units["match_key_alt"] = units.apply(
    lambda r: normalise(r.state_std) + " | " + normalise(r.name_alt) if r.name_alt else "",
    axis=1)

n_alias = int(units.has_alias.sum())
print(f"units carrying an alias (name contains '/'): {n_alias}")
if n_alias:
    print("\nexamples:")
    print(units.loc[units.has_alias, ["state", "district", "name_primary", "name_alt"]]
          .head(12).to_string(index=False))

renamed = units[units.state != units.state_std]
if len(renamed):
    print(f"\nstate names standardised: "
          f"{sorted(set(zip(renamed.state, renamed.state_std)))}")

banner("STEP 3 | POTENTIAL PROBLEM CASES")

issues = []

dupes = units[units.duplicated("match_key", keep=False)].sort_values("match_key")
if len(dupes):
    print(f"!! {len(dupes)} units share a match key (same state + name):")
    print(dupes[["district_id", "state", "district", "match_key"]].to_string(index=False))
    for _, r in dupes.iterrows():
        issues.append({"issue": "duplicate_match_key", "district_id": r.district_id,
                       "detail": r.match_key})
else:
    print("no duplicate match keys")

short = units[units.name_primary.str.len() < 4]
if len(short):
    print(f"\n!! {len(short)} very short names (check for truncation):")
    print(short[["state", "district"]].to_string(index=False))
    for _, r in short.iterrows():
        issues.append({"issue": "short_name", "district_id": r.district_id,
                       "detail": r.district})

odd = units[units.district.astype(str).str.contains(r"[^A-Za-z0-9 /\.\-']", regex=True)]
if len(odd):
    print(f"\n!! {len(odd)} names contain unusual characters:")
    print(odd[["state", "district"]].to_string(index=False))
    for _, r in odd.iterrows():
        issues.append({"issue": "unusual_characters", "district_id": r.district_id,
                       "detail": r.district})

pd.DataFrame(issues).to_csv(DIR_TAB / "T04_name_issues.csv", index=False)

banner("STEP 4 | UNITS PER STATE")
per_state = (units.groupby("state_std")
             .agg(units=("district_id", "nunique"), with_alias=("has_alias", "sum"))
             .sort_values("units", ascending=False))
print(per_state.to_string())

banner("STEP 5 | EXPORT")
out = units[["district_id", "state", "state_std", "district", "name_primary",
             "name_alt", "has_alias", "match_key", "match_key_alt",
             "crops", "rows", "yr_min", "yr_max"]]
out_file = DIR_INT / "district_list_for_matching.csv"
out.to_csv(out_file, index=False)
print(f"written : {out_file}")
print(f"rows    : {len(out)}")
print("\nThese are the units that every climate, soil-moisture and vegetation")
print("variable must be aggregated to. Nothing is matched yet - the next step")
print("pairs this list against GAUL level-2 boundaries in Earth Engine.")

banner("SCRIPT 04 COMPLETE")
print("Done.")
