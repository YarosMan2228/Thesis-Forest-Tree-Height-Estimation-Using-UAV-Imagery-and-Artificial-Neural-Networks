"""OFO plots for the external check of T2 (journal 451), from metadata only: no image is opened and no model is run.

Criteria, recorded before any prediction:
  - plot: >= 30 live trees with a measured height (height > 0), plot polygon inside a nadir RGB mission footprint;
  - mission: camera pitch 0 (nadir), nominal altitude 80-130 m AGL, front overlap >= 80 %, photogrammetry_03 products
    (cameras.xml, DTM) and the image archive present in the public bucket;
  - dates: |flight - field survey| <= 365 days (survey dates given as YYYYMMDD, YYYYMM or YYYY; a month or a year
    without a day is taken at its middle);
  - one mission per plot: the smallest date gap, then the lower altitude, then the lower mission id;
  - plot 0068 (EP2018) is the development plot and is not in the test list.
Output: <folder>/ofo_test_plots.csv (all qualifying plots) with licences and the chosen mission; the list of journal 451
is docs/ofo_test_plots_2026-09-29.csv.

    .venv/Scripts/python scripts/ofo/select_plots.py <folder with the catalogue gpkg files>
"""
import sys
import urllib.request
import warnings
from datetime import date

import geopandas as gpd
import pandas as pd

warnings.filterwarnings("ignore")
sp = sys.argv[1]  # folder with the three catalogue files of Zenodo record 22731179
BUCKET = "https://js2.jetstream-cloud.org:8001/ofo-public/drone/missions_03"
DEV_PLOT = "0068"


def parse_survey(v) -> date | None:
    if v is None or pd.isna(v):
        return None
    s = str(int(float(v)))
    try:
        if len(s) == 8:
            return date(int(s[:4]), int(s[4:6]), int(s[6:]))
        if len(s) == 6:
            return date(int(s[:4]), int(s[4:6]), 15)
        if len(s) == 4:
            return date(int(s), 7, 1)
    except ValueError:
        return None
    return None


def exists(url: str) -> bool:
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001 - any failure means "not available"
        return False


plots = gpd.read_file(f"{sp}/ofo_ground-reference_plots.gpkg")
trees = gpd.read_file(f"{sp}/ofo_ground-reference_trees.gpkg")
miss = gpd.read_file(f"{sp}/ofo_drone-missions_metadata.gpkg")
for c in ("camera_pitch_nominal", "altitude_agl_nominal", "overlap_front_nominal"):
    miss[c] = pd.to_numeric(miss[c], errors="coerce")
nadir = miss[(miss.camera_pitch_nominal == 0) & miss.geometry.notna() & (miss.modality.astype(str) == "rgb")
             & miss.altitude_agl_nominal.between(80, 130) & (miss.overlap_front_nominal >= 80)].copy()
h = pd.to_numeric(trees["height"], errors="coerce")
live = trees[(h > 0) & trees.live_dead.astype(str).str.upper().str.startswith("L")]
n_h = live.groupby("plot_id").size().rename("n_h")
plots = plots.merge(n_h, left_on="plot_id", right_index=True, how="left").fillna({"n_h": 0})
hp = plots[plots.n_h >= 30].to_crs(3310)
j = gpd.sjoin(hp, nadir.to_crs(3310)[["mission_id", "date", "earliest_date_derived", "altitude_agl_nominal", "overlap_front_nominal",
                                     "aircraft_model_name", "sensor_name", "license", "geometry"]].rename(columns={"license": "image_license"}),
              predicate="within", how="inner")
j["survey"] = j.survey_date.map(parse_survey)
j["flight"] = pd.to_datetime(j["date"].fillna(j.earliest_date_derived), errors="coerce").dt.date
j["gap_days"] = [abs((f - s).days) if (f is not None and s is not None and not pd.isna(f)) else None for f, s in zip(j.flight, j.survey)]
j = j[j.gap_days.notna() & (j.gap_days <= 365) & (j.plot_id != DEV_PLOT)].copy()
print("plot-mission combinations after the date rule:", len(j), "| plots:", j.plot_id.nunique())
avail = {}
for mid in sorted(j.mission_id.unique()):
    base = f"{BUCKET}/{mid}"
    avail[mid] = all(exists(u) for u in (f"{base}/photogrammetry_03/full/{mid}_cameras.xml",
                                         f"{base}/photogrammetry_03/full/{mid}_dtm-ptcloud.tif",
                                         f"{base}/images/{mid}_images.zip"))
j["products"] = j.mission_id.map(avail)
j = j[j.products].copy()
j = j.sort_values(["plot_id", "gap_days", "altitude_agl_nominal", "mission_id"]).drop_duplicates("plot_id")
cols = ["plot_id", "project_name", "license_short", "n_h", "plot_area_ha", "survey", "mission_id", "flight", "gap_days", "altitude_agl_nominal",
        "overlap_front_nominal", "aircraft_model_name", "sensor_name", "image_license"]
out = j.sort_values("n_h", ascending=False)[cols]
out.to_csv(f"{sp}/ofo_test_plots.csv", index=False)
print(out.to_string(index=False))
print("plots:", len(out), "| trees with height:", int(out.n_h.sum()))
