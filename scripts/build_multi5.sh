#!/usr/bin/env bash
# Datasets for the 5-site plan (journal 98): per-site transfer sets for YELL / RMNP (one 300 m pair per crown), then the
# 5-site training set data/neon_multi5_bl (3 pairs per crown, 200-500 m).  Altitudes from frame footprints (registry B11).
set -u
cd "$(dirname "$0")/.."
P=.venv/Scripts/python
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
PLAN=data/neon/label_stats/download_plan.json
MAN=data/neon/label_stats/split_manifest.csv
ALT='{"HARV": 1000, "BONA": 1000, "DEJU": 906, "NIWO": 848, "YELL": 1125, "RMNP": 858}'
LOG=logs/build_multi5.log
echo "START $(date +%H:%M)" > "$LOG"
for s in YELL RMNP; do
  yr=$($P -c "import json; print(json.load(open('$PLAN'))['$s']['year'])")
  $P -u -m treeheight build-dataset --config configs/harv_dense.yaml --crowns data/neon/crowns/${s}_${yr}.csv \
     --frames data/neon/frames/DP1.30010.001/$s --chm data/neon/frames/DP3.30015.001/$s --out data/neon_$(echo $s | tr A-Z a-z) \
     --plan $PLAN --plan-sites $s --split-manifest $MAN --limit-per-tile 700 --altitude-by-site "$ALT" >> "$LOG" 2>&1
  echo "SITE $s DONE $(date +%H:%M)" >> "$LOG"
done
$P -u -m treeheight build-dataset --config configs/multi_baseline.yaml \
   --crowns data/neon/crowns/HARV_2019.csv data/neon/crowns/BONA_2019.csv data/neon/crowns/DEJU_2019.csv data/neon/crowns/YELL_2019.csv data/neon/crowns/RMNP_2018.csv \
   --frames data/neon/frames/DP1.30010.001/HARV data/neon/frames/DP1.30010.001/BONA data/neon/frames/DP1.30010.001/DEJU data/neon/frames/DP1.30010.001/YELL data/neon/frames/DP1.30010.001/RMNP \
   --chm data/neon/frames/DP3.30015.001/HARV data/neon/frames/DP3.30015.001/BONA data/neon/frames/DP3.30015.001/DEJU data/neon/frames/DP3.30015.001/YELL data/neon/frames/DP3.30015.001/RMNP \
   --out data/neon_multi5_bl --plan $PLAN --plan-sites HARV BONA DEJU YELL RMNP --split-manifest $MAN --limit-per-tile 700 --altitude-by-site "$ALT" >> "$LOG" 2>&1
echo "BUILD EXIT $? $(date +%H:%M)" >> "$LOG"
