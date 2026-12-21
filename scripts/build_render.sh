#!/usr/bin/env bash
# Option (b), journal 395: rendered DTM-orthorectified pairs with true parallax (treeheight.data.render) for the five
# training sites and NIWO, into NEW folders.  Same configs and split manifest as scripts/build_multi5.sh / data/neon_niwo,
# but the selected trees match data/neon_multi5_bl only on RMNP (and NIWO; journal 457); per-frame flight heights from
# runs/b1_flight_height (journal 387).
# One process per site (2 threads each, rays marched on the GPU: 0.008 s per view against ~1 s on a busy CPU); the
# five-site index is merged afterwards (scripts/merge_render_index.py).  Interrupted builds resume instance by instance.
#   bash scripts/build_render.sh            (RENDER_DEVICE=cpu to render on the CPU)
set -u
cd "$(dirname "$0")/.."
P=${PYTHON:-.venv/Scripts/python}
DEV=${RENDER_DEVICE:-cuda}
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PLAN=data/neon/label_stats/download_plan.json
MAN=data/neon/label_stats/split_manifest.csv
ALT='{"HARV": 1017, "BONA": 1006, "DEJU": 1000, "YELL": 1029, "RMNP": 1114, "NIWO": 1022}'
mkdir -p logs
for s in HARV BONA DEJU YELL RMNP; do
  yr=$($P -c "import json; print(json.load(open('$PLAN'))['$s']['year'])")
  ( $P -u -m treeheight build-dataset --config configs/multi_baseline.yaml --render --render-device $DEV \
      --crowns data/neon/crowns/${s}_${yr}.csv --frames data/neon/frames/DP1.30010.001/$s --chm data/neon/frames/DP3.30015.001/$s \
      --out data/neon_multi5_render/$s --plan $PLAN --plan-sites $s --split-manifest $MAN --limit-per-tile 700 \
      --altitude-by-site "$ALT" --altitude-by-frame runs/b1_flight_height/frames_multi5_H.csv > logs/build_render_$s.log 2>&1
    echo "SITE $s EXIT $? $(date +%F_%H:%M:%S)" >> logs/build_render.log ) &
done
( $P -u -m treeheight build-dataset --config configs/harv_dense.yaml --render --render-device $DEV --crowns data/neon/crowns/NIWO_2019.csv \
    --frames data/neon/frames/DP1.30010.001/NIWO --chm data/neon/frames/DP3.30015.001/NIWO --out data/neon_niwo_render \
    --plan $PLAN --plan-sites NIWO --split-manifest $MAN --limit-per-tile 700 \
    --altitude-by-site "$ALT" --altitude-by-frame runs/b1_flight_height/frames_NIWO_H.csv > logs/build_render_NIWO.log 2>&1
  echo "SITE NIWO EXIT $? $(date +%F_%H:%M:%S)" >> logs/build_render.log ) &
wait
echo "ALL DONE $(date +%F_%H:%M:%S)" >> logs/build_render.log
