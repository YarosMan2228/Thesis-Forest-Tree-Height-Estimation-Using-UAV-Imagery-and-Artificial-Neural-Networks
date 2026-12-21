#!/usr/bin/env bash
# Journals 682, 685: training pairs rendered for a virtual low drone flight (35-55 m, steps of 4-12 m, pair steps 1 and 2)
# on the textures and CHM of the five NEON training sites and of the two tall sites TEAK and TALL, into NEW folders.
# Same crowns CSVs, tiles and split manifest as scripts/build_render.sh and scripts/queue_0930_tall.sh; every site with
# the same limit of 700 crowns per tile.  The camera positions come from treeheight.data.build.virtual_flight (defaults
# VIRTUAL_FLIGHT_DEFAULT), the real frames only supply the textures.  The five sites are built in parallel, then the two
# tall sites (journal 513: more builds at once fill the 6 GB of the GPU); rays are marched on the GPU.  The index is
# merged afterwards (scripts/merge_render_index.py).  Interrupted builds resume instance by instance.
#   bash scripts/build_lowalt.sh            (RENDER_DEVICE=cpu to render on the CPU)
set -u
cd "$(dirname "$0")/.."
P=${PYTHON:-.venv/Scripts/python}
DEV=${RENDER_DEVICE:-cuda}
OUT=${LOWALT_OUT:-data/neon_multi5_lowalt}
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PLAN=data/neon/label_stats/download_plan.json
MAN=data/neon/label_stats/split_manifest.csv
mkdir -p logs
echo "START ($DEV) $(date +%F_%H:%M:%S)" >> logs/build_lowalt.log
build() {
  s=$1
  yr=$($P -c "import json; print(json.load(open('$PLAN'))['$s']['year'])")
  $P -u -m treeheight build-dataset --config configs/multi_baseline.yaml --set data.pairs_per_tree=2 --render --render-device $DEV \
      --virtual-flight "{}" \
      --crowns data/neon/crowns/${s}_${yr}.csv --frames data/neon/frames/DP1.30010.001/$s --chm data/neon/frames/DP3.30015.001/$s \
      --out $OUT/$s --plan $PLAN --plan-sites $s --split-manifest $MAN --limit-per-tile 700 > logs/build_lowalt_$s.log 2>&1
  echo "SITE $s EXIT $? $(date +%F_%H:%M:%S)" >> logs/build_lowalt.log
}
for s in HARV BONA DEJU YELL RMNP; do build $s & done
wait
for s in TEAK TALL; do build $s & done
wait
echo "ALL DONE $(date +%F_%H:%M:%S)" >> logs/build_lowalt.log
