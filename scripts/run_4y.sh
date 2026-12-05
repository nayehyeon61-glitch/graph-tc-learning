#!/usr/bin/env bash
# The 4-year ERA5 5.625 deg experiment end to end: download, the graph core, the covers of two cores (possible
# worlds; the V of the worlds with low-resolution noise, Kalman graph of the noise, free cover) and the two
# controls, scores, graphs.
#   bash scripts/run_4y.sh                 # GPU defaults (width 32, batch 8, 3000 iterations)
#   DEVICE=cpu WIDTH=8 BATCH=2 ITERS=1500 EXTRA="--compile --ckpt" bash scripts/run_4y.sh
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-data/era5_5p625}
OUT=${OUT:-runs}
DEVICE=${DEVICE:-cuda}
WIDTH=${WIDTH:-32}
BATCH=${BATCH:-8}
ITERS=${ITERS:-3000}
EXTRA=${EXTRA:-}
ARMS=${ARMS:-"gtc gtc_vnet gtc_kalman gtc_cover gtc_prior gtc_nog"}
python scripts/download_era5.py --out "$DATA" --years 2012 2013 2014 2015 2016 2017
common="--data $DATA --device $DEVICE --width $WIDTH --batch $BATCH --iters $ITERS $EXTRA"
cores=()
for arm in $ARMS; do
  case $arm in
    gtc)       opts="" ;;
    gtc_cover) opts="--cores 2" ;;         # two cores = two possible worlds, their cover learned with them
    gtc_kalman) opts="--cores 2 --kalman" ;;  # the same with the cover from the Kalman graph of the noise
    gtc_vnet)  opts="--cores 2 --kalman --vnet 2 --noise 0.05" ;;  # the V of the worlds, noise as a low-resolution world
    gtc_prior) opts="--graph prior" ;;     # control: the physics prior edges only
    gtc_nog)   opts="--no-gterms" ;;       # control: the 96 term nodes without the physical terms
    *) echo "unknown arm $arm"; exit 1 ;;
  esac
  python scripts/train.py $common --out "$OUT/$arm" $opts
  python scripts/export_graph.py "$OUT/$arm/core.pt" > "$OUT/$arm/graph.txt"
  cores+=("$arm=$OUT/$arm/core.pt")
done
first=$(echo $ARMS | cut -d' ' -f1)
python scripts/evaluate.py --data "$DATA" --stats "$OUT/$first/stats.npz" --device "$DEVICE" \
  --cores "${cores[@]}" --out "$OUT/score_4y.json"
