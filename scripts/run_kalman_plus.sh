#!/usr/bin/env bash
# The Kalman graph + (scripts/kalman_plus.py): the possible worlds of the 1.5 deg, 32-year tendency core study
# (physical_guide_flowmatching, runs/kaiplus_1p5_daily_32y: KAI, the rollout fine-tuned KAI, the two multi-scale
# tendency cores core_plus_u64 of seed 0 and 1) and the climatological world, joined by the Kalman graph on a GPU.
# Nothing of the worlds is trained again; the blends and the covers are fitted on 2016 and scored on 2017.
#
#   1. kalman_plus  every world alone; the blends (free worlds, BLUE per lead x V level x channel); the covers
#                   (the worlds coupled every day; the filter trained on COVER_YEARS through the frozen worlds)
#   2. compare      the gains split into information and amplitude (scripts/compare_scores.py), and the study's own
#                   blend and loop next to ours with paired cells (scripts/compare_plus.py, the study's score_pp.json)
#
#   bash scripts/run_kalman_plus.sh                         # PGCFM=../physical_guide_flowmatching, on cuda
#   PGCFM=/path/to/physical_guide_flowmatching OUT=runs/kalman_plus_32y bash scripts/run_kalman_plus.sh
#   COVERS= bash scripts/run_kalman_plus.sh                 # the blends only (no coupled runs)
#   VNET=4 ...                                              # one more level (wavenumbers up to 5 at the bottom)
#   SMOKE=1 DEVICE=cpu bash scripts/run_kalman_plus.sh      # on the study's smoke folders: does every step run?
#   DRYRUN=1 ...                                            # print the commands only
#
# The smoke folders come from the study's own smoke runs (CPU, a few minutes; 24 days a year from WeatherBench2):
#   cd $PGCFM && SMOKE=1 CORE=0 DEVICE=cpu bash scripts/run_kai_plus.sh
#   cd $PGCFM && SMOKE=1 PLUS=0 ARCH=u64 SCORE=0 GAP=0 DEVICE=cpu OUT=runs/kaiplus_1p5_smoke \
#                DATA=data/era5_1p5_smoke bash scripts/run_kai_plusplus.sh
set -euo pipefail
cd "$(dirname "$0")/.."
SMOKE=${SMOKE:-0}
PGCFM=${PGCFM:-../physical_guide_flowmatching}
RUN=${RUN:-runs/kaiplus_1p5_daily_32y}     # relative to $PGCFM
OUT=${OUT:-runs/kalman_plus_1p5_32y}
DATA=${DATA:-}                             # empty: the data the worlds were trained on (their checkpoints say)
DEVICE=${DEVICE:-cuda}
THREADS=${THREADS:-8}
BATCH=${BATCH:-4}                          # ICs per forward pass (all worlds at once: about 2 GB a world at 1.5 deg)
VNET=${VNET:-3}                            # 121 rows: wavenumbers above 40 / 21-40 / 11-20 / up to 10
COVER_YEARS=${COVER_YEARS:-"2012 2013 2014 2015"}   # after the worlds' 1980-2011; missing ones are left out
COVER_ITERS=${COVER_ITERS:-600}
CURRICULUM=${CURRICULUM:-"2 3 4 5"}       # rollout days of the cover's training (gradient through 4 worlds: about
                                          # 7 GB per rollout day at 1.5 deg with checkpointing, batch 1)
LEADS=${LEADS:-10}; IC_STRIDE=${IC_STRIDE:-3}
FIT_YEAR=${FIT_YEAR:-2016}; TEST_YEAR=${TEST_YEAR:-2017}
A=core_plus_u64; B=${A}_s1
WORLDS=${WORLDS:-"kai kai_ro $A $B"}
BLENDS=${BLENDS-"kai+$A+$B kai_ro+$A+$B kai+kai_ro+$A+$B kai+kai_ro+$A+$B+clim"}
COVERS=${COVERS-"kai_ro+$A+$B kai+kai_ro+$A+$B"}
STUDY=${STUDY:-score_pp}                   # the study's score of these worlds in $RUN: <STUDY>.json, <STUDY>_raw.npz
if [ "$SMOKE" = 1 ]; then
    RUN=runs/kaiplus_1p5_smoke; OUT=${OUT_SMOKE:-runs/kalman_plus_smoke}; LEADS=4; IC_STRIDE=6; BATCH=2
    COVER_ITERS=4; CURRICULUM="1 2"; THREADS=${THREADS_SMOKE:-4}
fi
for w in $WORLDS; do
    [ -e "$PGCFM/$RUN/$w.pt" ] || [ "${DRYRUN:-0}" = 1 ] || {
        echo "[kalman+] no $PGCFM/$RUN/$w.pt: the worlds are trained by the study (see the head of this script)"; exit 1; }
done
mkdir -p "$OUT"
run() {  # run <name> <command...>: log to $OUT/<name>.log
    local name=$1; shift
    if [ "${DRYRUN:-0}" = 1 ]; then echo "[dry] $name: $(printf '%q ' "$@")"; return; fi
    echo "[kalman+] $name: start $(date '+%m-%d %H:%M'), log $OUT/$name.log"
    "$@" > "$OUT/$name.log" 2>&1 || { echo "[kalman+] $name FAILED, see $OUT/$name.log"; tail -20 "$OUT/$name.log"; exit 1; }
    echo "[kalman+] $name: done $(date '+%m-%d %H:%M')"
}
run kalman_plus python scripts/kalman_plus.py --pgcfm "$PGCFM" --run "$RUN" --out "$OUT" ${DATA:+--data "$DATA"} \
    --worlds $WORLDS --blends $BLENDS --covers $COVERS --fit-year "$FIT_YEAR" --test-year "$TEST_YEAR" \
    --leads "$LEADS" --ic-stride "$IC_STRIDE" --vnet "$VNET" --cover-years $COVER_YEARS --cover-iters "$COVER_ITERS" \
    --curriculum $CURRICULUM --log-every $(( COVER_ITERS < 25 ? 1 : 25 )) \
    --batch "$BATCH" --device "$DEVICE" --threads "$THREADS"
[ "${DRYRUN:-0}" = 1 ] || sed -n '/^test /,$p' "$OUT/kalman_plus.log"

# 2. the gains in the study's terms: information or amplitude? Against the fine-tuned KAI and against KAI.
S="$OUT/score.json"
DAYS="1 3 5 7 10"; [ "$LEADS" -ge 10 ] || DAYS=$(seq -s ' ' 1 "$LEADS")
ARMS=("kai_ro=$S:kai_ro" "kai=$S:kai")
for b in $BLENDS; do ARMS+=("blend:$b=$S:blend:$b"); done
for c in $COVERS; do ARMS+=("cover:$c=$S:cover:$c"); done
run compare python scripts/compare_scores.py --stats "$OUT/stats.npz" "${ARMS[@]}" --days $DAYS
run compare_study python scripts/compare_plus.py "$S" --study "$PGCFM/$RUN/$STUDY.json" --days $DAYS
if [ "${DRYRUN:-0}" != 1 ]; then cat "$OUT/compare.log" "$OUT/compare_study.log"; fi
