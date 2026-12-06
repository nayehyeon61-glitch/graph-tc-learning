#!/usr/bin/env bash
# The + version of the tendency-core worlds and their Kalman graph (docs/tc_plus_1p5_32y.md): the worlds of
# docs/results_worlds_cpu.md trained on the 1.5 deg daily means of 1980-2011 (the data of physical_guide_flowmatching's
# 32-year run) on a GPU, joined by the Kalman graph and scored on 2017 like the study's own + / ++ models.
#
#   1. data     the study's daily files and constants in this repository's layout (scripts/link_pgcfm_data.py; links,
#               nothing is copied)
#   2. worlds   T  tendency core world (--net conv, the tendency core's residual CNN with the 96 physical terms)
#               T1 the same, seed 1                 N  without the physical terms (--no-gterms)
#               K8 trained on rollouts up to 8 days G  the graph core (--net graph, width 8)
#               SUBSTEPS Heun steps a day (4 at 1.5 deg, as the tendency core +); the statistics of the study's 32-year
#               run (--stats-from: one normalization for the worlds of both studies); a training that was cut off
#               resumes; a world whose core.pt exists is skipped. G keeps its recipe of the 4-year worlds (batch 2,
#               1500 iterations x years / 4) and checkpoints every layer too (--ckpt: a day of 4 substeps would keep
#               about 80 GB a sample at width 8)
#   3. kalman   every world alone, the blends and the covers of our worlds (scripts/kalman_plus.py: BLUE per lead x
#               V level x channel fitted on 2016; covers trained on 2012-2015 through the frozen worlds); with the
#               study's worlds in its folder (MIX=1) also the fine-tuned KAI with our worlds; one folder per set of
#               worlds ($OUT/kalman_T-T1-N-K8-G), so a world added later gets a Kalman graph of its own
#   4. compare  the gains over T split into information and amplitude; the study's ++ blend next to ours
#
#   PGCFM=/path/to/physical_guide_flowmatching bash scripts/run_tc_plus.sh
#   WORLDS="T T1 N K8" bash scripts/run_tc_plus.sh        # without the graph core (the slowest world); run again
#                                                         # with the default later: only G and its Kalman graph
#   TRAIN=0 bash scripts/run_tc_plus.sh                   # only step 3 and 4 (the worlds are trained)
#   KALMAN=0 bash scripts/run_tc_plus.sh                  # only the worlds
#   SMOKE=1 DEVICE=cpu bash scripts/run_tc_plus.sh        # the study's smoke data (24 days a year): does every step run?
#   DRYRUN=1 ...                                          # print the commands only
set -euo pipefail
cd "$(dirname "$0")/.."
SMOKE=${SMOKE:-0}
PGCFM=${PGCFM:-../physical_guide_flowmatching}
RUN=${RUN:-runs/kaiplus_1p5_daily_32y}       # the study's 32-year folder (relative to $PGCFM): stats, its worlds
SRC=${SRC:-$PGCFM/data/era5_1p5_daily}       # the study's data folder (kaiday, era5_data)
DATA=${DATA:-data/era5_1p5_daily}
OUT=${OUT:-runs/tc_plus_1p5_32y}
DEVICE=${DEVICE:-cuda}; THREADS=${THREADS:-8}
VAL_YEAR=${VAL_YEAR:-2016}; TEST_YEAR=${TEST_YEAR:-2017}
SUBSTEPS=${SUBSTEPS:-4}
BATCH=${BATCH:-8}
CKPT=${CKPT:---ckpt-day}                     # gradient checkpointing per day (1.5 deg, 8-day rollouts of K8)
WORLDS=${WORLDS:-"T T1 N K8 G"}
G_WIDTH=${G_WIDTH:-8}; G_BATCH=${G_BATCH:-2}; G_EXTRA=${G_EXTRA:-}
VAL_ICS=${VAL_ICS:-32}
TRAIN=${TRAIN:-1}; KALMAN=${KALMAN:-1}; MIX=${MIX:-1}
ITERS_GIVEN=${ITERS:+1}
ITERS=${ITERS:-3000}                         # the 4-year schedule; x years / 4 below (the study's time extension)
G_ITERS_GIVEN=${G_ITERS:+1}; G_ITERS=${G_ITERS:-1500}  # the graph core's (docs/results_worlds_cpu.md)
LEADS=${LEADS:-10}; IC_STRIDE=${IC_STRIDE:-3}; KBATCH=${KBATCH:-4}
COVER_ITERS=${COVER_ITERS:-600}; COVER_CURRICULUM=${COVER_CURRICULUM:-"2 3 4 5"}
COVER_YEARS=${COVER_YEARS:-"2012 2013 2014 2015"}
if [ "$SMOKE" = 1 ]; then
    RUN=runs/kaiplus_1p5_smoke; SRC=$PGCFM/data/era5_1p5_smoke; DATA=data/era5_1p5_smoke; OUT=${OUT_SMOKE:-runs/tc_plus_smoke}
    TRAIN_YEARS=${TRAIN_YEARS:-2015}; ITERS=2; ITERS_GIVEN=1; BATCH=1; THREADS=${THREADS_SMOKE:-4}; VAL_ICS=2
    G_WIDTH=2; G_BATCH=1; G_ITERS=2; G_ITERS_GIVEN=1; G_EXTRA="--layers 1"  # the graph core is slow on a CPU
    LEADS=4; IC_STRIDE=6; KBATCH=2; COVER_ITERS=2; COVER_CURRICULUM="1 2"
fi
if [ -z "${TRAIN_YEARS:-}" ]; then  # the training years of the study's KAI in $RUN (1980-2011)
    TRAIN_YEARS=$(python -c "import sys, torch; print(*torch.load(sys.argv[1], map_location='cpu', weights_only=False)['args']['train_years'])" "$PGCFM/$RUN/kai.pt" 2>/dev/null || seq -s ' ' 1980 2011)
fi
NY=$(echo $TRAIN_YEARS | wc -w)
if [ -z "$ITERS_GIVEN" ] && [ "$NY" -gt 4 ]; then ITERS=$(( ITERS * NY / 4 )); fi
if [ -z "$G_ITERS_GIVEN" ] && [ "$NY" -gt 4 ]; then G_ITERS=$(( G_ITERS * NY / 4 )); fi
STATS=""; [ -e "$PGCFM/$RUN/stats.npz" ] && STATS="--stats-from $PGCFM/$RUN/stats.npz"
mkdir -p "$OUT"
echo "[tc+] training years $(echo $TRAIN_YEARS | awk '{print $1 "-" $NF " (" NF ")"}'), $ITERS iterations a world" \
     "(G $G_ITERS), $SUBSTEPS substeps a day, out $OUT"
step() {  # step <name> <done file> <command...>: skipped when the done file exists, log to $OUT/<name>.log
    local name=$1 mark=$2; shift 2
    if [ -e "$mark" ]; then echo "[tc+] $name: done, skipped"; return; fi
    if [ "${DRYRUN:-0}" = 1 ]; then echo "[dry] $name: $(printf '%q ' "$@")"; return; fi
    echo "[tc+] $name: start $(date '+%m-%d %H:%M'), log $OUT/$name.log"
    "$@" >> "$OUT/$name.log" 2>&1 || { echo "[tc+] $name FAILED, see $OUT/$name.log"; tail -20 "$OUT/$name.log"; exit 1; }
    echo "[tc+] $name: end $(date '+%m-%d %H:%M')"
}

# 1. data
step data "$DATA/constants.npz" python scripts/link_pgcfm_data.py --src "$SRC" --out "$DATA"

# 2. the worlds
T="python scripts/train.py --data $DATA --train-years $TRAIN_YEARS --val-year $VAL_YEAR --iters $ITERS --batch $BATCH"
T="$T --substeps $SUBSTEPS $CKPT $STATS --val-ics $VAL_ICS --device $DEVICE --threads $THREADS --resume"
opts_of() {
    case "$1" in
        T)  echo "--net conv" ;;
        T1) echo "--net conv --seed 1" ;;
        N)  echo "--net conv --no-gterms" ;;
        K8) echo "--net conv --curriculum 1 2 4 8" ;;
        G)  echo "--net graph --width $G_WIDTH --batch $G_BATCH --iters $G_ITERS --ckpt $G_EXTRA" ;;  # last wins
        *)  echo "unknown world $1" >&2; exit 1 ;;
    esac
}
if [ "$TRAIN" = 1 ]; then
    for w in $WORLDS; do step "$w" "$OUT/$w/core.pt" $T $(opts_of "$w") --out "$OUT/$w"; done
fi
[ "$KALMAN" = 1 ] || exit 0

# 3. the Kalman graph of the worlds
SPECS=""; for w in $WORLDS; do SPECS="$SPECS $w=$OUT/$w/core.pt"; done
K=${KOUT:-$OUT/kalman_$(echo $WORLDS | tr ' ' '-')}
FOUR=$(echo $WORLDS | tr ' ' '\n' | grep -v '^G$' | paste -sd+)
BLENDS="$FOUR $FOUR+clim"; COVERS="$FOUR"
case " $WORLDS " in *" G "*) BLENDS="$BLENDS $FOUR+G $FOUR+G+clim"; COVERS="$COVERS $FOUR+G" ;; esac
A=core_plus_u64; B=${A}_s1
if [ "$MIX" = 1 ] && [ -e "$PGCFM/$RUN/kai_ro.pt" ]; then  # the study's fine-tuned KAI (and its cores) with ours
    SPECS="$SPECS kai_ro"; BLENDS="$BLENDS kai_ro+$FOUR+clim"; COVERS="$COVERS kai_ro+$FOUR"
    if [ -e "$PGCFM/$RUN/$A.pt" ] && [ -e "$PGCFM/$RUN/$B.pt" ]; then
        SPECS="$SPECS $A $B"; BLENDS="$BLENDS kai_ro+$A+$B+$FOUR+clim"
    fi
fi
step "$(basename "$K")" "$K/score.json" python scripts/kalman_plus.py --pgcfm "$PGCFM" --run "$RUN" --out "$K" \
    --worlds $SPECS --gtc-data "$DATA" --blends $BLENDS --covers $COVERS --fit-year "$VAL_YEAR" \
    --test-year "$TEST_YEAR" --leads "$LEADS" --ic-stride "$IC_STRIDE" --batch "$KBATCH" --cover-years $COVER_YEARS \
    --cover-iters "$COVER_ITERS" --curriculum $COVER_CURRICULUM --log-every $(( COVER_ITERS < 25 ? 1 : 25 )) \
    --device "$DEVICE" --threads "$THREADS"
[ "${DRYRUN:-0}" = 1 ] || sed -n '/^test /,$p' "$OUT/$(basename "$K").log"

# 4. the gains over T, and the study's ++ blend next to ours
S="$K/score.json"
DAYS="1 3 5 7 10"; [ "$LEADS" -ge 10 ] || DAYS=$(seq -s ' ' 1 "$LEADS")
ARMS=()
for w in $WORLDS; do ARMS+=("$w=$S:$w"); done
for b in $BLENDS; do ARMS+=("blend:$b=$S:blend:$b"); done
for c in $COVERS; do ARMS+=("cover:$c=$S:cover:$c"); done
if [ "${DRYRUN:-0}" = 1 ]; then echo "[dry] compare: scripts/compare_scores.py ${ARMS[*]}"; exit 0; fi
python scripts/compare_scores.py --stats "$K/stats.npz" "${ARMS[@]}" --days $DAYS > "$K/compare.log" 2>&1
python scripts/compare_plus.py "$S" --study "$PGCFM/$RUN/score_pp.json" --days $DAYS > "$K/compare_study.log" 2>&1
cat "$K/compare.log" "$K/compare_study.log"
