#!/usr/bin/env bash
# =============================================================================================
#
# FMNIST class indices:
#   0 T-shirt/top  1 Trouser  2 Pullover  3 Dress  4 Coat  5 Sandal  6 Shirt  7 Sneaker  8 Bag
#   9 Ankle boot.   The order inside a pair is kept ("7,0": class a = Sneaker).
#
# Stages ($STAGES, in this order), with the part of Section 8 of the paper each one produces:
#   data     prepare_data.py                         -> $DATA
#   train    train_score.py (only if $CKPT is missing) -> $CKPT
#   pairs    run_pair_tests.py, both backends: first fold of each pair, Tests 1-3 (Table 1)
#                                                    -> results/pairs_{empirical,learned}
#   compare  compare_learned.py: t* empirical vs learned (Table 2) -> results/compare_learned.md
#   dt       delta_t.py, both backends: FS ratios (Tables 3, 4; Figures 7, 8)
#                                                    -> results/delta_t_{empirical,learned}
#   eig      fold_eigenvalues.py: eigenvalues at the fold (Figure 3) -> results/fold_eigenvalues
#   remote   run_remote_tests.py, both backends: remote masses (Table 5), every other class alone
#            and all of them together (REMOTES=others-both)
#                                                    -> results/remote_{empirical,learned}
#   report   make_report.py, summarize_all_pairs.py (Tests 1-4 tables) -> results/report, results/summary_*
#   fold1    first fold of $TREE_PAIR (Shirt / Ankle boot):
#            generate_paths.py      paths vs t and posterior (Figure 4)  -> results/paths_empirical
#            paths_projection.py    2-d projection and final images (Figure 5) -> results/projection_empirical
#            bifurcation_diagram.py bifurcation diagram, top eigenvalue (Figure 6) -> results/bifurcation_fold1
#            posterior_branches.py  gamma along the original / new branch (gamma values of Figure 6)
#                                                    -> results/posterior_branches
#   scan     scan_folds.py on $TREE_PAIR: speciation tree (later folds) -> results/scan_empirical
#   sub      Shirt subspeciation, fold $SUB_EVENT of the scan (Figure 9):
#            paths_projection_events.py (left), bifurcation_diagram.py (right)
#                                                    -> results/projection_events_shirt, results/bifurcation_empirical
# Every failure is logged and listed at the end (exit code 1 if any).
# =============================================================================================
set -u
cd "$(dirname "$0")"

DIM=${DIM:-30}
DEVICE=${DEVICE:-cuda}
DATA=${DATA:-data/fmnist_pca${DIM}.pt}
CKPT=${CKPT:-ckpt/score_pca${DIM}.pt}
# the 15 pairs of Table 1 (Tables 2-5 use subsets of them)
PAIRS=${PAIRS:-"0,6;1,0;1,7;2,0;2,1;2,4;2,6;2,7;4,6;4,8;5,7;6,8;6,9;7,0;7,9"}
TREE_PAIR=${TREE_PAIR:-6,9}
SUB_EVENT=${SUB_EVENT:-3}                           # scan event of the Shirt subspeciation (t* = 0.985)
REMOTES=${REMOTES:-others-both}
STAGES=${STAGES:-"data train pairs compare dt eig remote report fold1 scan sub"}
BACKENDS=${BACKENDS:-"empirical learned"}           # backends of the stages pairs, dt, remote, report
SKIP_EXISTING=${SKIP_EXISTING:-1}
# training (run_learned.sh defaults)
STEPS=${STEPS:-150000}; BATCH=${BATCH:-2048}; WIDTH=${WIDTH:-512}; DEPTH=${DEPTH:-6}

LOGS=results/logs_paper
mkdir -p "$LOGS"
FAILURES=()
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOGS/run.log"; }
want() { [[ " $STAGES " == *" $1 "* ]]; }
pair_list() { tr ';' '\n' <<< "$1" | sed '/^\s*$/d'; }
# run <name> <log> <command...>: log output, record a failure on a nonzero exit
run() { local name=$1 lg=$2; shift 2; log "$name"; "$@" > "$LOGS/$lg" 2>&1 || { log "  FAILED, see $LOGS/$lg"; FAILURES+=("$name"); }; }
SKIP=(); [[ "$SKIP_EXISTING" == "1" ]] && SKIP=(--skip-existing)
EMP=(--backend empirical --data "$DATA" --device "$DEVICE")
LRN=(--backend learned --ckpt "$CKPT" --data "$DATA" --device "$DEVICE")

has_fold() {                                       # converged fold in $1/pair_$2_$3.json ?
  python - "$1/pair_$2_$3.json" <<'EOF'
import json, sys
try:
    r = json.load(open(sys.argv[1]))
    sys.exit(0 if r.get("found") and r.get("fold", {}).get("converged") else 1)
except Exception:
    sys.exit(1)
EOF
}

# ------------------------------------------------------------------------------ data, training
if want data && [[ ! -f "$DATA" ]]; then
  run "prepare_data" data.log python prepare_data.py --dim "$DIM" --out "$DATA"
fi
if want train && [[ ! -f "$CKPT" ]]; then
  run "train_score" train.log python train_score.py --data "$DATA" --out "$CKPT" --device "$DEVICE" \
      --steps "$STEPS" --batch "$BATCH" --width "$WIDTH" --depth "$DEPTH" --eval-pairs "$PAIRS"
fi

# ------------------------------------------------------------------------------ first folds
for B in $BACKENDS; do
  ARGS=("${EMP[@]}"); [[ $B == learned ]] && ARGS=("${LRN[@]}")
  if want pairs; then
    run "Tests 1-3 ($B)" "pairs_$B.log" python run_pair_tests.py "${ARGS[@]}" --pairs "$PAIRS" \
        --out "results/pairs_$B" ${SKIP[@]+"${SKIP[@]}"}
  fi
  if want dt; then
    run "delta t* ($B)" "delta_t_$B.log" python delta_t.py "${ARGS[@]}" --pairs "$PAIRS" \
        --fold-dir "results/pairs_$B" --out "results/delta_t_$B"
  fi
done
if want compare; then
  run "compare learned / empirical" compare.log python compare_learned.py --pairs "$PAIRS" \
      --empirical-dir results/pairs_empirical --learned-dir results/pairs_learned --out results/compare_learned.md
fi
if want eig; then
  run "fold eigenvalues" fold_eigenvalues.log python fold_eigenvalues.py --pairs "$PAIRS" \
      --empirical-dir results/pairs_empirical --learned-dir results/pairs_learned --out results/fold_eigenvalues
fi

# ------------------------------------------------------------------------------ remote masses
if want remote; then
  for B in $BACKENDS; do
    ARGS=("${EMP[@]}"); [[ $B == learned ]] && ARGS=("${LRN[@]}")
    for P in $(pair_list "$PAIRS"); do
      a=${P%,*}; b=${P#*,}
      if ! has_fold "results/pairs_$B" "$a" "$b"; then log "remote ($B): pair $P has no fold, skipped"; continue; fi
      log "remote masses ($B), pair $P"
      python run_remote_tests.py "${ARGS[@]}" --pair "$P" --remotes "$REMOTES" --out "results/remote_$B" \
          ${SKIP[@]+"${SKIP[@]}"} > "$LOGS/remote_${B}_${a}_${b}.log" 2>&1
      rc=$?
      case $rc in
        0|3) ;;                                     # 3 = no fold found: a result, not a failure
        4) log "  pair $P: no remote group left, skipped" ;;
        *) log "  FAILED (exit $rc), see $LOGS/remote_${B}_${a}_${b}.log"; FAILURES+=("remote $B $P") ;;
      esac
    done
  done
fi
if want report; then
  RP=(); RR=(); for B in $BACKENDS; do RP+=("results/pairs_$B"); RR+=("results/remote_$B"); done
  run "make_report" report.log python make_report.py --pairs "${RP[@]}" --remote "${RR[@]}" --out results/report
  for B in $BACKENDS; do
    run "summarize_all_pairs ($B)" "summary_$B.log" python summarize_all_pairs.py --pairs "results/pairs_$B" \
        --remote "results/remote_$B" --out "results/summary_$B"
  done
fi

# ------------------------------------------------------------------------------ first fold of TREE_PAIR (empirical)
TAG=${TREE_PAIR/,/_}
FOLD_JSON=results/pairs_empirical/pair_${TAG}.json
if want fold1; then
  run "paths vs t (Figure 4)" paths_fold1.log python generate_paths.py "${EMP[@]}" --pair "$TREE_PAIR" \
      --fold-json "$FOLD_JSON" --out results/paths_empirical
  run "2-d projection (Figure 5)" projection_fold1.log python paths_projection.py "${EMP[@]}" --pair "$TREE_PAIR" \
      --fold-json "$FOLD_JSON" --t-start 20 --out results/projection_empirical
  run "bifurcation diagram, fold 1 (Figure 6)" bifurcation_fold1.log python bifurcation_diagram.py "${EMP[@]}" \
      --pair "$TREE_PAIR" --fold-json "$FOLD_JSON" --out results/bifurcation_fold1
  run "posteriors, fold 1" posterior_1.log python posterior_branches.py "${EMP[@]}" --pair "$TREE_PAIR" \
      --fold-json "$FOLD_JSON" --out results/posterior_branches
fi

# ------------------------------------------------------------------------------ Shirt subspeciation (empirical)
SCAN_JSON=results/scan_empirical/scan_${TAG}.json
if want scan; then
  run "speciation tree" scan.log python scan_folds.py "${EMP[@]}" --pair "$TREE_PAIR" --out results/scan_empirical
fi
if want sub; then
  run "Shirt subspeciation paths (Figure 9 left)" paths_shirt.log python paths_projection_events.py "${EMP[@]}" \
      --pair "$TREE_PAIR" --scan-json "$SCAN_JSON" --events "$SUB_EVENT" --n-paths 500 --n-images 20 \
      --prefer-window --parent-a-neg --no-endpoints --fold-marker-only --only-selected --ydir prev-fold \
      --hide-other --xlim -3 3 --ylim -2 2 --pre-window 1.5 --out results/projection_events_shirt
  run "bifurcation diagram, Shirt subspeciation (Figure 9 right)" bifurcation.log python bifurcation_diagram.py \
      "${EMP[@]}" --pair "$TREE_PAIR" --scan-json "$SCAN_JSON" --event "$SUB_EVENT" --t-window 0.2 \
      --no-modes --no-normal-form --out results/bifurcation_empirical
fi

# ------------------------------------------------------------------------------ end
if (( ${#FAILURES[@]} )); then
  log "FAILURES (${#FAILURES[@]}):"; for f in "${FAILURES[@]}"; do log "  - $f"; done
  exit 1
fi
log "done"
