#!/usr/bin/env bash
# CineSync — BREAK -> OBSERVE -> RECOVER -> VERIFY
#
# Fault-injection demo, modelled on the SCx61 Lab 5 challenge
# ("kill a node mid-run and watch the framework recover"), adapted to
# CineSync's Spark Standalone cluster:
#
#   1. Scale the cluster to 4 spark-workers.
#   2. Start ALS training on MovieLens 1M (same settings as the benchmark:
#      rank=10, regParam=0.1, maxIter=5, seed=42, partitions=8).
#   3. BREAK: kill one worker container mid-training.
#   4. OBSERVE: Spark detects the lost executor and retries its tasks
#      on the surviving workers (lineage-based recomputation).
#   5. RECOVER: restart the killed worker and wait until 4 are ALIVE again.
#   6. VERIFY: the job still completes and RMSE matches the recorded
#      benchmark value 0.889161 (tolerance 1e-4).
#
# Usage (from the repository root, cluster already built):
#   bash scripts/fault_injection_demo.sh
#   BREAK_AFTER=20 bash scripts/fault_injection_demo.sh   # kill after 20 s
#   BREAK_MODE=stop bash scripts/fault_injection_demo.sh  # graceful stop
#
# Expected runtime: roughly 1-2 minutes on a single host.

set -uo pipefail

WORKERS="${WORKERS:-4}"
BREAK_AFTER="${BREAK_AFTER:-15}"
BREAK_MODE="${BREAK_MODE:-kill}"
DATA_PATH="${DATA_PATH:-data/ml-1m/ratings.dat}"
EXPECTED_RMSE="0.889161"
LOG_FILE="docs/fault_injection_run.log"
JSON_TMP="/tmp/cinesync_fault.json"
KILLED_CONTAINER=""

alive_workers() {
  docker exec cinesync-spark-master python3 -c \
    "import urllib.request, json; d=json.loads(urllib.request.urlopen('http://localhost:8080/json/').read()); print(len([w for w in d.get('workers', []) if w.get('state')=='ALIVE']))" \
    2>/dev/null || echo 0
}

active_apps() {
  docker exec cinesync-spark-master python3 -c \
    "import urllib.request, json; d=json.loads(urllib.request.urlopen('http://localhost:8080/json/').read()); print(len(d.get('activeapps', [])))" \
    2>/dev/null || echo -1
}

wait_for_workers() {
  local target="$1"
  for _ in $(seq 1 45); do
    local alive
    alive="$(alive_workers)"
    if [ "$alive" -eq "$target" ]; then
      echo "Alive workers: $alive"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: expected $target alive workers, saw $(alive_workers)" >&2
  return 1
}

recover_worker() {
  if [ -n "$KILLED_CONTAINER" ]; then
    echo "== RECOVER: restarting killed worker container =="
    docker start "$KILLED_CONTAINER" >/dev/null 2>&1 || \
      docker compose up -d --scale spark-worker="$WORKERS" >/dev/null
    wait_for_workers "$WORKERS" || true
    KILLED_CONTAINER=""
  fi
}
trap recover_worker EXIT

echo "== SETUP: scaling cluster to $WORKERS spark-worker(s) =="
docker compose up -d --scale spark-worker="$WORKERS" >/dev/null
wait_for_workers "$WORKERS" || exit 1

if [ "$(active_apps)" -ne 0 ]; then
  echo "ERROR: another Spark application is still active; wait for it to finish first." >&2
  exit 1
fi

echo "== RUN: ALS on MovieLens 1M (rank=10, reg=0.1, maxIter=5, seed=42, partitions=8) =="
echo "   Full driver log -> $LOG_FILE"
START_TS=$(date +%s)
docker exec cinesync-spark-master spark-submit \
  --master spark://spark-master:7077 \
  src/distributed/als_spark.py \
  --data "$DATA_PATH" \
  --rank 10 --reg 0.1 --max-iter 5 --seed 42 --partitions 8 \
  --json-out "$JSON_TMP" > "$LOG_FILE" 2>&1 &
JOB_PID=$!

sleep "$BREAK_AFTER"

echo "== BREAK: killing one spark-worker container mid-training =="
KILLED_CONTAINER="$(docker compose ps -q spark-worker | tail -n 1)"
if [ -z "$KILLED_CONTAINER" ]; then
  echo "ERROR: could not find a spark-worker container to kill." >&2
  wait "$JOB_PID"
  exit 1
fi
echo "   Victim container: $KILLED_CONTAINER (mode: $BREAK_MODE)"
if [ "$BREAK_MODE" = "stop" ]; then
  docker stop "$KILLED_CONTAINER" >/dev/null
else
  docker kill "$KILLED_CONTAINER" >/dev/null
fi
echo "   Worker is down. Watch Spark retry its tasks on the survivors..."

wait "$JOB_PID"
JOB_STATUS=$?
END_TS=$(date +%s)
ELAPSED=$((END_TS - START_TS))

echo
echo "== OBSERVE: recovery evidence in the driver log =="
grep -iE "lost executor|executor.*lost|task.*failed|retry|resubmit|stage.*failed" "$LOG_FILE" | head -n 10 \
  || echo "   (no explicit retry lines matched; check $LOG_FILE and the Spark UI)"

recover_worker
trap - EXIT

echo
echo "== VERIFY =="
if [ "$JOB_STATUS" -ne 0 ]; then
  echo "FAIL: ALS job exited with status $JOB_STATUS after the worker kill."
  echo "      See $LOG_FILE for the driver error."
  exit 1
fi

RMSE="$(docker exec cinesync-spark-master python3 -c \
  "import json; print(json.load(open('$JSON_TMP'))['rmse'])" 2>/dev/null || echo "")"
echo "Job completed in ${ELAPSED}s despite losing 1 of $WORKERS workers."
echo "RMSE after fault: $RMSE   (recorded benchmark RMSE: $EXPECTED_RMSE)"

python3 - "$RMSE" "$EXPECTED_RMSE" <<'PY'
import sys
try:
    rmse, expected = float(sys.argv[1]), float(sys.argv[2])
except (ValueError, IndexError):
    print("FAIL: could not read RMSE from the job output.")
    sys.exit(1)
if abs(rmse - expected) <= 1e-4:
    print("PASS: Spark recovered from the worker failure and RMSE is unchanged.")
else:
    print(f"CHECK: RMSE differs from the benchmark by {abs(rmse-expected):.6f}; "
          "investigate before presenting this as a clean recovery.")
    sys.exit(1)
PY
