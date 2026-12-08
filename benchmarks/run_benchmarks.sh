#!/usr/bin/env bash
set -euo pipefail

DATA_PATH="${1:-data/ml-1m/ratings.dat}"
OUT_CSV="benchmarks/results.csv"
REPS=3
WORKER_COUNTS=(1 2 4 6)

if [ ! -f "$DATA_PATH" ]; then
  echo "Dataset not found at $DATA_PATH; downloading ml-1m..."
  docker exec cinesync-spark-master bash data/download.sh 1m
fi

echo "workers,run,elapsed_sec,rmse" > "$OUT_CSV"

for W in "${WORKER_COUNTS[@]}"; do
  echo "=== Scaling cluster to $W spark-worker(s) ==="
  docker compose up -d --scale spark-worker="$W" >/dev/null

  # Wait until Spark Master reports W alive workers
  for _ in $(seq 1 30); do
    ALIVE=$(docker exec cinesync-spark-master python3 -c \
      "import urllib.request, json; d=json.loads(urllib.request.urlopen('http://localhost:8080/json/').read()); print(len([w for w in d.get('workers', []) if w.get('state')=='ALIVE']))" 2>/dev/null || echo 0)
    if [ "$ALIVE" -eq "$W" ]; then
      break
    fi
    sleep 2
  done
  echo "Alive workers: $ALIVE"

  for R in $(seq 1 "$REPS"); do
    JSON_TMP="/tmp/bench_w${W}_r${R}.json"
    docker exec cinesync-spark-master spark-submit \
      --master spark://spark-master:7077 \
      src/distributed/als_spark.py \
      --data "$DATA_PATH" \
      --rank 10 --reg 0.1 --max-iter 5 --seed 42 --partitions $((W * 2)) \
      --json-out "$JSON_TMP" >/dev/null

    LINE=$(docker exec cinesync-spark-master python3 -c \
      "import json; d=json.load(open('$JSON_TMP')); print(f\"$W,$R,{d['elapsed_sec']},{d['rmse']}\")")
    echo "$LINE" | tee -a "$OUT_CSV"
  done
done

docker exec cinesync-spark-master python3 benchmarks/plot_speedup.py
echo "Benchmarks complete -> $OUT_CSV and docs/speedup.png"
