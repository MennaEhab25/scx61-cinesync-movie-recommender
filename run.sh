#!/usr/bin/env bash
set -euo pipefail

CMD="${1:-run}"
WORKERS="${WORKERS:-2}"

case "$CMD" in
  up)
    docker compose up -d --build --scale spark-worker="$WORKERS"
    ;;
  down)
    docker compose down
    ;;
  run)
    docker exec cinesync-spark-master python3 src/serial/als_serial.py --data data/sample/ratings.csv
    docker exec cinesync-spark-master spark-submit --master spark://spark-master:7077 src/distributed/als_spark.py --data data/sample/ratings.csv
    ;;
  test)
    docker exec cinesync-spark-master python3 tests/test_correctness.py
    ;;
  bench)
    bash benchmarks/run_benchmarks.sh
    ;;
  web)
    python3 web/server.py
    ;;
  fault)
    bash scripts/fault_injection_demo.sh
    ;;
  *)
    echo "Usage: $0 {up|down|run|test|bench|web|fault}"
    exit 1
    ;;
esac
