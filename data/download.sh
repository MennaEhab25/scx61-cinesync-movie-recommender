#!/usr/bin/env bash
set -euo pipefail

SIZE="${1:-1m}"
DATA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "$SIZE" = "1m" ]; then
  URL="https://files.grouplens.org/datasets/movielens/ml-1m.zip"
  ZIP_PATH="$DATA_DIR/ml-1m.zip"
  OUT_DIR="$DATA_DIR/ml-1m"
elif [ "$SIZE" = "25m" ]; then
  URL="https://files.grouplens.org/datasets/movielens/ml-25m.zip"
  ZIP_PATH="$DATA_DIR/ml-25m.zip"
  OUT_DIR="$DATA_DIR/ml-25m"
else
  echo "Usage: $0 [1m|25m]"
  exit 1
fi

if [ -d "$OUT_DIR" ]; then
  echo "Dataset already exists at $OUT_DIR"
  exit 0
fi

echo "Downloading MovieLens $SIZE from $URL ..."
curl -L -o "$ZIP_PATH" "$URL"
echo "Extracting to $DATA_DIR ..."
unzip -q "$ZIP_PATH" -d "$DATA_DIR"
rm -f "$ZIP_PATH"
echo "Done: $OUT_DIR"
