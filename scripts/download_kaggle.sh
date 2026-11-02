#!/usr/bin/env bash
# Download the real Kaggle datasets into data/raw/ (optional; the pipeline falls back to the
# seeded generator when these files are absent). Requires `pip install kaggle` and
# KAGGLE_USERNAME / KAGGLE_KEY in the environment, plus acceptance of the competition rules.
set -euo pipefail

RAW="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
mkdir -p "$RAW/rossmann" "$RAW/pharma"
rm -f "$RAW/SYNTHETIC"

kaggle competitions download -c rossmann-store-sales -p "$RAW/rossmann"
unzip -o "$RAW/rossmann/rossmann-store-sales.zip" -d "$RAW/rossmann"

kaggle datasets download -d milanzdravkovic/pharma-sales-data -p "$RAW/pharma"
unzip -o "$RAW/pharma/pharma-sales-data.zip" -d "$RAW/pharma"

echo "Raw data ready in $RAW. Run 'make pipeline'."
