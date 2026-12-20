#!/usr/bin/env bash
# Download the three public PhysioNet gait databases (open access, ODC-By / PhysioNet licences).
set -euo pipefail
OUT=${1:-data}
B=https://physionet-open.s3.amazonaws.com
mkdir -p "$OUT"/gaitpdb "$OUT"/gaitndd "$OUT"/gaitmat
list() { curl -s "$B/?list-type=2&prefix=$1/&max-keys=1000" | grep -o '<Key>[^<]*</Key>' | sed 's/<[^>]*>//g'; }
list gaitpdb/1.0.0 | grep -E '\.txt$' | xargs -P 8 -I{} sh -c "curl -s -o $OUT/gaitpdb/\$(basename {}) $B/{}"
list gaitndd/1.0.0 | grep -E '\.(let|rit|ts|hea)$|subject-description' | xargs -P 8 -I{} sh -c "curl -s -o $OUT/gaitndd/\$(basename {}) $B/{}"
list gait-maturation-db/1.0.0 | grep -E 'data/[0-9]+-[0-9]+\.txt$|table\.csv$' | xargs -P 8 -I{} sh -c "curl -s -o $OUT/gaitmat/\$(basename {}) $B/{}"
echo "gaitpdb: $(ls $OUT/gaitpdb | wc -l) files, gaitndd: $(ls $OUT/gaitndd | wc -l), gaitmat: $(ls $OUT/gaitmat | wc -l)"
