#!/usr/bin/env bash
# Fetch FB15k-237 (Microsoft Research) and the KG-BERT entity2text
# mapping, resolve Freebase MIDs to readable names, keep the leaf of
# each relation path, and emit triples.tsv in the format lattice_eval
# expects: head_name<TAB>relation_leaf<TAB>tail_name.
#
# Output: <script-dir>/fb15k-237/triples.tsv
# Re-running is safe: downloads are skipped when files already exist.
# Assumes GNU coreutils (mktemp --suffix, sed -i without backup arg).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="$SCRIPT_DIR/fb15k-237"
mkdir -p "$OUT_DIR"

FB15K_URL="https://download.microsoft.com/download/8/7/0/8700516A-AB3D-4850-B4BB-805C515AECE1/FB15K-237.2.zip"
ENTITY2TEXT_URL="https://raw.githubusercontent.com/yao8839836/kg-bert/master/data/FB15k-237/entity2text.txt"

if [ ! -f "$OUT_DIR/train.txt" ]; then
    tmp_zip="$(mktemp --suffix=.zip)"
    trap 'rm -f "$tmp_zip"' EXIT
    echo ">> Downloading FB15k-237 bundle from Microsoft Research..."
    curl -fL --progress-bar -o "$tmp_zip" "$FB15K_URL"
    echo ">> Extracting train / valid / test / README..."
    unzip -j -o "$tmp_zip" '*train.txt' '*valid.txt' '*test.txt' '*README.txt' \
        -d "$OUT_DIR" >/dev/null
fi

# The MSR bundle ships CRLF line endings, which leak a \r into the
# tail column of every row and break MID lookups.
sed -i 's/\r$//' "$OUT_DIR/train.txt" "$OUT_DIR/valid.txt" "$OUT_DIR/test.txt"

if [ ! -f "$OUT_DIR/entity2text.txt" ]; then
    echo ">> Downloading KG-BERT entity2text mapping..."
    curl -fL --progress-bar -o "$OUT_DIR/entity2text.txt" "$ENTITY2TEXT_URL"
fi

echo ">> Resolving MIDs and writing triples.tsv..."
awk -F'\t' '
    NR == FNR { name[$1] = $2; next }
    {
        h = name[$1]; t = name[$3]
        if (h == "" || t == "") next   # skip rows whose MIDs lack a name
        n = split($2, parts, "/")
        rel = parts[n]                 # leaf of the relation path
        print h "\t" rel "\t" t
    }
' "$OUT_DIR/entity2text.txt" \
  "$OUT_DIR/train.txt" "$OUT_DIR/valid.txt" "$OUT_DIR/test.txt" \
  > "$OUT_DIR/triples.tsv"

triples=$(wc -l  < "$OUT_DIR/triples.tsv")
entities=$(awk -F'\t' '{print $1; print $3}' "$OUT_DIR/triples.tsv" | sort -u | wc -l)
relations=$(awk -F'\t' '{print $2}'          "$OUT_DIR/triples.tsv" | sort -u | wc -l)

echo ">> Done. $triples triples, $entities entities, $relations relations."
echo "   Output: $OUT_DIR/triples.tsv"
