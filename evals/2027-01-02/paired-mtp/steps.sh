#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if (( $# == 0 )); then
    tmp=$(mktemp -d)
    trap 'rm -rf -- "$tmp"' EXIT
    python3 -m tarfile -e "$here/raw.tar.gz" "$tmp" --filter data
    for series in first second; do
        python3 -B "$here/results.py" "$tmp/$series" > "$tmp/$series.csv"
        cmp "$here/$series.csv" "$tmp/$series.csv"
    done
    echo 'Both ABBA tables match the native streams.'
    exit 0
fi
if (( $# != 5 )); then
    echo 'Usage: steps.sh [BASE NEW PACK PROFILE OUT]' >&2
    exit 2
fi
mkdir -- "$5"
for arm in A1 B1 B2 A2; do
    engine=$1
    if [[ $arm == B* ]]; then engine=$2; fi
    python3 -B "$here/pairs.py" "$engine" "$3" "$4" "$5/$arm"
done
python3 -B "$here/results.py" "$5"
