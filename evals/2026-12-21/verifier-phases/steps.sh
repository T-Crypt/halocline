#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$work"
tar -xzf "$here/raw.tar.gz"
(
    python3 "$here/checkq.py"
) > replay.txt
diff -u "$here/comparison.txt" replay.txt
cat replay.txt
