#!/bin/sh
set -eu
cd "$(dirname "$0")"
python3 -B check.py first.txt repeat.txt
