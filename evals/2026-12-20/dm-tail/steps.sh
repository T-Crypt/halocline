#!/usr/bin/env bash
set -euo pipefail
[[ $# == 3 ]]
for binary in "$1" "$2" "$3"; do
    sha256sum "$binary"
    for mode in nvfp4 mixed kquant q2; do
        rc=0
        result=$("$binary" "$mode") || rc=$?
        printf '%s\n' "$result"
        if [[ $binary == "$3" ]]; then
            [[ $rc == 0 ]]
            expected="layout $mode: 452 cases, 0 failed, least headroom 0 B"
        else
            [[ $rc == 1 ]]
            expected="  FAIL tail layout=$mode kv_mode=0 overlap=1 control=1
  FAIL tail layout=$mode kv_mode=1 overlap=1 control=1
layout $mode: 452 cases, 2 failed, least headroom 0 B"
        fi
        [[ $result == "$expected" ]]
    done
done
