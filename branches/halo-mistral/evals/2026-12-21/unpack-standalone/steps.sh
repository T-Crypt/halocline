#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=${2:?base checkout}
pr=${3:?candidate checkout}
out=${4:?absolute scratch directory}
case $1 in
    build)
        mkdir "$out"
        python3 "$here/build_micro.py" "$base" "$out/control"
        python3 "$here/build_micro.py" "$pr" "$out/candidate"
        g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$pr/include" -I"$pr/tests/models/mistral5" \
            "$here/reference.cpp" -o "$out/score"
        ;;
    greedy)
        read_until() {
            local line
            while IFS= read -r line <&"$reply"; do
                printf '%s\n' "$line"
                case $line in
                    "$1 "*) return 0 ;;
                    'ERR '*) return 1 ;;
                esac
            done
            return 1
        }
        for tree in "$base" "$pr"; do
            coproc { "$tree/build/bin/halocline" --serve --model "${5:?Mistral pack}" --max-context 8192 --expert-cache 500 --spec 0; }
            pid=$COPROC_PID reply=${COPROC[0]} request=${COPROC[1]}
            read_until READY
            for test in conv struct prose; do
                printf 'GEN 300 temperature=0 %s\n' "$(cat "$base/data/bench/$test.ids")" >&"$request"
                read_until DONE
            done
            echo QUIT >&"$request"
            wait "$pid"
            sleep 4
        done
        ;;
    burst)
        for key in control0 candidate1 candidate2 control3; do
            "$out/${key%?}" "$out/$key.bin"
            sha256sum "$out/$key.bin"
            cmp "$out/control0.bin" "$out/$key.bin"
            sleep 4
        done
        ;;
    score)
        "$out/score" "$out/control0.bin"
        ;;
    *) exit 2 ;;
esac
