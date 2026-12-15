#!/bin/bash
export LC_ALL=C

if [ $# -ne 3 ]; then
    echo "usage: $0 <n> <m> <k>" >&2
    exit 1
fi

N=$1
M=$2
K=$3
mkdir -p input
OUT="input/input_${N}_${M}_${K}.txt"

awk -v n="$N" -v m="$M" -v k="$K" 'BEGIN {
    srand(42)
    print n, m
    for (i = 0; i < n; i++) {
        for (j = 0; j < m; j++)
            printf("%s%d", (j ? " " : ""), int(rand() * 256))
        print ""
    }
    print k
    for (i = 0; i < k; i++) {
        for (j = 0; j < k; j++)
            printf("%s%d", (j ? " " : ""), int(rand() * 5) - 2)
        print ""
    }
}' > "$OUT"
