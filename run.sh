#!/bin/bash
export LC_ALL=C
export CUDA_MODULE_LOADING=EAGER

CPU=$(grep "model name" /proc/cpuinfo | head -1 | cut -d: -f2 | xargs)
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
RESULTS="results/results.csv"

mkdir -p build output results input
g++ -O2 -std=c++17 -o build/main_seq src/main_seq.cpp
nvcc -O2 -arch=native -o build/main src/main.cu

echo "name,matrix,bands,avg_compute_ms,speedup,gpu,cpu" > $RESULTS

run() {
    PROGRAM=$1
    NAME=$2
    BANDS=$3
    OUTPUT=output/output_$NAME.txt

    echo ""
    echo "n=$N m=$M k=$K: $NAME bands=$BANDS"

    VALUES=""
    for i in $(seq 1 10); do
        result=$($PROGRAM $INPUT $OUTPUT $BANDS)

        if [ "$NAME" != "seq" ] && ! cmp -s $OUTPUT output/output_seq.txt; then
            echo "run $i: $OUTPUT differs from output/output_seq.txt"
            exit 1
        fi

        echo "run $i: $result ms"
        VALUES="$VALUES $result"
    done

    AVG=$(echo $VALUES | awk '{ for (i = 1; i <= NF; i++) s += $i; printf("%.4f", s / NF) }')

    if [ "$NAME" == "seq" ]; then
        SEQ_AVG=$AVG
        SPEEDUP=""
    else
        SPEEDUP=$(awk -v s=$SEQ_AVG -v a=$AVG 'BEGIN { printf("%.2f", s / a) }')
    fi

    echo "$NAME,\"n=$N, m=$M, k=$K\",$BANDS,$AVG,$SPEEDUP,$GPU,$CPU" >> $RESULTS
}

for case in "10 10 3" "100 100 3" "1000 1000 3" "10000 10000 3"; do
    read -r N M K <<< "$case"

    INPUT="input/input_${N}_${M}_${K}.txt"
    [ -f "$INPUT" ] || ./generate.sh $N $M $K

    run build/main_seq seq

    for bands in 16 64 256; do
        run build/main cuda $bands
    done

    echo "" >> $RESULTS
done
