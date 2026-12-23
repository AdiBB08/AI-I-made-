#!/usr/bin/env bash
# Einheitlicher Benchmark-Laeufer: ruft nur VORHANDENE EvoLang-Programme auf
# und schreibt die Metrik-Zeilen (TRAIN/EVAL/BENCH/PROCESS) in CSV-Dateien.
# Aufruf:  bash scripts/run_benchmarks.sh [programm.evo ...]
set -euo pipefail

EVOLANG_NATIVE="evolang_native"
OUT_DIR="benchmarks/results"
mkdir -p "$OUT_DIR"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
CSV="$OUT_DIR/run_$TIMESTAMP.csv"
echo "program,line_kind,data" > "$CSV"

run_program() {
    local evo="$1"
    local name
    name="$(basename "$evo" .evo)"
    echo "== $name =="
    # 'evolang run' kompiliert nach <name>.build und startet das Programm.
    dotnet run --project "$EVOLANG_NATIVE/EvoLang.Compiler" -- run "$evo" \
        | tee "$OUT_DIR/${name}_$TIMESTAMP.log" \
        | while IFS= read -r line; do
            case "$line" in
                TRAIN*|EVAL*|BENCH*|PROCESS*)
                    printf '%s,%s,%s\n' "$name" "${line%% *}" "\"$line\"" >> "$CSV"
                    echo "$line"
                    ;;
            esac
        done
}

if [ "$#" -gt 0 ]; then
    for evo in "$@"; do run_program "$evo"; done
else
    # Standard: vorhandene Benchmarks + das C#-Byte-Experiment
    run_program "$EVOLANG_NATIVE/benchmarks/tensor_kernels.evo"
    run_program "$EVOLANG_NATIVE/benchmarks/dense_relu.evo"
    if [ -f "$EVOLANG_NATIVE/examples/byte_cs.evo" ]; then
        run_program "$EVOLANG_NATIVE/examples/byte_cs.evo"
    fi
fi

echo "Ergebnisse: $CSV"
