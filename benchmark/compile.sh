#!/usr/bin/env bash
set -euo pipefail

# Usage: bash benchmark/compile.sh [gemm]
BENCHMARK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$BENCHMARK_DIR/.." && pwd)"
name="${1:-gemm}"
case_dir="$BENCHMARK_DIR/$name"
export PATH="$ROOT/adora-compiler/build/bin:$PATH"
export GeneralOpNameFile="$ROOT/adora-compiler/lib/DFG/Documents/GeneralOpName.txt"
CGEIST="${CGEIST:-$ROOT/Polygeist/build/bin/cgeist}"

if [[ ! -f "$case_dir/$name.c" ]]; then
  echo "C source not found: $case_dir/$name.c" >&2
  exit 1
fi

"$CGEIST" "$case_dir/$name.c" -O2 -S \
  --raise-scf-to-affine --memref-fullrank \
  -o "$case_dir/$name.mlir"

python3 "$ROOT/adora-compiler/tools/adoracc/adoracc.py" \
  "$case_dir/$name.mlir" --work-dir "$case_dir" \
  -o "$case_dir/${name}_opt.mlir"

# Mapper writes <kernel-name>_map_result relative to its working directory.
cd "$case_dir"
cgra-mapper "${name}_opt.mlir" \
  --adg="$ROOT/AuFORA-CGRA/verilog/aufora-spec/aufora_cgra_adg.json" \
  --op-file="$ROOT/AuFORA-CGRA/verilog/aufora-spec/operations.json" \
  --output="${name}.py" --output-type=pytest \
  --obj-opt=true --max-iters=200 2>&1 | tee > "${name}_map.log"

# Some emitter errors are printed even when the mapper exits with status 0.
if grep -q 'error:' "${name}_map.log"; then
  echo "Mapper reported errors; see $case_dir/${name}_map.log" >&2
  exit 1
fi

grep "Mapped II:" "${name}_map.log" | while read -r line; do
    ii=$(echo "$line" | sed -E 's/.*Mapped II: ([0-9]+),.*/\1/')
    latency=$(echo "$line" | sed -E 's/.*Latency: ([0-9]+).*/\1/')
    echo "II=$ii, Latency=$latency"
done

# Kernel names come from C function names and may differ from the benchmark name.
for graph in adora-cc-ir/2_dfgs/*_CDFG.dot \
             *_map_result/before_map_*_CDFG.dot *_map_result/mapped_dfg.dot; do
  [[ -f "$graph" ]] || continue
  dot -Tpng "$graph" -o "${graph%.dot}.png"
done

echo "Generated: $case_dir/$name.py"
