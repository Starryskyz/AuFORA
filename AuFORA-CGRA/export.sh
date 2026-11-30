#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
dest="${1:-$script_dir/../cocotb-sim/circuits}"
src="$script_dir/verilog/aufora-spec"

test -f "$script_dir/verilog/AuFORAWithAXI.v"
test -d "$dest"
cp "$script_dir/verilog/AuFORAWithAXI.v" "$dest/AuFORAWithAXI.v"
cp "$src/axilite_spec.json" "$dest/axilite_spec.json"
cp "$src/aufora_cgra_adg.json" "$dest/aufora_cgra_adg.json"
cp "$src/operations.json" "$dest/operations.json"
cp "$src/aufora_spec.json" "$dest/aufora_spec.json"
