#!/usr/bin/env bash
# OSS CAD Suite release used by the native CGRA synthesis tools.
set -euo pipefail
SIM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SUITE_ROOT="$SIM_ROOT/oss-cad-suite"
ARCHIVE_NAME=oss-cad-suite-linux-x64-20261002.tgz
ARCHIVE="$SIM_ROOT/build/downloads/$ARCHIVE_NAME"
URL="https://github.com/YosysHQ/oss-cad-suite-build/releases/download/2026-10-02/$ARCHIVE_NAME"
if [[ -x "$SUITE_ROOT/bin/yosys" ]]; then
    "$SUITE_ROOT/bin/yosys" -V
    echo "[yosys] existing installation: $SUITE_ROOT"
    exit 0
fi
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    echo '[yosys] this archive requires Linux x86_64; set YOSYS for another installation.' >&2
    exit 1
fi
mkdir -p "$SIM_ROOT/build/downloads"
if [[ ! -f "$ARCHIVE" ]] || ! tar -tf "$ARCHIVE" >/dev/null 2>&1; then
    curl --fail --location --retry 5 --retry-delay 3 --output "$ARCHIVE" "$URL"
fi
mkdir -p "$SUITE_ROOT"
tar -xf "$ARCHIVE" -C "$SUITE_ROOT" --strip-components=1
"$SUITE_ROOT/bin/yosys" -V
echo "[yosys] export PATH=\"$SUITE_ROOT/bin:\$PATH\""
