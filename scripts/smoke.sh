#!/usr/bin/env bash
set -euo pipefail

BIN="$(mktemp -d)/vramknit"
trap 'rm -rf "$(dirname "$BIN")"' EXIT

go build -o "$BIN" ./cmd/vramknit

echo "=== 1. Version & Presets ==="
"$BIN" version
"$BIN" list

echo "=== 2. Offline Multi-GPU Demo ==="
"$BIN" demo

echo "=== 3. JSON Output ==="
"$BIN" plan --model qwen2.5-32b --quant Q4_K_M --kv-quant Q8_0 --ctx 16384 --gpu rtx-4090 --format json | grep -q '"FULL_GPU"'

echo "VRAMKNIT_SMOKE_PASS"
