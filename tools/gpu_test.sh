#!/usr/bin/env bash
# Test the CUDA / ROCm port on a real GPU. Run from the repository root.
#
#   tools/gpu_test.sh                 # device default budget
#   VRAM="15 12" tools/gpu_test.sh    # also with these --vram budgets (GiB), e.g. to act as a 12 GB card
#
# Steps: build, backend self-test (no model), parity with llama.cpp on the token files in ref/
# (decode and prefill), short benchmark. The model downloads on first use (16.3 GiB) to
# ~/.inkling/models or $INKLING_MODELS_DIR.
set -u
BIN=./target/release/inkling
fail=0
step() { echo; echo "=== $* ==="; }

step "build"
cargo build --release 2>&1 | tail -3 || exit 1

step "gpu-selftest"
$BIN gpu-selftest || fail=1

for v in ${VRAM:-0}; do
  opt=""; [ "$v" != "0" ] && opt="--vram $v"
  step "decode parity (ref/haiku, 61 tokens) $opt"
  $BIN check-tokens --ref ref/haiku $opt -q || fail=1
  step "prefill parity (40 tokens prefilled) $opt"
  INK_PF=40 $BIN check-tokens --ref ref/haiku $opt -q || fail=1
  step "long prompt parity (ref/long: 2,379 tokens prefilled, 24 decoded) $opt"
  INK_PF=2379 $BIN check-tokens --ref ref/long -c 4096 $opt -q || fail=1
  step "speculative verify path against decode (batches of 8) $opt"
  INK_VT=8 $BIN check-verify-tokens --ref ref/haiku -n 32 $opt -q || fail=1
  step "benchmark, exact path $opt"
  $BIN bench -f ref/long_prompt.txt -n 64 --slow $opt || fail=1
done

step "run, exact path"
$BIN run --slow --greedy -p "Write a haiku about the sea." -n 48 || fail=1

echo
[ $fail = 0 ] && echo "ALL STEPS PASSED" || echo "SOME STEPS FAILED"
exit $fail
