# Handoff: CUDA / ROCm port (branch `claude/bold-maxwell-bqobdf`, draft PR #1)

Written when the work moved from a cloud session to a local Claude Code session. Delete this file
when the open items are done.

## Goal

Port the engine to CUDA and ROCm, with support for cards with 12-16 GB of memory. Test with the
compressed weights in `jakemannix/Inkling-2-Mini-Compressed-GGUF` (made by `jakemannix/inkling-compress`).

## State

- The port is complete in code. Read `docs/cuda_rocm_port.md` (design, options, limits, tests) and
  `docs/cuda_tuning.md` (where the time goes on a T4, where to tune).
- This branch contains `feat/m1-m4-and-compressed-models` (merged), so PR #1 against `main` shows
  both. Consider a different PR base.
- Real GPU: the `FF1024-Healed-imatrix-Q2_K` model runs correctly on a Tesla T4 (results in the Tests
  section of the port document).
- AMD: no real GPU run. The HIP path compiles with ROCm 7.2.4 clang (gfx1030, gfx1100, gfx1201) and
  passes the self-test against a mock runtime (`tools/mock_cuda`). No service at hand had an AMD GPU.

## Open items

1. **Read the two T4 jobs** (Hugging Face Jobs, account `jakemannix`, flavor `t4-small`, started
   2026-12-03 01:28 UTC, commit `234c587`):
   - `6b10c5a2219d723235d57b64`: Q2_K model. `tools/gpu_test.sh` with `MODEL=...Q2_K.gguf`,
     `REF=ref/haiku.ff1024-healed-q2k`, `VRAM='0 6'`; then the verify test with per-position output;
     then `bench --fast -n 128`; then the prefill profile with
     `INK_GPU_PROF=1 INK_KERNEL_FLAGS=-DINK_MATMUL_NOP`.
   - `6b10c5a7219d723235d57b69`: `Inkling-2-Mini-FF1024-ZS-imatrix-Q3_K.gguf` with `--vram 12` (bench
     and run); then the stock `Q4_K_M` model with `VRAM='0 12' tools/gpu_test.sh`.

   Read them with `hf jobs logs <id>` (or `hf jobs inspect <id>`). Put the numbers in the three
   places marked "Not measured yet" in `docs/cuda_tuning.md` and in the Tests section of
   `docs/cuda_rocm_port.md`, and update the status line in `README.md` ("CUDA and ROCm (Linux)").
2. **Verify test, emulator 31/32 against T4 32/32.** `docs/handoff/verify_q2k_emu.log` is the
   emulator output per position (`INK_VT=8`, `-n 32`, Q2_K model). Position 18 is the one mismatch:
   decode prefers token 6 (30.07), verify prefers token 13 (30.28). Compare with the per-position
   output of job `6b10c5a2...`. The expected cause is a near tie that the two paths decide
   differently; it is not confirmed.
3. **PR #1 body**: update it with the T4 results and the AMD statement.
4. **Tuning**: the ordered list is in `docs/cuda_tuning.md`, section "Where to work, in order".

## How to run a T4 job again

Image `nvidia/cuda:12.4.1-devel-ubuntu22.04`, flavor `t4-small`, command `/bin/bash -lc` with a
script that does this:

```sh
apt-get update && apt-get install -y curl git build-essential ca-certificates
curl -sSf https://sh.rustup.rs | sh -s -- -y && . $HOME/.cargo/env
git clone --depth 1 -b claude/bold-maxwell-bqobdf https://github.com/jakemannix/erisinky /work && cd /work
mkdir -p $HOME/.inkling/models
curl -L -o $HOME/.inkling/models/M.gguf \
  https://huggingface.co/jakemannix/Inkling-2-Mini-Compressed-GGUF/resolve/main/Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
MODEL=$HOME/.inkling/models/M.gguf REF=ref/haiku.ff1024-healed-q2k VRAM='0 6' tools/gpu_test.sh
```

The first start of a model geometry compiles the kernels for 170 s to 240 s; later starts load the
cache in about 1 s.

## Debug and measurement switches

`INK_GPU_DEBUG=1` (wait and check after each launch), `INK_GPU_PROF=1` (time per kernel),
`INK_KERNEL_FLAGS=...` (extra compiler flags, for example `-DINK_MATMUL_NOP`), `INK_REF_WRITE=path`
(`check-tokens` writes reference tokens for another model), `INK_BACKEND=cuda|hip|emu`.

## Local checks without a GPU

```sh
cargo test --features emu                                   # emulator: library and accumulator tests
cargo run --release -- dump-kernels -p kernels-out          # write the translated kernel sources
python3 tools/nvrtc_check.py kernels-out/*.cuda.cu          # NVRTC (pip install nvidia-cuda-nvrtc-cu12)
ROCM_PATH=/opt/rocm tools/hip_check.sh kernels-out/*.hip.cpp   # ROCm clang
```
