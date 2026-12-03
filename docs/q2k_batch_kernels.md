# Batch kernels with the Q2_K model: what the emulator shows

Question (from the Tests section of `cuda_rocm_port.md` on `port/5-docs-tools`): on the Tesla T4 the
`FF1024-Healed-imatrix-Q2_K` model fails the prefill check at one position (20/21, position 50 gives
token 153247, decode gives token 30), and the verify path differs from decode by up to 2.59 per top-1
logit, against 0.18 for the stock model. Is that a defect in the Q2_K batch kernels, or rounding?

All runs below are in the CPU emulator (`--features emu`), which executes the same translated kernel
source as CUDA and ROCm. Models: `Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf` and the stock
`Inkling-2-Mini-Q4_K_M.gguf`.

## Results

**1. The emulator gives the same failure as the T4.** `INK_PF=40 check-tokens` with the Q2_K model:
20/21, position 50, token 153247 in place of token 30. So the cause is not the CUDA driver, the T4, the
expert pool, or the NVRTC compiler.

**2. Position 50 is a near tie in this model.** `check-tokens` now prints the best logit, the next one and
the margin.

| | Q2_K model | Stock model |
|---|---:|---:|
| Smallest margin over the 39 generated positions (decode) | 0.36 (position 50) | 2.59 |
| Second smallest margin | 0.46 (position 41) | 4.29 |
| Median margin | 21.9 | 24.1 |
| Largest change of a top-1 logit, decode against "prefill 40, then decode" | 1.04 | 0.30 |
| Parity after a prefill of 40 tokens | 20/21 | 21/21 |

At position 50 decode gives 43.60 for token 30 and 43.24 for token 153247. After the prefill the two
values are 43.16 and 43.39. A change of 0.3 to 0.4 per logit is enough to exchange them. The stock model
has no position where a change of that size matters.

**3. The batch paths differ from decode by the same relative amount for both models.** The new debug mode
(`INK_VDBG_STOP`, see below) runs the first N layer visits in decode and in a batch path and compares the
residual vector of the last token (relative L2 difference).

| Path, tokens | After 1 visit | After 12 | After 24 | After all 48 |
|---|---:|---:|---:|---:|
| Prefill, 1 token, Q2_K | 0.035% | 0.019% | 0.018% | 0.038% |
| Prefill, 1 token, stock | 0.023% | 0.016% | 0.019% | 0.035% |
| Prefill, 8 tokens, Q2_K | 0.025% | 0.067% | 0.038% | 0.080% |
| Prefill, 8 tokens, stock | 0.029% | 0.060% | 0.050% | 0.34% |
| Prefill, 40 tokens, Q2_K | 0.030% | 0.039% | 0.52% | 1.3% |
| Prefill, 40 tokens, stock | 0.028% | 0.041% | 0.12% | 1.1% |
| Verify, 8 tokens, Q2_K | 0.027% | 0.067% | 0.036% | 0.10% |
| Verify, 8 tokens, stock | 0.024% | 0.073% | 0.050% | 0.35% |

A defect in the Q2_K weight unpacking of the batch kernels would show as a larger difference for the Q2_K
model from the first visit on. It does not.

**4. The expert selection is the same.** For the Q2_K model with 40 tokens, decode and prefill select the
same 8 experts for the last token at visits 1 and 12 to 24. The step from 0.1% to 0.5% at visit 24 is
already in the attention output of that visit, before the experts run.

## Conclusion

The runs give no sign of a defect in the Q2_K batch kernels. The batch paths keep intermediate values in
16-bit floats and differ from decode by about 1% of the residual after 40 tokens, for both models. The Q2_K
model has two positions in this text where the best two tokens are less than 0.5 apart, so that difference
changes the argmax at one of them. The stock model has no such position.

The same reason explains the verify test in the emulator (31/32): at position 18, decode gives 30.07 for
token 6 and the verify path gives 30.28 for token 13.

## What these runs do not show

- The emulator and CUDA run the same translated source. An error of the translation that is common to both
  cannot show in a comparison of the two. Result 3 makes such an error unlikely, because it would have to
  change both models by the same amount. A run of `INK_PF=40 check-tokens` and `INK_VT=8
  check-verify-tokens` with the Q2_K model on Apple Silicon decides it: Metal must show the same spread.
- Why one logit changes about 3 times more for the Q2_K model (1.04 against 0.30) when the residual
  difference is the same size. The cause was not isolated.
- Why the step at visit 24 is in the attention output. A different result for an earlier token (its keys
  and values) is the first thing to check.

## Tie tolerance in the token check

`check-tokens` fails on any argmax difference by default. With a model that has near ties this reports a
failure that is not a defect. `INK_TIE_TOL=x` makes a position pass when the logit of the reference token
is within `x` of the best logit; such positions print as `TIE` and the summary counts them. `tools/gpu_test.sh`
passes the variable through.

In the emulator, `INK_TIE_TOL=0.5 INK_PF=40 check-tokens` with the Q2_K model gives 21/21 with one near tie
(position 50, 0.23 apart) and the same logit hash as the run without the tolerance. Use the tolerance for
the prefill check of a compressed model; keep the exact check for decode, which agrees 39/39.

## How to repeat

```sh
cargo build --release --features emu
M=~/.inkling/models/Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf
R=ref/haiku.ff1024-healed-q2k

# margins (result 2); about 8 minutes for decode, 4 minutes with the prefill, on 4 cores
./target/release/inkling check-tokens -m $M --ref $R
INK_PF=40 ./target/release/inkling check-tokens -m $M --ref $R

# decode against prefill after N layer visits, last of 40 tokens (results 3 and 4)
INK_VDBG_T=40 INK_VDBG_STOP=1,12,24,48 ./target/release/inkling check-verify-tokens -m $M --ref $R

# decode against the verify path, 8 tokens
INK_VDBG_PATH=verify INK_VDBG_T=8 INK_VDBG_STOP=1,12,24,48 ./target/release/inkling check-verify-tokens -m $M --ref $R
```

`INK_VDBG_STOP` is a list of visit counts (1 to 48). `INK_VDBG_T` is the number of tokens (default 1;
at most 8 for the verify path). The prefill and verify layer functions now honor the dev `stop` switch, as
the decode layer function does. The older `INK_VDBG=prefill` mode did not stop the prefill after layer 0,
so its "layer 0" values for the prefill came from the last layer.
