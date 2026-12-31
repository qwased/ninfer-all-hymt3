# HY-MT3-30B-A3B (HYV3)

HY-MT3 (`HYV3ForCausalLM`, `hy_v3`) is a 30B-parameter translation mixture-of-experts model.
NInfer runs it as its own model family (`src/models/hyv3`, `src/runtime/engine/hyv3_core`) over the
Qwen3.5 frontend, from llama.cpp's mixed IQ2 and APEX GGUFs.

> **Status (2026-12-26): local Windows validation; latest cumulative measurement.** The converter,
> artifact, D128 INT8-G64 paged KV, Engine, the vector-expert path and the compact vector expert
> kernels are implemented and verified on an RTX 5070 Ti 16 GB. The older throughput tables below
> remain from the 2026-12-15 build (branch `hymt3`, 120a, CUDA 13.3); the 2026-12-23 three-change
> comparison is a separate paired replay measurement. The APEX-I-Mini and APEX-I-Compact recipes
> below have measured load reports (both loaded and answered a short request); a 2026-12-27
> 24-request replay measured APEX-I-Compact throughput (see the APEX section), but no APEX
> translation-quality run exists, and their configs remain provisional operating points.

## What runs

- **The model.** 48 blocks of hidden width 2048. Each block attends with 32 query heads over 4
  key/value heads of width 128 (full attention, QK RMS norms, default RoPE with theta 11,158,840).
  Block 0 runs a dense SwiGLU MLP of width 6912. Blocks 1-47 route each token to 8 of 128 experts
  (SwiGLU, width 768) by sigmoid scores with a per-expert selection bias, normalized over the eight
  and multiplied by `router_scaling_factor = 2.826`, beside an always-active shared expert of width
  768. The output projection is untied over 120,832 rows (120,818 tokenizer entries and
  14 padding rows); the generation EOS is 120,025.
- **The weights stay the GGUF's blocks.** Every matrix keeps its ggml format, imported row for row
  without requantization. The converter accepts three artifact layouts: the validated IQ2
  conversion and the two APEX conversions, APEX-I-Mini and APEX-I-Compact. All three carry the same
  766 tensor names and shapes; only the stored block format differs. Their per-tensor formats are:

  | Tensor | IQ2 | APEX-I-Mini | APEX-I-Compact |
  |---|---|---|---|
  | `token_embd` | BF16 | Q3_K | Q4_K |
  | `output` | BF16 | Q6_K | Q6_K |
  | attention q/k/v/o | Q6_K / Q8_0 / Q8_0 / Q6_K | Q4_K in layers 0-2 and 45-47; Q3_K in 3-44 | Q4_K in every layer |
  | norms, router gate, `exp_probs_b` | F32 | F32 | F32 |
  | layer-0 dense FFN | BF16 | Q5_K | Q6_K |
  | shared expert FFN | BF16 | Q5_K in 1-4 and 43-47; Q4_K in 5-42 | Q6_K in 1-47 |
  | routed expert gate/up | IQ2_S | Q3_K in 1-9 and 38-47; IQ2_S in 10-37 | Q4_K in 1-4 and 43-47; Q3_K in 5-42 |
  | routed expert down | IQ3_S in 4-27; Q4_K in the other layers | Q3_K in 1-9 and 38-47; IQ2_S in 10-37 | Q4_K in 1-4 and 43-47; Q3_K in 5-42 |

  The validated IQ2 artifact mixes BF16 (146 tensors), F32 (287), Q8_0 (96), Q6_K (96), Q4_K (23),
  IQ2_S (94) and IQ3_S (24). In every artifact the routed experts' gate and up banks are stored as
  `[expert, gate/up, row, column]` and read a chunk of rows at a time.
- **Attention and KV.** Prompt chunks and decode run the shared D128 paged-attention path over
  64-token pages. `--kv-dtype` accepts `bf16` or `int8` (INT8-G64: one group per 64 values); the
  physical pool is set in tokens by `--kv-capacity` and every request maps its logical sequence to
  pages through the common block table, admission and reservation path.
- **Decode expert path.** A decode or verification call whose routed pairs fit in 16 tokens x 8
  experts takes the compact vector kernels: a warp owns two gate/up pairs or four down rows, one
  block decodes each 256-value slice once for both pairs, and every output keeps the generic vector
  kernels' BF16 and fixed-point bytes. Wider calls take the matrix path. The compact kernels cover
  IQ2_S gate/up and IQ3_S and Q4_K down, the routed-expert formats of the IQ2 artifact. The APEX
  formats add Q3_K gate/up and Q3_K and IQ2_S down. For single-token Q3_K gate/up, the RTX 5070 Ti
  profile on the `120a` backend selects a separate schedule for exactly eight routed pairs
  (`chunk=1`, `per_token=1`, K=2048, N=768); a repeated expert is evaluated once per pair. Without
  that profile route or backend, single-token Q3_K gate/up takes the generic vector kernel.
  Q4_K gate/up stays on the generic kernel, which measured 0.7-9% faster on the RTX 5070 Ti.
  For prompt chunks and other batches wider than 16 tokens (the matrix path), Q3_K routed experts
  use padded 128-byte `cp.async` staging for their 110-byte blocks at J = 16, 32, 64 and 128 by
  default on the RTX 5070 Ti; dense Q3_K stays profile-driven, and the padded loop is bit-identical
  to the synchronous loop.
  The multi-token Q3_K gate/up form runs
  under `__launch_bounds__(128, 6)`: it is latency-bound rather than bandwidth-bound, so the
  6-blocks-per-SM floor (80 registers, no spill, up from 127 registers and 4 blocks) measured
  10-19% faster at 7-8 tokens with bit-identical outputs; the down form keeps its 72-register,
  9-block schedule, where no variant beat it.
- **Dense projection routes.** HYV3 installs the current device's route profile at startup: the
  built-in table for the card, a calibrated entry the card already carries layered over it, or none
  at all with `--device-profile off`. On the RTX 5070 Ti the profile's
  `hyv3_router/bf16/2048x128` band 1..2048 selects the tile-4 router logits kernel at every prompt
  and compact-decode width, with the single-column kernel's bits. The same profile routes the
  twelve-column, FP32-output BF16 shared-expert projections (`768x2048` gate/up and `2048x768`
  down) to the four-row activation-reuse kernel, also bit-exact against the previous GEMV route;
  a twelve-token prompt tail can select it too. The profile's other keys select this card's
  measured schedules in place of the compiled ones across the rest of the graph, prompt chunks
  included. The dense Q8_0 K/V projections take the GGUF vector kernel's wide form only in a
  batch whose every row is one token (a compact decode, or a batch whose every piece is one token)
  and only at 9..12 rows: one launch for both products, each column keeping the per-column vector
  kernel arithmetic. The query projection keeps its matrix route at those widths; every other width
  and prompt chunk takes the route its own key names.
- **Requests.** One to 64 concurrent sequences (`--max-concurrency`), prompt chunks up to 2048
  tokens, one compact decode batch per round. Device experts use decode CUDA Graphs; host and disk
  experts run eagerly. Prefix retention is off in the measured configuration.
- **No MTP, vision, video, draft model or rotation scaling.** The supplied GGUFs have no MTP/NextN
  tensors.
- **Frontend.** The tokenizer, chat template and generation config are embedded from the release.
  The measured configuration runs with `--no-thinking`.

## Convert

The converter expects the Hugging Face release directory as `--model` (`config.json`,
`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `generation_config.json`) and the
llama.cpp GGUF as the `gguf` source. It rejects any geometry, routing or per-tensor format outside
the HYV3 format set of the artifact being converted.

```bash
<repo>/.venv-hyv3/Scripts/python.exe -m tools.convert --model <release-dir> --recipe hyv3_gguf --source gguf=<gguf> --name Hy-MT3-30B-A3B-IQ2 --out models/hyv3/validated/Hy-MT3-30B-A3B-IQ2.ninfer

<repo>/.venv-hyv3/Scripts/python.exe -m tools.convert --model <release-dir> --recipe hyv3_gguf --source gguf=<gguf> --name Hy-MT3-30B-A3B-APEX-I-Mini --out models/hyv3/validated/Hy-MT3-30B-A3B-APEX-I-Mini.ninfer

<repo>/.venv-hyv3/Scripts/python.exe -m tools.convert --model <release-dir> --recipe hyv3_gguf --source gguf=<gguf> --name Hy-MT3-30B-A3B-APEX-I-Compact --out models/hyv3/validated/Hy-MT3-30B-A3B-APEX-I-Compact.ninfer
```

The artifact and its `.conversion.json` manifest describe every source tensor, its stored block
format, shape and binding. `tests/convert/verify_hyv3.py` independently byte-compares the artifact
with the GGUF:

```bash
<repo>/.venv-hyv3/Scripts/python.exe -m tests.convert.verify_hyv3 \
  --gguf /path/to/Hy-MT3-30B-A3B-APEX-I-Mini.gguf \
  --artifact models/hyv3/validated/Hy-MT3-30B-A3B-APEX-I-Mini.ninfer \
  --manifest models/hyv3/validated/Hy-MT3-30B-A3B-APEX-I-Mini.ninfer.conversion.json
```

Run the verification once per artifact with that artifact's GGUF and manifest. The validated IQ2
local artifact is 13,088,435,200 bytes (payload 13,088,246,784 bytes); the APEX sizes are recorded
with their conversion manifests.

## Run

```bash
ninfer-serve models/hyv3/validated/Hy-MT3-30B-A3B-IQ2.ninfer \
  --config configs/hyv3-iq2.ini
```

The recipe in `configs/hyv3-iq2.ini` uses `--max-context 20480`, `--max-concurrency 8`,
`--kv-capacity 24576`, `--kv-dtype int8` and `--no-thinking`. `--max-context` bounds one request's
logical frontier; `--kv-capacity` is the shared physical pool in tokens, so the two are independent.
For a 12-request service `--kv-capacity auto --kv-headroom-mib 512` sized 31,232 tokens on this host
(488 pages, 587 MiB left) and, with `--decode-rounds-per-prefill 1`, measured 561 tok/s aggregate
decode at TTFT p95 2.30-2.38 s, the best measured 12-lane operating point; `28672` and `32768` are
the explicit equivalents. `configs/hyv3-iq2-12lane.ini` fixes that 12-request point at an explicit
31,232-token pool; the 8-request recipe above is unchanged. A 24-request smoke with the 12-lane
config on 2026-12-16 finished 24/24 `stop` (12 peak active, 483/488 pages, 587 MiB free after load,
28.53 s, 579.7 tok/s aggregate decode). For the 8-request target the `24576` pool leaves more memory
headroom at the same per-request cap; `--decode-rounds-per-prefill 1` also improved its TTFT p95
from 2.37 to 1.67 s. These operating-point numbers predate the 2026-12-15 device routes and K/V
wide vector; the 2026-12-15 build's measurement is in Measurements.

The APEX recipes are `configs/hyv3-apex-mini.ini` (12 lanes, a 31,232-token INT8 pool mirroring the
IQ2 12-lane point) and `configs/hyv3-apex-compact.ini` (8 lanes, a 22,528-token INT8 pool; 24,576
is borderline and 31,232 exceeds the 16 GB card by about 0.3 GiB in the weight estimate). The
Compact operating point is measured; the Mini point's load report and 12-lane replay are below.
`configs/hyv3-iq2-12lane.ini` and `configs/hyv3-apex-compact.ini` set `prefix-cache-mib = 1` for
the shared 64-token KV prefix pages (2026-12-31 re-evaluation, measurements below), and their
launchers default `-PrefixCacheMiB` to 1. The 8-request IQ2 recipe, APEX-I-Mini and the CLI/
`EngineOptions` default remain off (0).

## Memory and concurrency

The 16 GB Windows load report for the validated IQ2 artifact is:

| Part | INT8, 24576 | INT8, 28672 | INT8, 32768 | INT8, auto/512 (31,232) | BF16, 20480 | BF16, 24576 |
|---|---:|---:|---:|---:|---:|---:|
| Weights | 12,472.8 MiB | 12,472.8 MiB | 12,472.8 MiB | 12,472.8 MiB | 12,472.8 MiB | 12,472.8 MiB |
| KV payload | 1,188.0 MiB (384 pages) | 1,386.0 MiB (448 pages) | 1,584.0 MiB (512 pages) | 1,509.8 MiB (488 pages) | 1,920.0 MiB (320 pages) | 2,304.0 MiB (384 pages) |
| Tables | 0.01 MiB | 0.01 MiB | 0.01 MiB | 0.01 MiB | 0.01 MiB | 0.01 MiB |
| Workspace including sampler and expert banks | 347.0 MiB | 347.0 MiB | 347.0 MiB | 347.0 MiB | 347.0 MiB | 54.5 MiB |
| Free after load | 907 MiB | 709 MiB | 511 MiB | 587 MiB | 175 MiB | 85 MiB |
| Prompt chunk at load | 2048 | 2048 | 2048 | 2048 | 2048 | 256 |

At BF16 and a 24576-token pool the engine can only keep a 256-token prompt chunk, which lowers
decode throughput; the BF16 20480 pool restores the 2048-token chunk but admits fewer active
requests. Eight simultaneous requests at the full 20K per-request cap cannot fit in 16 GB: the
physical pool tops out at 24K-32K INT8 tokens. The measured configurations therefore use a 20K
per-request cap with a 24,576-, 28,672- or 32,768-token pool and let admission queue work that does
not fit. A deployment that requires every request to reach 20K must use fewer active requests or a
larger card.

HYV3 admission reserves each request's prompt plus its whole output limit through completion. At the
31,232-token auto pool and the recorded workload's average 1,437-token prompt, twelve 1024-token
requests reserve about 29.5K tokens and fit; a 2048-token limit would reserve about 41.8K and admit
only eight, and a 4096-token limit about 66K and admit five. A request that omits its limit gets the
Engine's concurrent-lane budget (pool / `--max-concurrency` minus its prompt, about 1.1K output at
12 lanes and 31,232 tokens), not the remaining context. Translation clients should therefore send
`max_tokens` 1024 (or omit it), not a generic 4096 default; otherwise concurrency falls even though
the translated answer stops early.

### APEX-I-Mini and APEX-I-Compact

Load reports on the same 16 GB RTX 5070 Ti, read from `server_start.memory` with the shipped
configs; both loaded and answered one short request (`finish_reason: stop`):

| Part | APEX-I-Mini, INT8 31,232 | APEX-I-Compact, INT8 22,528 |
|---|---:|---:|
| Weights | 10,749.1 MiB | 13,387.9 MiB |
| KV payload | 1,509.8 MiB (488 pages) | 1,089.0 MiB (352 pages) |
| Tables | 0.01 MiB | 0.01 MiB |
| Workspace including sampler and expert banks | 323.0 MiB | 318.8 MiB |
| Free after load | 2,333 MiB | 161 MiB |
| Prompt chunk at load | 2048 | 2048 |

The Mini point has ample headroom. The Compact point is a tight fit: at the 22,528 pool it leaves
161 MiB after load; the 20,480 pool leaves 259 MiB, and 24,576 also loads (61 MiB free after load,
CUDA Graphs on, a 2048-token prompt chunk) — too little headroom to recommend. At 31,232 the weight
estimate exceeds the card before the KV pool is added. A smaller pool or `--expert-residency host`
(or `disk`) remains the fallback. The load report is not a throughput measurement. A 2026-12-27
replay of 24 real requests at temperature 0, five interleaved pairs, measured the Compact artifact
at 8 lanes and a 22,528-token INT8 pool: 591.1 tok/s aggregate decode, 28.09 s wall, TTFT p95
1.39 s and e2e p95 11.42 s; the same binary at 20,480 gave 584.4 tok/s, 28.42 s and 3.32 s TTFT
p95 (5 pairs, wall −1.09% and decode −1.29% for the larger pool, 5/5 pairs), because 20,480 peaked
at 316 of its 320 pages and held the eighth lane back. The 2026-12-27 Q3_K gate/up occupancy floor
(see the decode expert path above) measured a further wall −1.92% and decode −2.29% against the
previous build (5 pairs, 5/5); the two changes together gave 572.4 -> 591.1 tok/s, 28.98 ->
28.09 s wall and TTFT p95 3.43 -> 1.39 s. APEX-I-Mini at 12 lanes and 31,232 measured 706.1
tok/s aggregate (866.7 tok/s server decode), 23.32 s wall and TTFT p95 1.91 s. Nine active Compact
requests at 22,528 kept CUDA Graphs on but stayed at 691.8 tok/s server decode, so eight lanes is
the throughput plateau; 9-10 active at 24,576 lost CUDA Graphs and fell to 491.7-496.1 tok/s. No
translation-quality run exists for either artifact.

Ready-to-run launchers live in `docs/hy-mt3/reference/launch/`:
`start-ninfer-iq2.cmd`, `start-ninfer-apex-i-mini.cmd` (12 lanes) and
`start-ninfer-apex-i-compact.cmd` (8 lanes). They accept `-Port`, `-BindAddress`,
`-PrefixCacheMiB`, `-ExpertResidency device|host|disk` and `-DryRun`; the default server and model
paths resolve from the repository root, so they run from any directory, and `-Server`/`-Model`
override them. All three default to port 30000. The IQ2 and Compact launchers default
`-PrefixCacheMiB` to 1; APEX-I-Mini defaults to 0 pending its own 1 MiB validation.

## Expert residency

The default is `--expert-residency device`: all experts on the GPU, decode graphs enabled. Host and
disk placement are implemented through the shared expert-delivery path, but they are memory
fallbacks, not throughput choices on this card. With CUDA Graphs off (host and disk experts cannot
use them), an 8-lane short-request run on the IQ2 artifact measured before the compact vector
kernels:

| Placement | Aggregate decode | Peak VRAM | Peak commit |
|---|---:|---:|---:|
| device | 240 tok/s | 14,333 MiB | 37.5 GiB |
| host, 8192 MiB cache | 132-197 tok/s | 12,511 MiB | 47.8 GiB |
| host, 4096 MiB cache | 67-90 tok/s | 8,415 MiB | 42.9 GiB |
| disk, 8192 MiB cache | 67-111 tok/s | 12,511 MiB | 35.9 GiB |

These residency rows have not been re-measured with the current vector and compact kernels.

## Verified checks

- `ninfer_hyv3_config_test`, `ninfer_hyv3_frontend_test`, `ninfer_hyv3_executor_test`,
  `ninfer_hyv3_weight_oracle_test`, `ninfer_hyv3_real_artifact_test` and
  `ninfer_hyv3_engine_real_test` pass, including the real artifact and sidecars.
- The real Engine test covers 8-lane admission, a full window with queued requests, cancellation
  and reclamation (`pages after=0`), and device, host, disk and mixed expert delivery.
- `ninfer_linear_gguf_moe_compact_test` compares the compact kernels against the generic vector
  kernels at the real expert shapes (IQ2_S 768 x 2048 gate/up, IQ3_S and Q4_K 2048 x 768 down), at
  chunks 1 and 2, with partial T-pair visits and a non-ascending active list: all 73728 gate/up
  BF16 values and all 24576 and 2048 fixed-point values per case are byte-identical. The same test
  checks every pair against the CPU scalar rows of an independent decode of the quantized
  activation; `compute-sanitizer` racecheck and synccheck report zero errors or warnings.
- The D128 INT8-G64 path passes `ninfer_kv_int8_d128_test`,
  `ninfer_softmax_attention_d128_int8_test` and the other paged-KV and attention Op tests.
  `ninfer_linear_gguf_vector_rows_test` passes with the compact dispatch in place.
- The converter tests pass (40 cases), and the byte comparison against the source GGUF reports no
  unexplained tensor for all three artifact layouts.
- A 20,411-token prompt returns `苹果` in the long-prompt translation probe; a cancelled request
  releases its pages and the following request succeeds.
- The real-artifact test additionally drives one compact decode step at each width 9, 10, 11 and
  12 through the eager Program and through captured CUDA Graphs, and requires identical public
  logits for BF16 and INT8-G64 KV; it does the same for a step of thirteen lanes, the width past
  the K/V wide form, and checks that a single twelve-token piece of a prompt pass advances its
  frontier and publishes the same greedy token as the same twelve tokens delivered in two pieces.
  A thread-local route probe in `gguf_linear` counts wide-form `gguf_project` calls per column
  width; the test resets it around each decode and requires a count at 9, 10, 11 and 12 and zero at
  8 and 13, for the eager Program and for each captured width, so a changed branch condition fails
  instead of only changing the sums silently.
  The 50-sample long-form capture, a single request (width 1), decodes 50/50 `stop` with every
  source `#N:` label and line count preserved.
- `ninfer_device_profile_test` requires the compiled RTX 5070 Ti entry to carry
  `hyv3_router/bf16/2048x128` with its 2,048/`"tile4"` band covering every width.
  `ninfer_hyv3_executor_test` requires the entry to use the key and schedule name its Op's dispatch
  names (the constants in `src/models/hyv3/moe_ops.h`, one authority for both sides), then installs
  it and checks the route and both output guard bands at 1, 2, 12, 14, 31, 32, 33, 34 and 2,048
  columns. The two routes' logits match bit for bit, including the `T%4==2` tails, and the tiled
  logits pass the independent FP64 router oracle at 32, 33 and 34 columns. The tile kernel reports
  zero `compute-sanitizer` memcheck, racecheck and synccheck errors.
- `ninfer_linear_bf16_a16_test` keeps the P1 route active while it checks all width, dtype,
  partial-row and alignment controls. Separate down/pair launch witnesses prove eager and Graph
  capture selection, prove replay does not relaunch on the host, and prove every fallback leaves
  the witness unchanged. On the RTX 5070 Ti, `ninfer_hyv3_real_artifact_test` also installs the
  compiled profile and requires whole-model P1/P4 eager and Graph logits to match the default
  routes bitwise for both KV formats.
- `ninfer_linear_gguf_vector_rows_test` compares `GgufColumnsAlone` projections of 9, 10, 11, 12, 32
  and 64 columns against the CPU's scalar rows for every format with a CPU product, at 70 rows. At
  that row count the matrix kernel does not apply, so those cases check the numbers of the path taken
  rather than whether the wide form was selected. The selection is covered by the compact decode's
  K/V pair: two Q8_0 products of one activation, 512 rows, K 2,048 and twelve columns, once into FP32
  planes and once into the BF16 planes the Program writes, compared against the CPU's rows in one
  `GgufColumnsAlone` scope; that case fails when the scope's wide form is switched off.
- Release CTest on this host (2026-12-16, `build-hyv3-ab`, same GPU): `ninfer_device_profile_test`
  0.29 s, `ninfer_hyv3_config_test` 0.11 s, `ninfer_hyv3_frontend_test` 3.34 s,
  `ninfer_hyv3_executor_test` 0.81 s, `ninfer_hyv3_weight_oracle_test` 10.81 s,
  `ninfer_hyv3_real_artifact_test` 9.72 s, `ninfer_hyv3_engine_real_test` 25.53 s,
  `ninfer_kv_int8_d128_test` 0.15 s, `ninfer_softmax_attention_d128_int8_test` 1.99 s,
  `ninfer_linear_gguf_test` 75.32 s and `ninfer_linear_gguf_vector_rows_test` 36.85 s passed,
  11/11 in 164.99 s. `compute-sanitizer` on the executor reported zero racecheck hazards (27 s)
  and zero synccheck errors (4 s); `ninfer_linear_gguf_vector_rows_test` under memcheck reported
  zero errors (66 s).

## Measurements

These are service measurements on one RTX 5070 Ti 16 GB, Windows 11 native, CUDA 13.3, 120a, with
the validated IQ2 artifact unless noted. Percentages and comparisons apply only to the stated workload.
Rows use device experts, CUDA Graphs and `--no-thinking` unless stated; historical rows use no prefix
retention, while the 2026-12-31 prefix-cache section below records 0 vs 1 MiB.

### 2026-12-31 64-token prefix cache (1 MiB deployment decision)

The current N5 build (`ninfer-serve.exe`, SHA-256 `79fd6532e359759c9aaafafedbad63a25b389ec48c8d0f5be18a84cd17b7d9e0`)
passed the serial real-artifact prefix tests on the IQ2 artifact: public request contract and
disabled read/write bypass, automatic and explicit capacity reservation, CUDA Graph warmup,
63/64/65-token boundaries, page flip, truncate clamp, LRU eviction, one-page cold behavior, KV
copy/adopt/reset/re-adopt bitwise suffix parity, and INT8-G64/BF16 mixed-page graph parity.
Five AB/BA pairs on 100 real requests at temperature 0 measured 0 vs 1 MiB on IQ2 12-lane: wall
median **−1.118%** (5/5 faster, 2σ 0.286%), prefill **−5.223%**, decode +0.107% (not
significant), peak pages 412→413, 6,400 reused tokens per round; Compact 8-lane: wall median
**−0.893%** (5/5, 2σ 0.367%), prefill **−6.254%**, decode +0.302% (5/5 positive but below 2σ
0.562%), peak pages 280→281. All runs finished 500/500 `stop` with failed 0 and
`active_kv_tokens=0`.

Four IQ2 12-lane 110-question collections (cache0 run1/run2, cache1 run1/run2) all finished
110/110 `stop` with no failures, truncation, empty text or replacement characters; non-empty line
counts matched the source in 110/110 for all runs, and every cache1 request reused 64 tokens. A
5-agent full-110 blind review plus a clean re-review of 31 disputed questions found no garbled
output and no line-count corruption. The strict §6.4 gate remains **No-Go** after re-review
(candidate unique severe Q023; all-110 substantive errors 17 vs 16; preference candidate better
2 vs baseline better 3), while the user's practical deployment criterion (no obvious overall
quality degradation, no clearly increased reproducible format/line-count corruption, clear
efficiency gain) selected 1 MiB. Candidate-specific findings retained: Q023 pronoun error
(reproducible), Q073 missing colon on three lines (reproducible; line count and numbering
unchanged), and local general errors Q029/Q050; candidate fixes baseline Q072 negation reversal
and Q069. See the [2026-12-31 report](../reports/measurement/HY-MT3-64token-KV前缀缓存当前构建复评-2026-12-31.md).

The CLI/`EngineOptions` default remains 0. The IQ2 12-lane and Compact 8-lane deployment recipes
(`configs/hyv3-iq2-12lane.ini`, `configs/hyv3-apex-compact.ini`) and their launchers default to
1 MiB; APEX-I-Mini remains off pending its own validation. 8 MiB was not evaluated here.

### 2026-12-31 Compact Q3_K prefill padded cp.async

For APEX-I-Compact, the Q3_K routed-expert prefill matrix products stage each 110-byte block in a
16-byte-aligned 128-byte `cp.async` span at J = 16, 32, 64 and 128 by default (`ggml_mmq_q3_k`);
J=64 was kept for the routes that select it, while the 1,239–1,443-token workload routes select
J=128. The padded and synchronous loops are bit-identical against real weights and routes, match an
independent FP64 Q3_K decoder oracle (relative RMS 1.39e-7), and pass memcheck/synccheck/racecheck
with zero errors. In a 5×100 interleaved pairing on the RTX 5070 Ti (8 lanes, same artifact/INI,
temperature 0, max 1024, 500/500 `stop` per arm) Compact wall-median fell **5.194%** (5/5 pairs,
σ 0.103%, 2σ 0.205%), server prefill time fell **19.336%** (TTFT p95 0.40 -> 0.33 s), and completion
tokens differed +0.042%. The server decode counter was **+0.272%** (5/5 pairs, σ 0.028%) and is
recorded as an unfavorable finding; all Compact decode-kernel device code and the operation's
rounding are unchanged, and the 0.11 s decode change is small against the 2.84 s wall reduction.
Power average rose 258.64 -> 266.70 W on the shorter runs, VRAM was 15,343 MiB on both arms, CUDA
Graphs stayed 16, and `active_kv_tokens` returned to 0. IQ2 has no Q3_K tensors: its 24-request
regression stayed 24/24 `stop` with the same single-request output. See the
[N5 report](../reports/measurement/HY-MT3-APEX-Compact-Q3K-prefill-padded-async-2026-12-31.md).

A 2026-12-31 acceptance rerun repeated the Compact 5×100 pairing (wall −5.222%, 5/5, 2σ 0.185%;
prefill −19.299%; decode +0.171%, 4/5 positive; power average 258.22 -> 265.54 W) and ran the
final N5 24-request node-level profile for both artifacts (IQ2 wall 24.763 s, peak pages 483,
Graphs 24; Compact wall 27.511 s, peak pages 334, Graphs 16; 24/24 `stop`,
`active_kv_tokens=0`). A three-package 24-request blind translation review by subagent
`deepseek1017` (`huawei-rust/deepseek-v4.1-flash-1017`) found no systematic net regression:
baseline -> final blind total scores were 460 -> 465 for Compact and 451 -> 458 for IQ2, while
N2 -> N5 Compact scored 461 vs 459 (two items won each, 20 ties, one extra `untranslated` item in
that capture). Repeated concurrent captures of the same final binary also differed in 8/24 items,
so the review is a sample, not proof of per-request identity; see the
[acceptance report](../reports/review/HY-MT3-APEX下一轮性能优化验收报告-2026-12-31.md).

The IQ2 Q6_K dense padded 224-byte `cp.async` variant was probed and rejected (No-Go): the padded
loader is bit-identical and passes its FP64 oracle and sanitizers, but the production decode J=16
kernel showed no measurable gain (main-kernel paired median 0.00%, 48/100 wins) and the prefill
J=128 candidate needs 104,960 B of shared memory, above the 101,376 B device limit; J=64 async was
slower for query than J=128 sync in the cross-tile check. Product code is unchanged; see the
[N5 Q6_K No-Go report](../reports/measurement/HY-MT3-APEX-IQ2-Q6K-padded-async-2026-12-31.md).

### 2026-12-31 BF16 row reuse and D=2048 norm→q8 fusion

Two adopted changes run on the RTX 5070 Ti profile. First, the BF16 row-reuse kernel now covers
the shared and layer-0 dense shapes at T=1..12 (IQ2 only, whose run-reuse shapes are BF16): the
profile enables shared down 2048x768 at T=3..12, shared pair 768x2048 at T=1 and T=3..12, and
layer-0 dense pair 6912x2048 and BF16-output down 2048x6912 at T=1..12. Each width was checked
against the production GEMV byte for byte with an FP64 oracle; the IQ2 5×100 service pairing
measured −0.458% wall median (5/5 pairs faster, σ 0.204%, 2σ 0.408%). Compact has no BF16
shared/dense shapes and is unchanged by this route. See the
[N1 report](../reports/measurement/HY-MT3-APEX-bf16行复用-候选N1-2026-12-31.md).

Second, the D=2048 plain RMSNorm with FP32 gain can write the GGUF q8_1 activation beside its
BF16 output in the same kernel. HYV3 uses it for the input norm (when Q/K/V share a GGUF vector
form) and the FFN norm (feeding routed experts, and Compact's shared/dense GGUF gate/up when the
form is Planar); prefill and unmatched widths keep the separate quantizer. The fused BF16 and q8
bytes match the two-call path and an independent host encoder at T=1..12, with an FP64 norm oracle
at 0 ULP. Configured 5×100 pairings against the N1 binary measured −0.598% wall median for
Compact (5/5 pairs faster, 2σ 0.219%) and −0.232% for IQ2 (5/5 pairs faster, 2σ 0.261%), with
500/500 `stop` per arm and completion-token totals within 0.05%; single-request greedy text matched
for both artifacts. See the [N2 report](../reports/measurement/HY-MT3-APEX-norm-q8融合-候选N2-2026-12-31.md).

After both adopted changes, the 24-request `workload_20261210.jsonl` regression on the N2 freeze
(`d444a960…`) measured: IQ2 12 lanes wall 23.873 s, prefill 9,154.1 tok/s, agg decode 696.14 tok/s,
TTFT p95 1.74 s, peak KV pages 483/488, 24 CUDA Graphs, power 248.8 W avg / 277.6 W max, VRAM
14,957 MiB, `active_kv_tokens=0`; Compact 8 lanes wall 27.311 s, prefill 7,568.3 tok/s, agg decode
607.85 tok/s, TTFT p95 1.37 s, peak pages 334/352, 16 CUDA Graphs, power 250.2/270.9 W, VRAM
15,343 MiB, `active_kv_tokens=0`. Both runs completed 24/24 `stop` with zero failures. The
lightweight nsys node-level profile confirmed the row-reuse kernels in IQ2 and fused norm→q8 kernels
in both artifacts, with no error/OOM lines; the single regression run is not used for paired
performance claims. See the [N6 report](../reports/measurement/HY-MT3-APEX-N6收尾两制品profile回归-2026-12-31.md).

### 2026-12-28 Single-token Q3_K gate/up

Against generic single-token Q3_K gate/up on the same RTX 5070 Ti, five paired temperature-zero
APEX-I-Compact runs of one request with 150 output tokens and INT8-G64 KV reduced median decode
from 4.292 to 4.215 ms/token (paired −1.79%, all five faster, range −2.03% to −1.48%). Wall time
was −0.64% at the paired median, with one regression (range −3.05% to +0.39%). Eight-way runs
(24 requests per arm, five pairs) showed no stable change: wall +0.11% (−0.47% to +0.36%) and decode
−0.11% (−0.51% to +0.24%). These results do not qualify other GPUs, backends or operating systems.
See [P3 in the handoff](../handoff.md#32-p3--单-token-gateup-核) for baselines and exceptions.

### 2026-12-28 D128 query prequantization

On the Blackwell backend, single-token D128 attention with INT8-G64 KV prepares each
query head once for all key splits. This reuses the existing query transform, scale rounding,
and INT8 encoding. The per-call workspace adds 136 bytes per query head and batch row.

On the RTX 5070 Ti, five matched service runs per configuration with temperature zero
and the same artifact and INI reduced median single-request wall time by 1.84% for IQ2 and
2.00% for APEX-I-Compact. At eight-way concurrency Compact improved by 1.50% (5/5 pairs);
IQ2 improved by 1.27% at the median with one pair 2.03% slower. This test did not evaluate
translation quality or other GPUs. See the [handoff](../handoff.md#1-当前状态2026-12-28-起点)
for the workloads, ranges, and numerical checks.

### 2026-12-27 Q3_K 路由专家核占用率与 APEX-I-Compact 22,528 KV 池

The APEX-I-Compact artifact at 8 lanes (24 real requests, temperature 0, CUDA Graphs node
tracing) spent 28,546 ms in kernels during a 55 s capture: the Q3_K gate/up compact kernel
22.6% (6,444 ms), the dense BF16 vector projections 19.6% (5,601 ms), attention 15.5%
(4,425 ms), prompt-chunk MMQ 14.3% (4,080 ms), the Q3_K down compact kernel 11.9% (3,395 ms),
the Q4_K gate/up compact kernel 5.5% (1,569 ms), router 4.3% (1,219 ms) and Q4_K down 2.9%
(841 ms). Nsight Compute on the isolated Q3_K gate/up kernel found it latency-bound rather
than bandwidth-bound: 58.7% of peak DRAM, 51.7% long-scoreboard stalls, 31.2% active warps,
127 registers and 4 blocks per SM. `__launch_bounds__(128, 6)` on that kernel form (80
registers, no spill, 6 blocks) measured 10-19% faster at 7-8 routed tokens with bit-identical
outputs; the down form (72 registers, 9 blocks) had no faster variant and keeps its schedule.
The 5-pair replay of the 24-request workload measured:

| Comparison | wall | decode | TTFT p95 | e2e p95 |
|---|---:|---:|---:|---:|
| Q3_K gate/up occupancy floor only (against the previous build, same config) | **-1.92%** | -2.29% | 3.41 -> 3.35 s | 12.93 -> 12.68 s |
| 22,528-token pool only (same binary) | **-1.09%** | -1.29% | 3.32 -> 1.39 s | 12.66 -> 11.42 s |
| Both together | **-3.24%** | -3.69% | 3.43 -> 1.39 s | 12.95 -> 11.42 s |

Every row is five interleaved pairs; wall and decode are negative in all five pairs, with
per-pair standard deviations 0.31%, 0.41% and 0.24%. Aggregate decode rose 572.4 -> 591.1 tok/s
in the combined pairs, and both arms finished 120/120 requests with `stop` and zero failures.
The occupancy row is net of this build's Q4_K gate/up return to the generic kernel (the saved
baseline binary still ran the compact Q4_K gate/up form, which HEAD's source does not
dispatch): the isolated probe put the two Q4_K gate/up forms within 7% of each other with an
inconsistent direction, so its contribution is inside the noise, but it is not separately
measured. The larger pool leaves 161 MiB free after load (against 259 MiB at 20,480) and was
adopted in `configs/hyv3-apex-compact.ini` and the Compact launcher. Kernel attribution,
probe tables and rejected variants: [report](../reports/measurement/HY-MT3-APEX-Compact解码内核归因与Q3_K-occupancy-2026-12-27.md).

A dense vector-projection candidate failed: `__launch_bounds__(128, 4)` on the dense Q4_K/Q6_K
vector kernels measured 10-67% faster in isolation (and removed an 8-byte spill at T=7), but
in the captured graph the T=8 shapes improved only 3-6% and the 5-pair replay measured wall
+0.11% (sigma 0.31%), so it was reverted. The dense projections overlap their neighbours as
programmatic dependent launches: their kernel-time share (19.6%) is not recoverable wall time,
and only serial chain work (the routed-expert products and attention) has moved the wall so far.

### 2026-12-23 本轮三项端到端配对

Three changes were accepted in this round and measured as interleaved 5 × 100-request replays
(12 lanes, temperature 0, same artifact and configuration), comparing saved binaries on the same
host: `wall` is the suite's client wall, `decode` and `prefill` come from the server counters.

| Comparison | wall | decode | prefill | wall ms/token |
|---|---:|---:|---:|---:|
| HEAD baseline (`ninfer-serve-r3.exe`) → current | **-2.551%** | -2.816% | -1.747% | -2.468% |
| D4b only → D4b + IQ3_S async + FP32-gain norm | -2.054% | -2.139% | -1.683% | -2.054% |
| HEAD baseline → D4b only (`Q8_0` single-pass) | -0.400% | -0.662% | +0.358% | -0.415% |

Every comparison is five paired rounds; the wall column is negative in all five pairs, both arms
finishing 500/500 requests with `stop` and zero failures. The cumulative pair's standard deviation
is 0.070% and its completion token total differs by -0.0407% (the paired-delta median is -0.0532%).
The D4b-only row is a weak confirmation: its wall median is -0.400% with sigma 0.257%, below the
0.513% two-sigma detection floor. The per-change rows are phase-attributed estimates, not independent
A/B results: the `IQ3_S` async staging only affects prefill, while the norm route affects both
decode and prefill (profile: 10,573 eager RMSNorm calls, 95.375 ms; the prefill share is about
34 ms, not 2 ms). Their sum reproduces the cumulative decode figure (-0.662% + -2.139% = -2.80%
against -2.816% measured). Absolute effect: the 100-request replay drops from 49.28-49.40 s to
48.03-48.14 s.

The three changes:

1. `Q8_0` wide-vector decode relinearization (`ggml_vec_q8_0.cu`; the specialization was declared
   but never instantiated, so the generic kernel ran): -0.400% wall.
2. `IQ3_S` pushed through the padded 128-byte `cp.async` staging on the J=128 tiled path
   (`mmq.cuh`, `mmq-load-tiles.cuh`, bit-identical; J=64 stays synchronous because its 2->1
   occupancy loss outweighs the gain): -1.683% prefill, about -0.36% wall (phase estimate).
3. FP32 norm gains take the D=2048 CTA route instead of the generic 256-thread fallback that only
   used 12 blocks in decode (`rmsnorm_d2048_bf16x2_kernel<Plain, float>`): -2.139% decode, about
   -1.62% wall (phase estimate).

**Output reproducibility:** change 3 is not bit-exact - the fast route sums the row in 512 threads
where the fallback used 256, so its FP64 oracle shows equal relative L2 and at most one BF16 ULP
of difference but not the same rounding. Over 24 replayed requests at temperature 0 the two builds
returned byte-identical text for 1 request, with a median similarity of 0.9704 (minimum 0.9248); most
differences were synonym or word-order substitutions, but semantic equivalence was not independently
adjudicated, and `reasoning_content` and `finish_reason` matched in 24 of 24 (both reasoning fields
were empty). Identical requests therefore no longer reproduce identical translations.
Rejected in the same round, with the evidence recorded in [handoff.md](../handoff.md): the
`compact` expert kernels' memory-side knobs (occupancy, prefetch, double buffering: every tested
variant slower or no faster), decoding each expert's weights once with the full/split staging
variants (`3.90x` storage costs 32 -> 8/16 warps; the down G=1 variant was not timed or verified),
and split-K for the BF16 shared-expert GEMV (0.820-0.997x shared gate+up, 0.597-0.832x shared
down, 0.876-1.010x Block0 down).

### 2026-12-23 Q1/Q2 decode-path pair

Two further changes were accepted and measured as interleaved 5 x 100-request replays against
the build accepted immediately before them (not against the HEAD baseline), so the percentages
are incremental:

| Comparison | wall | decode | prefill | wall ms/token |
|---|---:|---:|---:|---:|
| Q1 (`prepare_qk` head-group blocks) vs previous build | -0.899% | -1.335% | +0.220% | -0.933% |
| Q2 (`route` + `moe_sort` split) vs Q1 build | -0.281% | -0.416% | +0.044% | -0.278% |

Every row is five paired rounds; both arms finished 500/500 requests with `stop` and zero
failures, and completion totals differed by -0.029% (Q1) and +0.005% (Q2). Q1's wall median is
above its two-sigma floor (0.496% against 0.899%). Q2's decode median is above its floor (0.363%
against 0.416%), but its wall median is below the wall floor (0.342% against 0.281%), so Q2's wall
gain is a weak confirmation; the change only affects decode, and prefill is unchanged by
construction.

The two changes:

1. `prepare_qk_kernel` ran one 128-thread block per token (four warps serially covering 36 Q/K
   heads) and used 12 of 70 SMs at the decode batch. `prepare_qk_split_kernel<6>` gives each
   (token, 6-head group) its own 192-thread block; a row is still one warp with the same five-step
   `__shfl_down_sync` sum, `__float2bfloat16_rn` and RoPE order, so every output byte is
   unchanged. At 12 tokens the kernel falls from 4.140 to 1.482 us (0.358x, CUDA-graph timing);
   the split costs more than it saves beyond 256 tokens, so larger batches keep the original
   kernel.
2. `route_kernel` (2.84 us per layer) and `moe_sort_kernel` (4.21 us, one 1024-thread block) now
   split three ways at decode: a 384-thread fused kernel runs the top-8 selection and the
   expert-major grouping in one block for up to 12 tokens (6.122 to 4.809 us, -21.4%); 13-32
   tokens keep the separate route kernel with a 256-thread sort block (6.149 to 5.136 us,
   -16.5%); wider calls keep the original 1024-thread block. The sort body has one implementation
   (`moe_sort_body.cuh`) shared by both kernels; its prefix sums are exact integers, so the block
   widths produce identical arrays.

Both changes are numerically exact in their own arithmetic (Q1 writes identical bytes; Q2
produces identical ids/weights and identical routing arrays, with unchanged bucket membership),
so neither adds a new output-reproducibility limitation; the R1 note above still applies.

The three accepted comparisons of this round are separate paired runs: r3 to p1r1 is -2.551%,
p1r1 to qk1 is -0.899%, and qk1 to q2 is -0.281% (decode -0.416%). Their arithmetic sum, about
-3.70%, is not a single paired measurement and is not reported as one.

Rejected in the same window: fusing the route into the sort block at every decode width (fused
1024 +6.0% and fused 384 +37.1% at 32 tokens; a 256-thread fused block was +1.7% at 12 and
+60.3% at 32 tokens). The fusion is kept only where one 12-warp block covers the batch.

### 2026-12-23 第七轮（P0–P5，P5 已验收为 opt-in）

The q2 profile accumulated 46,303.3 ms of kernel time during a 48.804 s capture.
The 47.482 s reference is the median of separate unprofiled runs. Kernel durations can
overlap and include initialization and warmup, so their ratio to that reference only
helps rank work. P1–P4 left the product routes in place. In the 20-request trace that
forced J=64 for **both** down formats, total Q4_K kernel time fell 9.96% over 368 calls
per arm, IQ3_S rose 26.46% over 384 calls per arm and the combined time rose 9.04%.
Prompt chunking differed. The isolated effect on Q4_K remains open. See the
[corrected measurement breakdown](../reports/implementation/HY-MT3-第七轮优化与收口报告-2026-12-23.md#mmq-correction).

The opt-in HYV3 prefix cache (`--prefix-cache-mib N`, default 0) reserves whole 64-token
KV page groups. On a hit the engine copies the first page into the request's own KV and
prefills the suffix. `--no-prefix-reuse` and request-level `cache_prompt=false` bypass both lookup
and publication. The reservation is part of an explicit `--kv-capacity`; automatic sizing adds it
to the active pool. The active pages left after reservation must hold one complete `--max-context`
sequence, and graph warmup captures only widths those pages can reserve. With INT8-G64, 8 MiB
reserved three pages. The later [project review](../reports/review/HY-MT3-第八轮与项目现状修复复核-2026-12-26.md)
invalidated the round-eight Q074 quality No-Go: both blinded sides shared the cited structural
fault; the 2026-12-31 section above records the current-build 1 MiB re-evaluation and deployment
selection, while the CLI/`EngineOptions` default remains 0. On
the warmed twelve-lane
translation replay, all 100 requests reused 64 tokens each. Peak occupied pages rose
from 412 to 415. The CLI-only build against `ninfer-serve-q2.exe` had a **−1.029% median
paired wall delta** across five pairs (−0.690/−1.029/−0.971/−1.069/−1.199%, mean −0.992%,
sample standard deviation 0.188%). The paired median changes were −5.134% for prefill and
+0.057% for decode. Both arms finished 500/500 with `stop`. Median TTFT p95 fell from
1.00 to 0.79 s. Total completion tokens rose 0.027%, while 85–89 requests per pair changed
length. The standard executable is `ninfer-serve.exe`.

Skipping the first page changes prefill widths and can change generated text. An earlier
six-lane, 512-token check had one identical translation out of 24, median text similarity
0.9682 and minimum 0.9296. It does not establish translation quality at twelve lanes and
1,024 tokens. The earlier single-request wall changes at 8K, 16K and 20K were −1.56%,
+0.13% and +0.03%. The [round-seven report](../reports/implementation/HY-MT3-第七轮优化与收口报告-2026-12-23.md)
separates the two builds and their evidence.

### 2026-12-19 operator A/B

The third-round compact-kernel change was measured as an interleaved `ms/round` A/B on the same
host and artifact: `l1` 5.8941→5.8186 (-1.28%), `l2` 6.5561→6.5370 (-0.29%; -0.15% without one
merged-prefill round), `r10` 11.9655→11.8094 (-1.30%) and `replay24` 12.3818→12.2945 (-0.71%
median; -1.14% mean). The `r10` rounds were not token-matched between the arms, so its median is
not a paired estimate. Only `sm_120a` was built and measured for that A/B; the tok/s tables below
remain the 2026-12-15/16 runs and were not re-run for this change. Details and evidence gaps are in the
[third-round implementation report](../reports/implementation/HY-MT3-第三轮算子探针与门控优化报告-2026-12-19.md).

### 2026-12-19 real-workload delivery verification

The production `ninfer-serve.exe` and the saved HEAD baseline `ninfer-serve-4w-b2.exe` were also
replayed through the real-workload suite with the current launcher configuration (12 lanes, INT8,
device experts, CUDA Graphs). Each row is the mean of two rounds; every run finished all
requests with `stop` and zero failures.

| Workload | base wall (s) | cand wall (s) | wall delta | base output tok/s | cand output tok/s |
|---|---:|---:|---:|---:|---:|
| 24 real requests, temperature 0.7 | 26.013 | 25.945 | -0.26% | 638.14 | 639.24 |
| 24 real requests, temperature 0 | 25.731 | 25.653 | -0.30% | 642.58 | 644.45 |
| 100 real requests, temperature 0 | 49.870 | 49.579 | -0.58% | 640.99 | 644.59 |

The 24-request differences are inside run-to-run noise; the 100-request pair is a small consistent
improvement. The run logs, `bench.json` and per-request files are archived locally under
`docs/hy-mt3/data/delivery-20261219/speed/` (gitignored, not part of the artifact).

### 8 lanes, synthetic requests

NInfer used INT8 KV, CUDA Graphs and a 24,576-token pool; llama.cpp (build 12973) used the same GGUF
with q8_0 KV and the same pool. Each number is the range of three timed batches after a warmup.

| Metric | NInfer (current) | llama.cpp (current) |
|---|---:|---:|
| 8 x 64-token requests: output | 543-556 tok/s | 468-473 tok/s |
| 8 x 64-token requests: decode | 579-597 tok/s | 535-568 tok/s |
| 1 x 64-token request: decode | 149.6-149.9 tok/s | 156.0-158.4 tok/s |
| 4K prompt TTFT | 571-586 ms | 628-707 ms |
| 20K prompt TTFT | 3.87 s | 4.21 s |
| Peak VRAM | 14,346 MiB | 13,696 MiB |
| Peak commit | 36,522 MiB | 40,356 MiB |
| Peak page file | 578 MiB | 591 MiB |

The eight fixed translations are identical to the previous INT8 build's, including every reported
logprob (maximum delta 0.0). Six of the eight are byte-identical to llama.cpp; the two textual
differences are the same semantically equivalent ones as before (`火车七点发车` against
`火车七点开`; `Today, our business hours ...` against `Today's business hours ...`).

### 12 lanes, recorded real workload

The workload is `hymt3/logs/workload_20261210.jsonl`: 24 translation requests with 34,499 prompt
tokens and about 16.6K generated tokens, temperature 0, replayed with
`recorder/bench_throughput.py`. NInfer has no prefix retention. SGLang was the production WSL stack
on the same GPU (`fp8_e4m3` KV, 24,576 tokens, `max_running_requests=12`,
`SGLANG_GGUF_CHECK_ROUTE_BOUNDS=0`, one accepted structural quality exception).

The rows below were measured before the 2026-12-15 device-route and K/V wide-vector changes; the
2026-12-15 build's paired measurement of the last configuration closes this section.

| Configuration | Aggregate decode | Aggregate total | Wall | TTFT p95 | Peak VRAM | Peak active |
|---|---:|---:|---:|---:|---:|---:|
| NInfer, 24576 pool, compact off | 419 tok/s | 1,291 tok/s | 39.58 s | 8.96 s | 14,720 MiB | 10 |
| NInfer, 24576 pool, compact on | 488-489 tok/s | 1,504-1,507 tok/s | 33.9-34.0 s | 9.19-9.34 s | 14,697 MiB | 10 |
| NInfer, 28672 pool, compact on | 549 tok/s | 1,693 tok/s | 30.17 s | 3.34 s | 14,895 MiB | 12 |
| NInfer, 32768 pool, compact on | 550-561 tok/s | 1,695-1,731 tok/s | 29.5-30.1 s | 3.26-3.31 s | 15,093 MiB | 12 |
| NInfer, auto/512 pool (31,232), compact on | 555 tok/s | 1,710 tok/s | 29.89 s | 2.86 s | 15,053 MiB | 12 |
| NInfer, auto/512 pool (31,232), decode-rounds 1 | 561 tok/s | 1,728-1,729 tok/s | 29.56 s | 2.30-2.38 s | 15,053 MiB | 12 |
| NInfer, 16 lanes, 24576 pool | 494 tok/s | 1,520 tok/s | 33.60 s | 12.85 s | 14,741 MiB | 10 |
| NInfer, 16 lanes, 32768 pool | 565 tok/s | 1,740 tok/s | 29.36 s | 11.60 s | 15,173 MiB | 13 |
| NInfer, BF16 KV, 24576 pool | 393 tok/s | 1,213 tok/s | 42.06 s | 11.61 s | 15,519 MiB | 10 |
| NInfer, BF16 KV, 20480 pool | 478 tok/s | 1,475 tok/s | 34.62 s | 11.40 s | 15,429 MiB | 8 |
| SGLang, 24576 pool, 12 lanes | 566-572 tok/s | 1,734-1,753 tok/s | 29.2-29.5 s | 2.36-2.54 s | 15,498 MiB | 12 |

The compact kernels' end-to-end effect is the 24576 pair: 419 against 489 decode (+16.6%) on the
same binary layout, model, workload and pool. The compact kernels also help single-request decode:
149.6-149.9 tok/s against 141.9-144.0 from the pre-compact `hyv3-vec2` binary. The 24576 pool cannot
hold this workload's 12 active requests (peak 20,198 written KV tokens, peak 10 active), so it
queues; with 28672, 32768 or the 31,232-token auto pool all 12 requests fit and NInfer reaches
96-98% of the SGLang decode rate. The 16-lane runs do not raise throughput beyond the 12-lane rows:
the workload offers 24 requests and the pool admits 13 at once, so a higher `--max-concurrency`
only lengthens TTFT (p95 11.6 s against 3.3 s).
All runs finished 24/24 requests with `stop`, no OOM, and `active_kv_tokens=0` afterwards.

The current build (installed device route profile plus the K/V wide vector at compact decode
widths 9..12) replays the same 24 requests, same configuration, in 27.99-28.76 s against
29.73-29.87 s before the change (six AB/BA confirmation pairs). Two rates differ here because the
arms generate slightly different token counts: completion-token throughput (completion tokens over
client wall) is 576-591 against 556-558 tokens/s, paired +3.45% to +5.96% (median +4.00%); the
task completion rate (24 requests over the whole wall) is paired +3.57% to +6.45% (median +4.44%).
TTFT p95 is 2.09-2.14 s against 2.26-2.37 s (median -7.9%) and E2E p95 16.66-16.99 s against
17.64-17.75 s (median -4.8%). All 24 still finish with `stop`, at 483 peak pages. Its 50-sample
long-form output is byte-identical (same file hash) to the previous build's capture.

### Same-workload concurrency-8 comparison

Replaying the same 24 requests with `--concurrency 8`:

| Engine | Aggregate decode | Aggregate total | Wall | TTFT p95 | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| NInfer, 24576 pool, 8 lanes | 477.8 tok/s | 1,469 tok/s | 34.80 s | 2.37 s | 14,676 MiB |
| SGLang, 24576 pool, 8 running | 402.0 tok/s | 1,229 tok/s | 41.73 s | 1.72 s | 15,498 MiB |

SGLang's lower decode rate at 8 running requests is its own concurrency scaling; NInfer is 19%
higher at this concurrency and the same pool, while SGLang still has the lower TTFT.

### SGLang scheduling comparison

The comparison stack is the same-card WSL SGLang 1.0.0 production service (`fp8_e4m3` KV,
24,576 pooled tokens, `max_running_requests=12`, `SGLANG_GGUF_CHECK_ROUTE_BOUNDS=0`, with the
accepted structural quality exception). Its launch script sets `chunked-prefill-size=2048`,
`schedule-conservativeness=0.7`, `stream-interval=16` and `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=1024`;
`max_prefill_tokens` keeps its 16,384 default and `schedule-policy` its `fcfs` default. The radix
cache is enabled but this workload reports `cache_hit_pct=0`.

| Mechanism | SGLang production | HYV3 |
|---|---|---|
| Admission estimate | `min(max_tokens, 1024) x new-token ratio`, retractable under pressure | prompt plus the whole `max_tokens` frontier, never preempted |
| Request chunk vs pass budget | 2,048 tokens per request, up to 16,384 tokens per prefill batch | `prefill_chunk` is both: 2,048 tokens total per pass |
| Prefill/decode order | runs a prefill batch first when one is ready | default 32 decode rounds before each prefill chunk |
| Prefix reuse | radix cache | no prefix retention; context cache root only |
| Decode concurrency | 12 running requests | 12 lanes, one compact decode batch per round |

These differences explain the 24,576-token rows: SGLang fits all 12 requests at TTFT p95 2.36 s,
while HYV3 queues at p95 9.19 s and needs the 31,232-token auto pool (then 12 active, p95 2.86 s
with the default and 2.30-2.38 s with one decode round per prefill). At 8 lanes HYV3 is already 19%
higher in decode than SGLang, so the scheduler is not uniformly behind.

The useful, measured part is `--decode-rounds-per-prefill 1`: it makes the 12-lane TTFT equal to
SGLang's without a code change, and also improves 8- and 10-lane TTFT. The SGLang prefill batch
(16K total against HYV3's 2K) is a real structural difference, but on the recorded 1.4K prompts
HYV3's one-full-prompt-per-pass already keeps the GPU fed; after the one-round setting both reach
the same TTFT, so a 16K batch rewrite is not justified by this workload. Radix caching has no
measured reuse here. Priority/preemption would trade HYV3's stable completion for recomputation.

For a translation service the recommended operating point is therefore:

```
--max-concurrency 12 --max-context 20480 --kv-capacity auto --kv-headroom-mib 512
--kv-dtype int8 --prefill-chunk 2048 --decode-rounds-per-prefill 1
--default-max-tokens 1024
```

Use `--max-concurrency 8 --kv-capacity 24576` for the 8-request target. The `max_tokens` value is
part of the scheduling contract, not just an API detail: at the 31,232-token pool and the recorded
1,437-token average prompt, 1024-token outputs fit 12 requests, 2048-token outputs admit about
eight, and 4096-token outputs about five. A gateway should cap translation requests at 1024 or omit
the limit (HYV3 then derives the per-lane budget) rather than forwarding a generic 4096 default.

### Single-variable notes

- CUDA Graph on/off (INT8, 8 lanes, current build): decode 579-597 against 474-478 tok/s,
  single-request decode 149.6-149.9 against 96.6-97.9, peak VRAM 14,346 against 14,308 MiB and
  peak commit 36,522 against 37,265 MiB. The graph path is the measured default.
- Decode rounds per prefill (auto/512 pool, `--decode-rounds-per-prefill 1`): 12 lanes 561.25 and
  561.39 tok/s at TTFT p95 2.30 and 2.38 s, against the default's 555.16 tok/s at 2.86 s; 10 lanes
  516.91 tok/s at p95 1.97 s; 8 lanes 480.28 tok/s at p95 1.67 s, against the 8-lane default's
  477.8 tok/s at 2.37 s. The 12-lane rows use the same 31,232-token pool, 24/24 `stop`, peak
  active 12 and 483/488 pages.
- BF16 against INT8 (Graph, 8 lanes, before the compact kernels): decode 473 against 460,
  single-request 151 against 142; peak VRAM 14,971 against 14,239 MiB. At 12 lanes the current
  build is 393 tok/s (BF16, 24576) or 478 (BF16, 20480) against 488-489 (INT8, 24576), with the
  prompt-chunk and admission differences above.
- Prompt chunk 512 / 1024 / 2048 (before the compact kernels): 8-lane decode about 431-440 / 460 /
  460 tok/s; 4K TTFT about 790 / 640 / 575 ms. At 12 lanes, chunk 1024 measured 533.7 tok/s and
  TTFT p95 5.08 s, below chunk 2048 at 28672/32768 (549-561 tok/s, p95 3.26-3.34 s) and the auto
  pool (555 tok/s, 2.86 s); 2048 remains the measured choice.
- An intentional client disconnect during a streaming request releases the KV pages within 14 ms;
  the following request succeeds. The request counters report one failed request, which is the
  disconnect itself.

### Kernel time budget

On the pre-compact `vec2` build (55 decode steps, 91,771 kernels, `vecprof.sqlite`), routed MoE was
53.7% of GPU kernel time, D128 INT8 attention 10.8%, the shared-expert/Block-0 BF16 GEMV 10.7%,
QKV/output Q6_K and Q8_0 products with their fixups about 11.7%, and RMSNorm/RoPE/routing/logits
about 7%. The compact kernels cut the routed MoE kernel time by roughly 37%. The 2026-12-27
capture of this build (APEX-I-Compact, 8 lanes, `--cuda-graph-trace=node`) records 28,546 ms of
kernel time: Q3_K gate/up 22.6%, dense BF16 vector projections 19.6%, attention 15.5%,
prompt-chunk MMQ 14.3%, Q3_K down 11.9%, Q4_K gate/up 5.5%, router 4.3%, Q4_K down 2.9%,
other 6.2%, and the single-token MoE shape 0.6%; see the 2026-12-27 section above.

### Quality notes

- The INT8 eight-translation set is unchanged from the previous build and matches llama.cpp
  textually in six entries. The two remaining entries are semantically equivalent but differ in
  wording, as listed above.
- BF16 changes one of the eight translations: `火车七点钟发车。` against INT8's `火车七点发车。`.
  Both differ from llama.cpp's `火车七点开。`.
- The 5120-token last-word probe returned `苹果` in two BF16 runs at the 24576 pool with the
  current build. The earlier build's BF16 runs at 20480 produced `最后一个词：苹果` in two
  configurations; that configuration-dependent difference is not reproduced under the current
  default but is not explained.
- The 50-item long-form set completed 50/50 with `stop` in 190 s. Its text hashes differ from the
  previously recorded SGLang IQ2 output for 49/50 entries; those are engine-to-engine wording
  differences, not an automatic semantic score, and no per-sentence semantic adjudication was
  performed.

## Not yet verified

- The semantic quality of nine to twelve concurrent lanes has a 24-item A/B blind review from the
  2026-12-16 acceptance (first confirmation pair, one reviewer): structure passed, but both builds
  left R05 line 22 in Japanese (A 5/6 pairs, B 3/6), so semantic quality does not pass. COMET-QE is
  unavailable; the review is not a multi-annotator adjudication.
- The 4K window and the `--kv-capacity auto` pool are single unpaired guards, not paired
  measurements.
- The K/V wide branch's condition is now asserted at Program level: a route probe counts
  wide-form `gguf_project` calls, and the real-artifact test requires them at 9, 10, 11 and 12 and
  none at 8 or 13, through the eager Program and at Graph capture. This protects selection, not a
  9..12 logits baseline; the branch's own numbers remain covered by the operator oracle above.
- Prompt chunk 512 and host/disk expert residency have not been re-measured after the vector and
  compact kernel changes.
- A 50-item semantic adjudication against llama.cpp or a human reference does not exist; the
  24-item blind review above and the eight-item fixed set plus the 50-item finish/hash capture are
  the current evidence.
- The BF16 last-word difference at the 20480 pool is not explained; only the current 24576 BF16
  configuration was rechecked.
- Eight simultaneous requests at the full 20K frontier do not fit in 16 GB, and no configuration
  claims they do.
- This document records APEX-I-Mini and APEX-I-Compact load reports, the 2026-12-27 throughput
  replay and a 2026-12-31 24-request blind translation sample (see the acceptance report); it has
  no large-scale COMET or human translation-quality acceptance, and the configs remain provisional
  operating points.
- The 2026-12-31 1 MiB prefix-cache quality re-evaluation covers IQ2 12-lane only. Compact 8-lane
  has paired performance and four-run structure checks but no separate 110-question blind review;
  APEX-I-Mini has no 1 MiB performance or quality validation. The re-review's strict §6.4
  statistical gate remains No-Go (see the 2026-12-31 prefix-cache section and report).
- HYV3 has no bounded KV lease-growth mode and no separate prefill-batch budget; the output-budget
  and prefill-batch guidance above describes current behavior and candidates, not implemented
  options.
- No MTP, vision or draft model is delivered for these artifacts.
- The 2026-12-19 compact-kernel gates (`pairs <= 8` for IQ2_S gate/up and `pairs >= 96` for IQ3_S down) are compile-time constants, not device-profile entries; they have been built and measured only on `sm_120a`. The delivery check compiled the `sm_86` `ninfer_ggml_quants` library and `d128_attention.obj`, but no `sm_86` GPU ran inference. The APEX additions (Q3_K gate/up, Q3_K and IQ2_S down) were parity-checked and timed only on `sm_120a`; their single-file compile matrix now passes for `sm_60/61/70/75` on CUDA 12.8 and `sm_75/80/86/89/120a` on CUDA 13.3 (0 spill, 6144 B shared on the down kernels), but no GPU other than the 5070 Ti ran them, so their performance on those cards is unmeasured.
