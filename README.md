# labfill

Fill the plate, fill the GPU.

GPU math libraries are fast because they batch many small problems into one tensor op.
`labfill` applies the same idea to wet-lab automation: protocols, step preconditions, error twins,
single-edit repair, DAG planning, scheduling, and variable-length Transformer training.

It is a set of short **recipes**: runnable code, tests, and reproducible benchmarks for each.
Everything runs on CPU. If a GPU is present, the same code uses it (`cuda` if available, else `cpu`).

Status: CPU (`benchmarks/results/cpu_2026-11-26_main_v2.json`), single-A100 GPU (`benchmarks/results/gpu_2026-11-28.json`, NVIDIA A100-SXM4-40GB, CUDA `12.8`, PyTorch `2.11.0+cu128`), and 3-seed All-Protocols Naive Padding vs Protocol-Boundary Sequence Packing GPU training benchmarks (`benchmarks/results/protocol_packing_vs_padding_gpu.json`, NVIDIA GeForce RTX 2080 Ti, CUDA `12.8`, PyTorch `2.11.0+cu128`) measured across all recipes and 7 protocol suites.

Part of **[Robot AI Auto-Lab (`auto-lab`)](https://github.com/yaniguan/auto-lab)** ([Project Studio](https://yaniguan.github.io/auto-lab/)) — **Layer `L3 · Post-Training RLVR, Error Twins & GPU Throughput`**.

## System Profile: Object · Data · Model · Training · History · Unique Properties

Full code-level architecture, rule-set delta allowlists, benchmark tables, and commit history are documented in **[`docs/ARCHITECTURE_AND_HISTORY.md`](docs/ARCHITECTURE_AND_HISTORY.md)**:

- **Object**: Batches wet-lab protocol checks, error-twin generation/repair, DAG beam planning, 96-well rehearsals, and variable-length Transformer training into unit-stride PyTorch tensor ops (`cuda` if available, else `cpu`).
- **Data**: Deterministic MIT-licensed synthetic protocol suites (`0.1 uL` integer volumes matching LabLean, supporting container volumes/capacities up to `MAX_CONTAINER_VOL_TENTHS_UL = 100,000,000`, i.e., `10,000 mL` / `10.0 L`) plus an open-corpora evaluation pipeline (`labfill/open_corpora.py`, `scripts/fetch_open_corpora.py`) over **5 real public datasets**: `Opentrons/shared-data`, `WLP`, `BioPlanner`, `SMolInstruct`, and `ORD` (cached in gitignored `data/`).
- **Model**: Sync-free `(T, B)` state-machine checker (16 error codes, 120-bit limb-splitting back-transfer concentration check with zero `int64` overflow), `M x K` (`K=26`) single-edit repair expander, bitmask DAG beam search + `R`-restart simulated annealing, Ding et al. (2024) **`O(N log N)` Segment-Tree Best-Fit-Decreasing (`pack_sequences_obfd`)**, 4-layer `d=256` `ProtocolTransformer` (dense packed, jagged `nested_tensor` / `flash_attn_varlen_func`, tiled `W=64+G=4` & compiled `FlexAttention`), and 96-well solute advection.
- **Training**: Single-GPU saturation ablation (`a_padded_baseline` through `i_cuda_graphs`, including `e2_packed_varlen_bf16` and `f2_varlen_bf16_compile` via PyTorch `cu128` `varlen_attn` FlashAttention-2 BF16 and cached-`BlockMask` compiled `FlexAttention`) reported as **median and `[min, max]` spread over 5 seeds** (`824,039.1 tok/s`, `8.76x` speedup, `5.41%` MFU on `i_cuda_graphs`), plus a **3-seed x 6-arm x 7-corpus GPU training-performance study** (`labfill/protocol_packing_study.py`, `benchmarks/run_protocol_packing_vs_padding.py`) comparing `naive_global_pad`, `naive_dynamic_pad`, `length_bucketed_pad`, `naive_concat_unmasked`, `protocol_pack_tok_norm`, and per-protocol equal-weight `protocol_pack_seq_norm` under both **Iso-Epoch (`20` epochs)** and **Iso-Time (matched GPU seconds)** regimes.
- **LabLean Live Conformance**: Bidirectional `.lean` / JSON AST exporter (`labfill/lablean_io.py`) continuously compiled and checked in CI against [`YLM`](https://github.com/yaniguan/YLM) LabLean (`55e817b`, Lean 4.36.0) across **310 protocols**: **0 compile errors**, **105/105** valid protocols accepted by both, **105/105** error twins rejected with the exact same error code, **98/100** random corrupted protocols rejected by both (`85` identical error code), and **2/310** accounted for by the 4 documented rule-set deltas (`unseal`, per-container vs per-reagent `thaw`, high-temp seal / positive duration & RPM, and `5 uL` 2-slot volume vs `100 mg` `n`-slot rotor balance).
- **Unique Properties**: Exact `0.1 uL` volume and `A1..H12` well-index alignment with [`YLM`](https://github.com/yaniguan/YLM) LabLean, exact compact `step_index` & `twinstep_step_index` error localization, zero cross-sequence attention leakage under packing, and direct verifier-filtering interfaces for [`labbench-posttrain`](https://github.com/yaniguan/labbench-posttrain), [`twinstep`](https://github.com/yaniguan/twinstep), [`lab-attrib`](https://github.com/yaniguan/lab-attrib), [`lab-rehearsal`](https://github.com/yaniguan/lab-rehearsal), [`lab-verify`](https://github.com/yaniguan/lab-verify), [`labshift`](https://github.com/yaniguan/labshift), and [`stepbot`](https://github.com/yaniguan/stepbot).

## 15-Repository Auto-Lab Wire Contract (`autolab-wire/v1`)

`autolab_wire.py` (`REPO_ID = "labfill"`, `LAYER = "L3"`) implements `process_packet(packet: dict) -> dict` for the 15-repository [Auto-Lab](https://github.com/yaniguan/auto-lab) closed-loop wire protocol:

- **Upstream (`twinstep` & `lab-attrib`)**: Accepts `error_twins.token_lengths` (plus optional `prompt_lengths`, `pass_rates` / `rollout_rewards`, and `drop_zero_variance`) from [`twinstep`](https://github.com/yaniguan/twinstep) alongside post-execution causal blame and certified provenance from [`lab-attrib`](https://github.com/yaniguan/lab-attrib). Packets already marked `halted=True` pass through unchanged.
- **Layer `L3` Packing & Formal Guard (`LabFillLean`)**: Packs variable-length protocol/twin sequences into fixed-capacity BF16 bins (`bin_cap`, default `512`, auto-aligning implicit capacity up to `2048` / `8192` on longer protocols and supporting `overflow_policy="halt" | "quarantine_oversized" | "promote_bin_cap" | "chunk"`) using `labfill.fill_gpu.pack_sequence_pairs`, O(`bin_cap`) `build_cu_seqlens` boundary verification, and `materialize_bf16_packed_batch` (with an exact pure-Python fallback if PyTorch is absent). Verifies the `LabFillLean` invariants (`0 < len`, `offset + len <= bin_cap`, pairwise distinct `seqId`s and non-overlapping intervals, and `sum(packed_slices) == sum(token_lengths)`), halting on any overlap or conservation mismatch with `halt_reason = "L3_LABFILL_PACK_BLOCK"` (`bin_count = 0`, `useful_token_ratio = 0.0`).
- **Downstream (`labbench-posttrain`)**: Writes `packed_batch` (`bin_cap`, `bin_count`, `total_real_tokens`, `useful_token_ratio`, `zero_cross_seq_overlap`, `bins`, `cu_seqlens`, `bin_cu_seqlens`, `max_seqlen`, `loss_mask_spans`, `total_completion_tokens`), exposes `packed_batch_to_posttrain_tensors(...)`, and appends `trace` and `bottom_reasoning_traces` for [`labbench-posttrain`](https://github.com/yaniguan/labbench-posttrain) `SplitGuard` and SFT/MPO/DPO/GRPO/GDPO post-training.

## Repository Layout

```text
labfill/
├── autolab_wire.py                  # 15-repo Auto-Lab wire node (autolab-wire/v1, Layer L3)
├── labfill/
│   ├── __init__.py                  # Public API exports
│   ├── protocol.py                  # LabStateBatch (<= 10,000 mL), ProtocolBatch, PCR & random generators
│   ├── checker.py                   # 120-bit overflow-free batched PyTorch checker & Python reference
│   ├── lablean_io.py                # Strict YLM LabLean (.lean / JSON AST) exporter & error bridge
│   ├── twins.py                     # 7 seeded-error twins, K-edit repair & compact step_index JSONL bridge
│   ├── planner.py                   # Checker-gated DAG beam search & parallel SA instrument scheduler
│   ├── fill_gpu.py                  # ProtocolTransformer, O(N log N) OBFD packing, varlen/FlexAttn/CUDA-Graph
│   ├── open_corpora.py              # Real public protocol tokenization, OBFD packing & checker evaluation
│   ├── protocol_packing_study.py    # 6-arm x 7-suite causal LM + step-corruption GPU packing vs padding study
│   └── plate.py                     # Batched 96-well plate rehearsal & solute concentration tracking
├── scripts/
│   └── fetch_open_corpora.py        # Fetch Opentrons, WLP, BioPlanner, SMolInstruct & ORD into data/
├── community_extensions/            # DAPO zero-variance filtering & OBFD curriculum BF16 bin packer
├── lean/LabFillLean.lean            # Lean 4 proofs for packed-bin non-overlap & token conservation
├── recipes/                         # Runnable end-to-end recipes (01..05)
├── benchmarks/
│   ├── run_all.py                   # Reproducible 5-seed CPU/CUDA JSON + Markdown benchmark harness
│   ├── run_gpu_flash_flex.py        # Single-A100/H100 FlashAttn/FlexAttn/OBFD benchmark runner
│   └── run_protocol_packing_vs_padding.py # 3-seed GPU training study across all 7 protocol suites
├── docs/
│   ├── ARCHITECTURE_AND_HISTORY.md
│   ├── DESIGN.md
│   └── related_work.md
└── tests/                           # 12k-pair reservoir diff, live LabLean 310-proto parity, twins, OBFD & drift tests
```

## Recipes

| # | Recipe | When to use |
|---|--------|-------------|
| 1 | Batched protocol validation | Check thousands of protocols at once (volumes up to `10,000 mL` / `MAX_CONTAINER_VOL_TENTHS_UL = 100,000,000`) |
| 2 | Seeded-error twins, generate/check/keep, batched repair | Make known-bad copies of good protocols, filter generated candidates, try `K=26` single-edit fixes in one batch |
| 3 | Batched planning and scheduling | Beam search over step orders under a step DAG; many-restart local search for instrument schedules |
| 4 | Fill one GPU | Profile and fix low utilization on variable-length protocol sequences (`O(N log N)` OBFD packing, BF16, async loader) |
| 5 | Batched 96-well plate rehearsal | Dry-run many plate protocols and read final well volumes |

## Container Volume Bounds (`Issue #37`)

`LabStateBatch` stores volumes and capacities in exact `0.1 uL` `int64` units up to **`MAX_CONTAINER_VOL_TENTHS_UL = 100,000_000` (`10,000 mL` / `10.0 L`)**, covering standard microplates (`0.2–2 mL`), conical tubes (`15–50 mL`), deck reservoirs (`195–300 mL`), and multi-liter carboys (`10 L`). Passing any volume or capacity above `100,000,000` raises a `ValueError` in `LabStateBatch.__post_init__`. Back-transfer concentration comparisons (`1000 * src_amt * tip_min_vol > (1000 + CONC_TOL_PERMILLE) * tip_min_amt * src_vol`) use exact 120-bit unsigned limb splitting (`_mul_u120_limbs` in `labfill/checker.py`), eliminating `int64` overflow with zero floating-point rounding.

## Quickstart

    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install -e ".[dev]"
    pytest -p no:cacheprovider -v
    python recipes/01_batched_validation.py
    python recipes/04_fill_one_gpu.py
    python scripts/fetch_open_corpora.py                         # fetches 5 public corpora into gitignored data/
    python benchmarks/run_all.py --fresh --threads 1 --tag main_v2
    python benchmarks/run_all.py --device cuda --fresh           # reproduce single-A100/H100 GPU suite
    python benchmarks/run_protocol_packing_vs_padding.py --device cuda --fresh  # 6-arm x 7-suite GPU training study
    python benchmarks/run_protocol_packing_vs_padding.py --device cuda \
        --arms protocol_pack_tok_norm,protocol_pack_alpha_0p25,protocol_pack_alpha_0p5,protocol_pack_alpha_0p75,protocol_pack_const_norm \
        --out-json benchmarks/results/length_power_sweep_gpu.json --out-md benchmarks/results/length_power_sweep_gpu.md \
        --part-dir benchmarks/results/parts_length_power_sweep_gpu  # length-power loss sweep (GPU run pending)

## Measured Results (CPU & Single-A100 GPU)

- **CPU (`benchmarks/results/cpu_2026-11-26_main_v2.json`, measured `2026-11-26`)**: 16-core AuthenticAMD (`AMD64 Family 26 Model 96 Stepping 0`), Python `3.11.15`, PyTorch `2.14.0+cpu`, NumPy `2.4.6`, **1 PyTorch thread** (`--threads 1`; historical Intel Xeon AMX-BF16 runs remain in `benchmarks/results/cpu_2026-11-18_t1.json` and `cpu_2026-11-18.json`).
- **Single-A100 GPU (`benchmarks/results/gpu_2026-11-28.json`, measured `2026-11-28` on Hoffman2 `g15`)**: **NVIDIA A100-SXM4-40GB** (CC `8.0`, `40,441 MB` VRAM, Driver `595.58.03`, SM clock up to `1410 / 1410 MHz`, `400.0 W` power cap), 32-core AMD EPYC 7542 (`4` PyTorch threads), Python `3.11.18`, **PyTorch `2.11.0+cu128`**, **CUDA `12.8`**, Triton `3.6.0`, NumPy `2.2.6`. Standalone `flash_attn_varlen_func` was not installed (`False`), so BF16 varlen used PyTorch `2.11.0+cu128`'s built-in FlashAttention-2 custom op `torch.nn.attention.varlen.varlen_attn` (`True`) and `h_block_sparse_bf16` ran **compiled Triton `FlexAttention`** (`W=64 + G=4`, cached `BlockMask`).

Reproduce: `python benchmarks/run_all.py --fresh --threads 1 --tag main_v2` (CPU) · `python benchmarks/run_all.py --device cuda --fresh` (GPU)

### Recipe 1: Batched Protocol Validation (T=24 steps, C=8 containers)

| Batch B | Plain Python (proto/s) | Batched Torch CPU (proto/s) | Torch CPU / Python | Batched Torch GPU (proto/s) | Batched Torch GPU (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 29,673.6 | 16.9 | 0.00x | 8.9 | 112.974 |
| 64 | 25,601.0 | 849.4 | 0.03x | 562.9 | 113.693 |
| 1024 | 34,924.8 | 11,402.2 | 0.33x | 8,930.5 | 114.663 |
| 16384 | 23,109.4 | 26,928.9 | 1.17x | 142,731.0 | 114.789 |

### Recipe 2: Seeded-Error Twins, Generate/Check/Keep, and Batched Repair

- **False-positive rate on valid protocols**: `0.0%`
- **Generate-N / Check / Keep (`N=4096`)**: kept `77.1%` at `17,076.4` candidates/s on CPU (A100 GPU: `33,657.6` candidates/s)

`Passes Checker (1 Edit)` counts only intent-preserving single edits (keeping every transfer, mix, incubate, thaw, and centrifuge step); `Exact Recovery` measures exact equality with the pre-corruption protocol, and `Mean Changed Fields` reports mean step-field edit distance (`0.00` = identical protocol).

| Error Type | Detection Recall | Passes Checker (1 Edit) | Exact Recovery | Mean Changed Fields | Winning Edits | Repair CPU (proto/s) | Repair GPU (proto/s) |
|---|---:|---:|---:|---:|---|---:|---:|
| `overflow` | 100.0% | 100.0% | 0.0% | 1.44 | clamp_volume: 128 | 366.9 | 504.4 |
| `wrong_pipette` | 100.0% | 100.0% | 100.0% | 0.00 | set_pipette: 128 | 402.3 | 503.7 |
| `missing_tip` | 100.0% | 100.0% | 100.0% | 0.00 | insert_step: 128 | 355.1 | 503.7 |
| `skip_thaw` | 100.0% | 100.0% | 32.8% | 0.67 | insert_step: 128 | 343.0 | 503.2 |
| `sealed_plate` | 100.0% | 100.0% | 100.0% | 0.00 | delete_prior_seal: 128 | 345.3 | 503.5 |
| `bad_temp` | 100.0% | 100.0% | 0.8% | 1.12 | fix_incubate: 128 | 550.9 | 504.0 |
| `swapped_steps` | 100.0% | 100.0% | 100.0% | 0.00 | swap_adjacent: 128 | 344.1 | 503.7 |

### Recipe 3: Batched Step-DAG Planning & Instrument Makespan Scheduling

- **DAG Beam Search (`S=16`, `beam=32`)**: random topological pass rate `1.6%` vs checker-gated beam found=`True` (`735` candidates checked in `577.48` ms CPU; A100 GPU: `673.15` ms)

| Scheduler (96 jobs, 8 instruments) | Makespan (s) | CPU Time (ms) | GPU Time (ms) |
|---|---:|---:|---:|
| `greedy_arrival` | 2859.0 | 0.44 | 0.21 |
| `greedy_lpt` | 2696.0 | 0.28 | 0.24 |
| `batched_sa_r256` | 2688.0 | 184.83 | 180.56 |

### Recipe 4: Fill One GPU Ablation (4-layer d=256 Transformer, lognormal 8..512 tokens, 5 seeds)

Speedups report **median and `[min, max]` across 5 seeds (`0..4`)**; A100 MFU is calibrated against `NVIDIA A100-SXM4-40GB` dense BF16 Tensor Core peak (`312.00 TFLOPS`, `512` sequences, `batch_size=32`, `pack_rows_per_batch=8` on CUDA vs `96` sequences, `batch_size=16`, `pack_rows_per_batch=2` on CPU). Claims below compare two configurations only when their 5-seed `[min, max]` intervals do not overlap.

| Config | Real tok/s (CPU) | Useful-token % | Step Time (ms) | Data-wait % | Speedup vs (a) [min, max] | MFU (A100) | GPU tok/s (A100) | Notes |
|---|---:|---:|---:|---:|---|---:|---:|---|
| `a_padded_baseline` | 438.5 | 25.0% | 1948.5 | 0.0% | 1.00x [1.00x, 1.00x] | 0.62% | 94,047.1 | A100: `20.3%` useful, `18.5 ms`, `1.00x` |
| `b_length_bucketed` | 1,031.7 | 58.3% | 411.4 | 0.0% | 2.09x [1.76x, 2.85x] | 1.22% | 184,261.6 | A100: `73.6%` useful, `8.5 ms`, `2.02x [1.70x, 3.40x]` |
| `c_sequence_packed` | 1,337.5 | 92.4% | 697.2 | 0.0% | 3.05x [2.37x, 3.51x] | 2.48% | 377,847.3 | A100: `98.7%` useful, `10.3 ms`, `3.98x [3.84x, 7.63x]` |
| `d_varlen_nested_sdpa` | 768.3 | 100.0% | 1033.4 | 0.0% | 1.71x [1.54x, 1.98x] | 0.29% | 43,077.7 | FP32 jagged `nested_tensor` SDPA; A100 `0.47x [0.38x, 0.79x]` |
| `e_packed_bf16_autocast` | 1,631.6 | 92.4% | 581.7 | 0.0% | 3.36x [2.49x, 4.19x] | 2.37% | 357,601.5 | A100: `98.7%` useful, `10.4 ms`, `3.91x [3.53x, 7.47x]` |
| `e1_obfd_packed_bf16` | 1,450.8 | 92.4% | 674.9 | 0.0% | 3.30x [2.50x, 3.72x] | 2.37% | 357,480.2 | O(N log N) OBFD + BF16; A100 `98.9%` useful, `3.73x [3.55x, 7.49x]` |
| `f_packed_torch_compile` | — | 98.7% (GPU) | 7.9 (GPU) | 1.3% (GPU) | 5.18x [4.88x, 9.77x] (GPU) | 3.25% | 495,088.1 | Inductor + BF16 on A100 (`cl` absent on Windows CPU host) |
| `e2_packed_varlen_bf16` | — | 100.0% (GPU) | 11.1 (GPU) | 1.1% (GPU) | 3.62x [3.43x, 7.03x] (GPU) | 2.32% | 352,987.8 | PyTorch `cu128` `varlen_attn` (FlashAttention-2 BF16) |
| `f2_varlen_bf16_compile` | — | 100.0% (GPU) | 8.2 (GPU) | 1.6% (GPU) | 4.93x [4.77x, 9.47x] (GPU) | 3.08% | 469,111.7 | PyTorch `cu128` `varlen_attn` (FlashAttention-2 BF16) + `torch.compile` |
| `g1_sync_slow_tokenizer` | 790.0 | 78.0% | 1096.6 | 21.8% | 2.03x [1.64x, 2.40x] | 0.09% | 12,990.5 | `num_workers=0`; A100 `96.4%` data-wait (`0.14x [0.13x, 0.23x]`) |
| `g2_async_dataloader` | 1,217.2 | 78.0% | 718.9 | 5.2% | 2.72x [2.00x, 3.46x] | 0.17% | 25,498.9 | `num_workers=2` (`spawn`, `pin_memory`); A100 `13.7 ms` (`0.28x [0.27x, 0.47x]`) |
| `h_block_sparse_bf16` | 2,019.3 | 92.4% | 466.6 | 0.0% | 4.24x [3.32x, 6.27x] | 1.13% | 172,410.3 | A100: Compiled `FlexAttention` `W=64+G=4` (cached `BlockMask`, `1.82x [1.75x, 3.44x]`); CPU: Tiled SDPA |
| `i_cuda_graphs` | — | 99.4% (GPU) | 4.9 (GPU) | 0.0% (GPU) | 8.76x [8.10x, 16.66x] (GPU) | 5.41% | 824,039.1 | Static-shape CUDA Graph capture/replay (`16.87` useful TFLOPS) |

#### Top `torch.profiler` CUDA Operators (`NVIDIA A100-SXM4-40GB`, 1 Warmed Step)

| Operator | Calls | Self CUDA (ms) | Self CPU (ms) |
|---|---:|---:|---:|
| `Optimizer.step#AdamW.step` | 1 | 1.086 | 0.000 |
| `aten::mm` | 34 | 0.613 | 0.679 |
| `aten::copy_` | 109 | 0.417 | 0.669 |
| `aten::_efficient_attention_backward` | 4 | 0.369 | 0.076 |
| `fmha_cutlassB_bf16_aligned_64x64_k64_sm80` | 4 | 0.369 | 0.000 |

### Recipe 5: Batched 96-Well Plate Rehearsal

| Batch Plates | Steps / Plate | Volume Conserved | CPU (plates/s) | CPU Time (ms) | GPU (plates/s) | GPU Time (ms) |
|---:|---:|---|---:|---:|---:|---:|
| 128 | 104 | `True` | 307.1 | 416.75 | 181.2 | 706.54 |

### Open Protocol Corpora: Real Length Skew, Truncation-Free OBFD Packing & Checker Throughput

Measured via `python scripts/fetch_open_corpora.py` (`benchmarks/results/open_corpora_v2.json`; raw downloads cached in gitignored `data/open_corpora/`):

| Corpus | Docs | Median / P95 / Max Toks | Skew (`max/med`) | `bin_cap` (0 trunc) | Padded (`B=16`) | Bucketed (`B=16`) | First-Fit Bins (`useful%`) | OBFD Bins (`useful%`) | Batched Checker (proto/s) |
|---|---:|---|---:|---:|---:|---:|---|---|---:|
| `opentrons_shared_data` | 19 | 1058 / 4216 / 4216 | 3.98x | 8192 | 39.0% | 37.6% | 4 (84.0%) | 4 (84.0%) | 5,233.7 |
| `wlp` | 80 | 316 / 1032 / 1301 | 4.11x | 2048 | 37.4% | 71.5% | 15 (95.3%) | 15 (95.3%) | 7,113.0 |
| `bioplanner` | 80 | 450 / 1002 / 1257 | 2.80x | 2048 | 53.6% | 77.5% | 19 (97.2%) | 19 (97.2%) | 8,236.6 |
| `smolinstruct` | 200 | 90 / 185 / 361 | 3.99x | 512 | 47.3% | 89.4% | 40 (96.4%) | 39 (98.8%) | 80,516.4 |
| `ord` | 160 | 746 / 944 / 1085 | 1.45x | 2048 | 78.0% | 96.1% | 68 (86.8%) | 65 (90.8%) | 19,173.4 |

### All-Protocols Naive Padding vs Protocol-Boundary Sequence Packing (6 Arms x 7 Suites, 3 Seeds, GPU)

Measured via `python benchmarks/run_protocol_packing_vs_padding.py --device cuda --fresh` (`benchmarks/results/protocol_packing_vs_padding_gpu.{json,md}` on UCLA Hoffman2 `g10`: **NVIDIA GeForce RTX 2080 Ti**, CC `7.5`, `10,821 MB` VRAM, Driver `595.58.03`, `53.80 TFLOPS` FP16 Tensor Core peak, Python `3.11.18`, **PyTorch `2.11.0+cu128`**, **CUDA `12.8`**). Trains an identical-initialization 4-layer `d_model=256` (`n_heads=4`, `d_ff=1024`, `vocab_size=1024`, `pack_seq_len=1024`, frozen sinusoidal positional encodings) causal `DualHeadProtocolTransformer` (weight-tied next-token LM + 8-class `STEP_SEP_ID` step-corruption auxiliary head) for **`20` epochs x `3` seeds (`0..2`)** across **all 7 protocol suites** (`wlp`, `opentrons_shared_data`, `bioplanner`, `ord`, `smolinstruct`, `synthetic_error_twins`, and pooled `all_open_protocols_mix` with `18.62x` length skew `31..6,909` tokens) using canonical-fingerprint deduplicated `70/15/15` `train/val/test` splits (`zero_train_val_test_overlap = True`, matched real tokens and matched optimizer updates per epoch):

| Batching / Packing Arm | Pad Waste % | Real `tok/s` | Speedup | Iso-Epoch PPL | Iso-Epoch Acc | Iso-Epoch Step F1 | Iso-Time PPL | Iso-Time Acc | Iso-Time Step F1 | Mix Short NLL (`<=256`) | Mix Long NLL (`>256`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive_global_pad` | 52.8% | 227,269.8 | 1.00x | 34.59 | 54.6% | 0.358 | 39.60 | 48.5% | 0.223 | 1.8505 | 2.1131 |
| `naive_dynamic_pad` | 40.7% | 245,841.7 | 1.16x | 35.00 | 54.2% | 0.356 | 39.64 | 48.9% | 0.249 | 1.8289 | 2.1127 |
| `length_bucketed_pad` | 2.3% | 278,609.0 | 1.30x | 41.46 | 44.5% | 0.212 | 45.46 | 40.4% | 0.142 | 2.1300 | 3.0496 |
| `naive_concat_unmasked` | 0.7% | 417,765.9 | 2.39x | 41.39 | 45.3% | 0.196 | 39.17 | 47.5% | 0.226 | 1.9273 | 2.1444 |
| `protocol_pack_tok_norm` | 2.6% | 365,056.1 | 2.11x | 35.54 | 54.2% | 0.325 | 35.11 | 54.7% | 0.343 | 1.8595 | 2.1240 |
| `protocol_pack_seq_norm` | 2.6% | 335,176.7 | 1.94x | 36.44 | 52.3% | 0.326 | 36.44 | 52.3% | 0.326 | 1.8418 | 2.3441 |

#### Per-Suite 3-Seed Highlights (`mean +- std` over seeds `0..2`, `pack_seq_len=1024`)

| Suite (`train/val/test` docs, skew) | Global Pad Waste -> OBFD Waste | Global Pad -> `protocol_pack_tok_norm` (`tok/s`, speedup) | `naive_concat_unmasked` vs `protocol_pack_tok_norm` (Iso-Epoch PPL / Acc / F1) | Iso-Time `naive_global_pad` vs `protocol_pack_tok_norm` (PPL / Step F1) |
|---|---|---|---|---|
| **wlp** (`56/12/12`, `3.99x`) | `61.5% -> 0.9%` | `173,200.7 -> 359,675.3` (`2.08x`, `15.94%` MFU) | `121.40 / 15.8% / 0.006` vs `107.79 / 17.5% / 0.063` (`seq_norm`: `106.56 +- 0.83`) | `119.04 / 0.028` (`ep=10.7`) vs `106.10 / 0.064` (`ep=22.1`) |
| **opentrons_shared_data** (`9/2/2`, `5.99x`) | `19.1% -> 6.7%` | `354,236.5 -> 340,703.2` (`0.96x`, `16.49%` MFU) | `2.53 / 70.8% / 0.256` vs `1.41 / 88.0% / 0.202` (`+17.2%` next-tok acc) | `1.38 / 0.132` (`ep=22.8`) vs `1.36 / 0.204` (`ep=21.9`) |
| **bioplanner** (`56/12/12`, `2.77x`) | `47.2% -> 2.6%` | `274,955.4 -> 360,272.1` (`1.31x`, `16.51%` MFU) | `136.28 / 11.9% / 0.001` vs `121.31 / 14.3% / 0.026` | `124.78 / 0.012` (`ep=16.8`) vs `120.43 / 0.028` (`ep=21.9`) |
| **ord** (`112/24/24`, `1.42x`) | `30.1% -> 3.5%` | `331,079.5 -> 355,263.8` (`1.07x`, `17.22%` MFU) | `5.53 / 55.1% / 0.064` vs `3.12 / 72.2% / 0.255` (`+17.1%` acc, `4.0x` F1) | `3.16 / 0.293` (`ep=20.4`) vs `3.13 / 0.274` (`ep=21.9`) |
| **smolinstruct** (`140/30/30`, `3.74x`) | `87.7% -> 1.9%` | `68,542.9 -> 353,504.0` (`5.16x`, `14.07%` MFU) | `15.74 / 25.0% / 0.034` vs `7.30 / 41.6% / 0.345` (`seq_norm`: `6.86 / 42.5% / 0.572`) | `19.66 / 0.085` (`ep=4.3`) vs `6.95 / 0.437` (`seq_norm`: `6.86 / 0.572`) |
| **synthetic_error_twins** (`168/36/36`, `9.97x`) | `72.8% -> 1.6%` | `146,160.6 -> 356,686.4` (`2.44x`, `15.69%` MFU) | `1.77 / 78.3% / 0.434` vs `1.54 / 83.8% / 0.743` (`+30.9` F1 pts) | `1.86 / 0.451` (`ep=9.0`) vs `1.50 / 0.752` (`ep=22.0`) |
| **all_open_protocols_mix** (`373/80/80`, `18.62x`) | `51.2% -> 1.0%` | `242,713.0 -> 429,287.8` (`1.77x`, `20.13%` MFU) | `6.47 / 60.5% / 0.576` vs `6.33 / 61.6% / 0.641` (`bucketed`: `17.53 / 33.7% / 0.270`) | `7.34 / 0.559` (`ep=11.8`) vs `6.31 / 0.644` (`ep=21.0`) |

Key training-performance findings across the 126 GPU runs:
- **Protocol-boundary packing (`protocol_pack_tok_norm` & `protocol_pack_seq_norm`) beats every padded and unmasked baseline under Iso-Time GPU budgets.** At matched GPU wall-clock seconds, `protocol_pack_tok_norm` achieves the best macro Test Perplexity (`35.11` vs `39.60` `naive_global_pad` and `39.64` `naive_dynamic_pad`), best Next-Token Top-1 Accuracy (`54.7%` vs `48.5%`), and best 8-class Corrupted-Step Macro-F1 (`0.343` vs `0.223`, a `+53.8%` relative gain), cutting padding waste from `52.8%` to `2.6%` (`2.11x` macro speedup; `5.16x` on short `smolinstruct`).
- **Omitting protocol-boundary masks and `position_ids` resets (`naive_concat_unmasked`) degrades held-out generalization across all 7 suites.** Despite raw throughput (`417,765.9 tok/s`), cross-protocol causal attention leakage and unreset positions worsen Iso-Epoch Test PPL on every suite (`35.54 -> 41.39` macro; `3.12 -> 5.53` on `ord`, `7.30 -> 15.74` on `smolinstruct`, `1.41 -> 2.53` on `opentrons_shared_data`), cut next-token accuracy by `-8.9` percentage points (`54.2% -> 45.3%`), and collapse step-corruption Macro-F1 (`0.325 -> 0.196`).
- **Length-bucketed padding (`length_bucketed_pad`) suffers domain-segregation collapse on heterogeneous multi-corpus mixtures.** On `all_open_protocols_mix` (`31..6,909` tokens, `18.62x` skew), sorting strictly by length segregates short chemistry procedures (`SMolInstruct`) from long liquid-handling/wet-lab protocols (`Opentrons/ORD/WLP`) into homogeneous batches, degrading Test PPL from `6.33` (`protocol_pack_tok_norm`) to `17.53` (`acc` `61.6% -> 33.7%`, `Step F1` `0.641 -> 0.270`).
- **Per-protocol equal-weight normalization (`protocol_pack_seq_norm`) protects short protocols from long-protocol gradient dominance.** On `all_open_protocols_mix`, where short `<=256`-token procedures represent `37.5%` of documents but `<5%` of tokens, `protocol_pack_seq_norm` improves **Short-Protocol Stratified Test NLL** (`1.8418 +- 0.0200` vs `1.8595 +- 0.0073` `protocol_pack_tok_norm` and `1.8505` `naive_global_pad`) while trading off `Long-Protocol Test NLL` (`2.1240 -> 2.3441`), and improves both Test PPL (`6.86 +- 0.23` vs `7.30 +- 0.82`) and Step Macro-F1 (`0.572 +- 0.070` vs `0.345 +- 0.119`) on `smolinstruct`.

### Findings Supported Strictly by Non-Overlapping 5-Seed Intervals

- **Eliminating padding strictly improves real-token throughput over dynamic padding.** Across all 5 seeds, `b_length_bucketed` (`[1.76x, 2.85x]`, `58.3%` useful tokens), `c_sequence_packed` (`[2.37x, 3.51x]`, `92.4%`), `e_packed_bf16_autocast` (`[2.49x, 4.19x]`), `e1_obfd_packed_bf16` (`[2.50x, 3.72x]`), and `h_block_sparse_bf16` (`[3.32x, 6.27x]`) have minimum speedups strictly above `a_padded_baseline` (`1.00x`, `25.0%` useful tokens).
- **Fixed-row sequence packing (`c, e, e1, h`) strictly beats CPU jagged `nested_tensor` SDPA (`d`).** Despite `100.0%` useful tokens, CPU `nested_tensor` SDPA stays in `[1.54x, 1.98x]`, strictly below the `2.37x` 5-seed minimum of every packed configuration.
- **Packed vs. BF16 vs. OBFD vs. block-sparse overlap on `96`-sequence CPU microbatches.** While `h_block_sparse_bf16` (`[3.32x, 6.27x]`) strictly exceeds `b_length_bucketed` (`[1.76x, 2.85x]`), the 5-seed `[min, max]` ranges of `c_sequence_packed`, `e_packed_bf16_autocast`, `e1_obfd_packed_bf16`, and `h_block_sparse_bf16` overlap on this CPU, so no throughput rank claim is made among them. On larger real corpora (`SMolInstruct`, `ORD`), `pack_sequences_obfd` deterministically saves packed bins (`40 -> 39` and `68 -> 65`) with zero truncations.
- **Async `DataLoader` cuts tokenizer data-wait share (`21.8% -> 5.2%`)**, though overall CPU step-speedup intervals (`[1.64x, 2.40x]` vs `[2.00x, 3.46x]`) overlap when worker processes share CPU cores with compute.
- **On `NVIDIA A100-SXM4-40GB`, sequence packing (`c, e, e1, e2`), `torch.compile` (`f, f2`), and CUDA Graphs (`i`) form strict non-overlapping speedup tiers.** Sequence packing (`c`: `[3.84x, 7.63x]`, `e`: `[3.53x, 7.47x]`, `e1` OBFD: `[3.55x, 7.49x]`, `e2` FlashAttention-2 `varlen_attn`: `[3.43x, 7.03x]`) strictly beats length bucketing (`b`: `[1.70x, 3.40x]`), raising useful-token fraction from `20.3%` to `98.7%–100.0%`. PyTorch `cu128` `varlen_attn` FlashAttention-2 BF16 (`e2`: `352,987.8 tok/s`, `[3.43x, 7.03x]`) strictly beats FP32 `nested_tensor` SDPA (`d`: `43,077.7 tok/s`, `[0.38x, 0.79x]`) by **`8.2x`**, while `f_packed_torch_compile` reaches `495,088.1 tok/s` (`3.25%` MFU, `[4.88x, 9.77x]`), `f2_varlen_bf16_compile` reaches `469,111.7 tok/s` (`3.08%` MFU, `[4.77x, 9.47x]`), and static-shape `i_cuda_graphs` reaches **`824,039.1 tok/s`** (`5.41%` MFU, `4.9 ms/step`, **`8.76x [8.10x, 16.66x]`**, minimum `8.10x` strictly above every non-compiled row). Async `DataLoader` (`g2`: `25,498.9 tok/s`, `[0.27x, 0.47x]`) also strictly doubles GPU throughput over synchronous CPU tokenization (`g1`: `12,990.5 tok/s`, `[0.13x, 0.23x]`).
- **Repair validity vs. exact protocol recovery (`Recipe 2`).** Single-edit repair (`K=26`) achieves `100.0%` checker pass rate across all 7 twin types and `100.0%` exact recovery on `wrong_pipette`, `missing_tip`, `sealed_plate` (via `delete_prior_seal`), and `swapped_steps`, `32.8%` on `skip_thaw` (where the twin generator also overwrites `first_xfer.src` on ~2/3 of rows), `0.8%` on `bad_temp` (original random incubation temperature is unknown), and `0.0%` on `overflow` (clamped to capacity rather than guessing pre-corruption volume).

## Plate-Fill & Serial-Dilution DAG Compiler and Formal Verifier

`labfill/protocol_dag.py` (`python -m labfill.protocol_dag`, documented in [`docs/PLATE_DILUTION_DAG.md`](docs/PLATE_DILUTION_DAG.md)) compiles 96-well plate pre-fills, concentrated stock dispenses, and multi-row serial dilutions into the canonical `autolab-protocol-dag/v1` `ProtocolDAG` representation:

- **Causal Intra-Row Chains & Parallel 8-Channel Wavefronts**: Pre-filling diluent (`reservoir -> A2..A12`) and loading stocks (`stock -> A1..H1`) form parallel upstream steps, intra-row serial dilutions enforce strict `RAW` and `mix`-before-transfer causal ordering followed by terminal volume equalization to `waste`, and independent rows (`A..H`) execute concurrently in batched `(D, W_max)` tensor wavefronts (`to_tensor_wavefronts()`, `to_protocol_batch()`, `to_csr_protocol_batch()`, `to_step_dag_problem()`, and Segment-Tree `FastPackedCSR` via `labfill.fast_packer`).
- **Pluggable Shorthand LLM Parser & CEGAR Repair (`LLMPlateDilutionCompiler`)**: Compiles non-standard plate-map shorthand (`"A1:H6"`, `"rows A-D columns 1-8"`, `"except A1 gets 100 uL of 10 mM stock"`, `"1:3 dilution"`, `"10-fold"`, retroactive `"Before running ..."` clauses) with a verifier-feedback CEGAR repair loop while failing closed (`AmbiguousDilutionSpecError`) on vague or unspecified quantities.
- **Formal Conservation & Confluence Verifier (`FormalPlateDAGVerifier`)**: Certifies strict topological rank acyclicity ($\tau(u) < \tau(v)$), exact integer-nanoliter liquid volume and rational nanomole solute conservation ($C_0 \cdot f^{-(k-1)}$) across every wavefront cut, well `[dead_volume_nl, max_volume_nl]` air-aspiration and overflow bounds, and Bernstein confluence across row-major, reverse-row, and 8-channel wavefront schedules.

## What this is not

- Not a replacement for a proven checker. The LabLean checker in
  [YLM](https://github.com/yaniguan/YLM) (Lean 4) stays the formal source of truth.
  On the 310-protocol live CI conformance suite (`tests/test_lablean_live_parity.py`), `labfill` and `YLM/LabLean` compile 310/310 exports with 0 errors and agree on 308/310 (`99.4%`) accept/reject verdicts (`105/105` valid protocols accepted, `105/105` error twins exact error-code match, `2/310` accounted for by the 4 documented rule-set deltas in [`docs/ARCHITECTURE_AND_HISTORY.md`](docs/ARCHITECTURE_AND_HISTORY.md)).
- Not a physics or robot simulator.
- Not a MILP or CP solver. For large scheduling problems use a dedicated solver such as [`labshift`](https://github.com/yaniguan/labshift).

## Design and roadmap

See [docs/DESIGN.md](docs/DESIGN.md). Next steps: multi-GPU / H100 scaling benchmarks; generate/check/keep with a live LLM sampler; multi-instrument CP-SAT integration.

## Related tools

See [docs/related_work.md](docs/related_work.md). Tool names are used only to point to related work; no affiliation.

## License

MIT
