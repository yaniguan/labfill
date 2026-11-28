# `labfill` — Architecture, Benchmarks, and Engineering History

> **Auto-Lab Ecosystem Role:** Layer `L3 · Post-Training RLVR, Error Twins & GPU Throughput` in [Robot AI Auto-Lab (`auto-lab`)](https://github.com/yaniguan/auto-lab) ([Project Studio](https://yaniguan.github.io/auto-lab/)).

---

## 1. Object

### Problem Statement
Individual wet-lab protocol checks, 96-well plate rehearsals, single-edit repairs, and step-DAG searches operate on small discrete structures—typically 10–110 steps over 6–99 containers. Executed one protocol at a time in Python, they cannot saturate SIMD vector units or GPUs; meanwhile, training neural models on short, skewed-length protocol sequences (`8..512` tokens) wastes most accelerator FLOPs on padding tokens and synchronous CPU preprocessing stalls.

`labfill` (*"Fill the plate, fill the GPU"*) reformulates five core laboratory automation and protocol-learning workloads as **batched PyTorch tensor recipes** that run identically on CPU and CUDA (`cuda` when available, else `cpu`):

1. **Recipe 1 — Batched Protocol Validation (`labfill.checker`)**: Unit-stride `B`-wide state-machine verification across `B` protocols and `T` steps for pipette volume bounds, tip lifecycle, cross-reagent tip contamination, freeze/thaw rules, container sealing, incubation temperature/duration, source depletion, destination overflow, and centrifuge balance/speed.
2. **Recipe 2 — Seeded-Error Twins, Verifier-Gated Filtering & Batched Repair (`labfill.twins`)**: Deterministic single-error twin injection across 7 physical failure modes, `Generate-N / Check / Keep` candidate filtering, and single-pass `M x K` (`K = 24`) single-edit protocol repair.
3. **Recipe 3 — Checker-Gated DAG Beam Planning & Parallel SA Scheduling (`labfill.planner`)**: Batched beam search over partial step-precedence DAGs gated at every depth by `check_protocols_batched`, plus `R`-restart parallel simulated annealing (`schedule_batched_sa`) for heterogeneous multi-instrument makespan minimization.
4. **Recipe 4 — Single-GPU Training Saturation (`labfill.fill_gpu`)**: Controlled 10-configuration throughput and Model FLOPs Utilization (MFU) ablation on a 4-layer `d_model = 256` `ProtocolTransformer` over lognormal (`8..512` token) protocol traces, isolating dynamic padding, length bucketing, sequence packing with reset `position_ids` and block-diagonal masks, jagged `nested_tensor` SDPA, `bfloat16` autocast, `torch.compile`, asynchronous `DataLoader` workers, tiled local+global block-sparse attention, and static-shape CUDA Graphs.
5. **Recipe 5 — Batched 96-Well Plate Rehearsal (`labfill.plate`)**: Parallel dry-run execution of `B` 96-well serial-dilution protocols (`A1..H12` row-major indexing matching LabLean) tracking exact `0.1 uL` integer volumes and `float32` advected solute concentrations.

### Role in the Auto-Lab `L0`–`L6` Hierarchy
Within the [Auto-Lab](https://github.com/yaniguan/auto-lab) Brain/Body architecture:
- **Layer (`L3`)**: Supplies high-throughput tensorized reward/verifier pre-filtering, negative-twin generation, single-edit repair, and sequence-packed training recipes for post-training RLVR (`labbench-posttrain`).
- **Relationship to `L2` Formal Verification (`YLM` LabLean & `lab-verify`)**: `labfill` is a fast statistical/tensor pre-filter that mirrors `LabLean`'s core unit and pipette conventions (`0.1 uL` integer volumes, `P2`/`P20`/`P200`/`P1000` ranges, `A1..H12` well indexing), whereas the Lean 4 checker in [`YLM`](https://github.com/yaniguan/YLM) (`lean/LabLean`) remains the formally proven default-deny gate prior to physical robot execution.

### I/O Contract & Scope Boundaries

| Module | Primary Inputs | Primary Outputs |
|---|---|---|
| `labfill.protocol` | Step dicts or generator seeds (`B, T, C`) | `LabStateBatch` `(B, C)` + `ProtocolBatch` `(B, T)` (`int64`/`bool` tensors) |
| `labfill.checker` | `LabStateBatch`, `ProtocolBatch` | `CheckResult` (`ok`, `err_code`, `first_err_step`, `final_state`) |
| `labfill.lablean_io` | `LabStateBatch`, `ProtocolBatch` (or JSON AST) | Lean 4 `LabState` + `List Step` modules, JSON AST, `ERR_* <-> LabLean.Error` tags |
| `labfill.twins` | Valid/broken `(LabStateBatch, ProtocolBatch)`, `error_type`, `K` | Corrupted twins, `TwinRecallReport`, `GenerateKeepResult`, `RepairResult`, DPO/`twinstep` JSONL |
| `labfill.planner` | `StepDAGProblem` (`S <= 62`) or durations `(J,)` / `(J, M)` | `DAGPlanResult` (valid topological order) / `ScheduleResult` (assignment, makespan) |
| `labfill.fill_gpu` | `ProtocolSequenceItem` list (`tokens`, `labels`, `raw_text`) | `PreparedBatch`, OBFD segment-tree bins, `AblationRow` metrics, `torch.profiler` ops, `FlexAttention` probe |
| `labfill.open_corpora` | Public protocol JSONL caches (`Opentrons`, `WLP`, `BioPlanner`, `SMolInstruct`, `ORD`) | `CorpusPackingMetrics` (token skew, truncation-free OBFD efficiency, real-protocol checker parity/throughput) |
| `labfill.plate` | 96-well + reservoir `LabStateBatch` (`C >= 96`), `ProtocolBatch` | `PlateRehearsalResult` (`well_volumes_tenths_ul`, `well_volumes_ul`, `solute_conc`) |

**Explicit Scope Limits:**
- Not a replacement for a theorem-proved verifier (`YLM` LabLean).
- Not a 3D rigid-body, fluid-dynamics, or deck-collision simulator.
- Not an exact combinatorial solver; constrained multi-operation scheduling with release/deadline/wait windows belongs in dedicated solvers such as [`labshift`](https://github.com/yaniguan/labshift) (OR-Tools CP-SAT) or GPU MILP/routing engines.

---

## 2. Data

`labfill` ships **synthetic, deterministic, commercially clean protocol generators** (MIT licensed; zero external dataset downloads required). Physical units match `LabLean`:
- **Volume**: `int64` tenths of a microliter (`0.1 uL`; `ul(2.5) == 25`).
- **Temperature**: `int64` whole degrees Celsius (`MIN_INCUBATE_C = 4`, `MAX_INCUBATE_C = 98`).
- **Duration**: `int64` whole seconds (`> 0`).
- **Centrifuge Speed & Balance**: `int64` whole RPM (`1..15000`), balance tolerance `ROTOR_TOL_TENTHS_UL = 50` (`5.0 uL`).

### Bundled Synthetic Protocol & Sequence Suites

| Generator | Location | Dimensions & Structure | Seed & Determinism |
|---|---|---|---|
| `make_pcr_protocol` | `labfill/protocol.py` | `B=1`, `C=13` containers (`WATER`, frozen `BUF`/`DNTP`/`FWD`/`REV`/`TMPL`, thawed `TAQ`, `MM`, wells `A1..A4`, `BAL_WELL`), `T=46` steps mirroring `LabLean/Examples/PCR.lean` (5x master mix for 4x `50.0 uL` reactions, single-tip multi-dispense into empty wells, per-well primers/template + mix, seal, balanced spin, `98 C` incubation). | Deterministic (no randomness). |
| `make_random_valid_protocols` | `labfill/protocol.py` | Default `T=24`, `C=8` (`3` stock tubes at `800.0 uL` / `cap 1500.0 uL` with stocks `1, 2` frozen; reaction wells `3..C-2` and balance well `C-1` at `cap 300.0 uL`); thaws `1, 2`, runs `pick_tip -> transfer -> drop_tip` blocks, incubates well `3` (`25..95 C`), seals/unseals, and appends balanced `seal + seal + centrifuge` on ~70% of balanced lanes. | CPU `torch.Generator` seeded with `seed`. |
| `make_random_protocols` | `labfill/protocol.py` | Corrupts a `error_prob` fraction of `make_random_valid_protocols` at up to 2 random step slots per selected row using out-of-range opcodes (`0..10`), container IDs (`-1..C`), volumes (`-10..11999`), pipettes (`0..5`), temps (`-20..129`), durations (`-5..119`), and RPMs (`-100..19999`). | `seed` and `seed + 99991`. |
| `make_error_twin` | `labfill/twins.py` | Injects 1 of 7 typed errors into valid batches: `overflow`, `wrong_pipette`, `missing_tip`, `skip_thaw`, `sealed_plate` (`T+1` insertion), `bad_temp` (`120 C` or `-10 C`), `swapped_steps`. | `seed + 1337`. |
| `make_assay_dag_problem` | `labfill/planner.py` | `S=16` unordered steps, `C=6` containers, `14` directed precedence edges: 2 stock thaws, 3 unordered reagent-to-master-mix blocks (`A, B, C`), 2-well dispense block `D`, and `65 C` incubation. | Deterministic problem; `seed` for random topo baseline. |
| `make_lab_schedule_durations` | `labfill/planner.py` | Default `J=96` jobs across `M=8` heterogeneous instruments: base duration `30..419 s` scaled by linear speed factors `0.85..1.25` plus `0..34 s` per-(job, instrument) setup jitter. | CPU `torch.Generator` seeded with `seed`. |
| `generate_protocol_sequences` | `labfill/fill_gpu.py` | Lognormal token lengths (`mean=3.65`, `sigma=0.95`, clipped to `[8, 512]`, `VOCAB_SIZE=256`, `PAD=0, BOS=1, EOS=2, SEP=3`); 5-token step tuples with 8 error classes (`0` clean, `1..7` corrupted 4-token span in 80% of items where `i % 5 != 0`). | `numpy.random.default_rng(seed)`. |
| `make_serial_dilution_plate_batch` | `labfill/plate.py` | Default `B=128` plates, `C=99` containers (`0..95` wells `A1..H12` cap `300 uL`; `96` diluent `5000 uL`; `97` stock `2000 uL`; `98` waste cap `10000 uL`), `4` active rows x `8` cols (`T=104` steps), random 2-fold dilution volume `dv in {50, 75, 100} uL`. | CPU `torch.Generator` seeded with `seed`. |

---

## 3. Model

### 3.1 Tensorized Protocol State Machine (`labfill/checker.py`)
`LabStateBatch` stores per-protocol state across `B` lanes and `C` containers (`volume`, `capacity`, `reagent_mask` as `(B, C) int64`; `sealed`, `frozen` as `(B, C) bool`; `has_tip` as `(B,) bool`; `tip_mask` as `(B,) int64` bitmask supporting up to 62 distinct reagents). `ProtocolBatch` encodes `T` padded steps (`op`, `src`, `dst`, `vol`, `temp`, `duration`, `pipette`, `rpm` as `(B, T) int64`; `pad_mask` as `(B, T) bool`).

`check_protocols_batched` transposes all `(B, T)` step tensors once into contiguous `(T, B)` arrays so each step `t` executes coalesced unit-stride vector operations over `B` protocols without Python branching or host-device synchronization:
1. **Active Lane Mask**: `active = (err_code == ERR_OK) & (~pad_tb[t]) & (op_t != OP_NOOP)`. Once a lane records an error, `err_code != ERR_OK` freezes its state at the pre-failure snapshot.
2. **Clamped Gather & Rule Priority**: Container indices are safely clamped to `[0, C - 1]` (`src_c2`, `dst_c2`) after bounds checking (`ERR_BAD_CONTAINER`), enabling branch-free `gather` and `scatter_add_`. Each active lane evaluates 16 error conditions in strict priority order (`ERR_BAD_OP=1` -> `ERR_BAD_CONTAINER=2` -> `ERR_TIP_ALREADY_ON=4` / `ERR_NO_TIP=3` -> `ERR_BAD_PIPETTE=5` -> `ERR_SAME_CONTAINER=6` -> `ERR_SEALED=7` -> `ERR_FROZEN=9` -> `ERR_CONTAMINATED=10` -> `ERR_NOT_ENOUGH=11` -> `ERR_OVERFLOW=12` -> `ERR_BAD_TEMP=13` / `ERR_BAD_DURATION=16` -> `ERR_NOT_SEALED=8` -> `ERR_BAD_RPM=14` -> `ERR_UNBALANCED=15`).
3. **State Transitions**: Passing lanes (`ok_now`) update `has_tip`, `tip_mask` (`tip_mask | src_rmask | dst_rmask` on transfer; `tip_mask | src_rmask` on mix), paired `volume` `scatter_add_` (`-vol_t` at `src`, `+vol_t` at `dst`), `reagent_mask` union (`dst_rmask | src_rmask`), `frozen`, and `sealed`.
4. **Overflow-Free 120-Bit Concentration Arithmetic & Reference Equivalence**: Back-transfer concentration comparisons (`1000 * src_amt * tip_min_vol > (1000 + CONC_TOL_PERMILLE) * tip_min_amt * src_vol`) and tip solute tracking use exact 30-bit limb splitting (`_mul_u120_limbs` / `_gt_mul_u120`) and quotient-remainder floor division (`_mul_div_floor_exact`) in `int64` tensors, eliminating signed `int64` wrap-around and floating-point precision loss up to `MAX_CONTAINER_VOL_TENTHS_UL = 100_000_000` (`10,000 mL`, enforced in `LabStateBatch.__post_init__`). `tests/test_checker.py` verifies 0 disagreements against `check_protocols_python` across 4,500 random/corrupted protocols and 12,000 random large-reservoir (`1..300 mL` + `10,000 mL`) pairs.

### 3.2 Batched Single-Edit Repair & Twin Serialization (`labfill/twins.py`)
`batched_repair` runs `check_protocols_batched` once to locate `first_err_step` for `M` broken protocols, expands them into `M * K` (`K = 26`) length-`(T + 1)` candidates via `_propose_k_edits` (pipette swaps `0..3`, adaptive volume+pipette clamps `4..7`, canonical PCR/assay incubation fixes `4/25/37/55/72/95 C` at `8..13`, step deletion `14`, adjacent swaps `15..16`, spurious prior-seal deletion `17`, step-0 stock thaw `18`, step insertions `19..23`, destination redirects `24..25`), evaluates all `M * K` candidates in one batched checker pass, and reports both `"passes checker after 1 edit"` (`repair_rate`) and `exact_recovery_rate` + `mean_field_edit_distance` against pre-corruption protocols. `to_twinstep_records` and `to_preference_jsonl` construct exact index maps from raw tensor slots (`raw_step_index` / `raw_first_err_step`) onto compacted `corrupted_steps` (`step_index` / `first_err_step`) and projected `twinstep_steps` (`twinstep_step_index`, `None` when non-projected).

### 3.3 DAG Beam Search & Batched Simulated Annealing (`labfill/planner.py`)
- **`batched_beam_plan_dag`**: Encodes DAG prerequisites as 62-bit integer masks (`pred_bits[v] |= 1 << u`). At each depth `0..S-1`, all enabled `(beam, next_step)` pairs are gathered into partial `ProtocolBatch` prefixes, screened in one `check_protocols_batched` call, scored with an additive transition cost (`+1.0` pipette switch, `+0.25` source container jump, `-0.1` early thaw bonus), and pruned via `torch.topk` to `beam_width`.
- **`schedule_batched_sa`**: Evolves `R` assignments `(R, J)` in parallel over `num_steps`, alternating O(1) 6-way tournament bottleneck-job moves (60% min-load instrument, 40% uniform random) with random 2-job instrument swaps under Metropolis acceptance `exp(-delta / T)`.

### 3.4 `ProtocolTransformer`, OBFD Segment-Tree Packing & Attention Modes (`labfill/fill_gpu.py`)
`ProtocolTransformer` is a 4-layer pre-norm Transformer (`d_model = 256`, `n_heads = 4`, `d_ff = 1024`, `vocab_size = 256`, `max_seq_len = 512`, `num_classes = 8`) supporting first-fit (`pack_sequence_pairs`) and **Ding et al. (2024) `O(N log N)` Segment-Tree Best-Fit-Decreasing (`pack_lengths_obfd`, `pack_sequences_obfd`)** packing across dense, jagged varlen, and block-sparse attention backends without cross-sequence contamination:
- **Dense / Sequence-Packed (`mode="dense"`)**: `pack_sequence_pairs` greedily bin-packs variable-length sequences into fixed `pack_len = 512` rows, resets `position_ids` to `0..n_i - 1` at every sequence boundary, and assigns `seq_id in {1..K}` (`0` for trailing pad). `build_block_diag_mask` enforces `(seq_id_q == seq_id_k) & (seq_id_q > 0)` while routing padded query slots (`seq_id == 0`) to the identity diagonal so softmax never encounters all-masked rows (`NaN`-free).
- **Jagged Varlen (`mode="varlen"`)**: `collate_varlen_pairs` flattens tokens into 1D `(T_real,)` tensors with cumulative `cu_seqlens`, building `torch.nested.nested_tensor_from_jagged` Q/K/V views per block for zero-padding SDPA.
- **Tiled Block-Sparse (`mode="block_sparse"`)**: `tiled_local_global_attention` partitions length-`S` rows into `S / W` blocks (`W = 64`), attending each query block to `[prev_block, cur_block]` (`2W = 128` local keys) plus `G = 4` row-prefix global keys (`kv_len = 132`), masked by `seq_id`. *(Open PR `origin/review-fixes-nov18` commit `990ae3d` masks duplicate global keys when `G` overlaps `[prev_blk, cur_blk]` in blocks 0 and 1.)*

### 3.5 Batched 96-Well Rehearsal (`labfill/plate.py`)
`rehearse_96well_protocols` validates `B` 96-well plate protocols via `check_protocols_batched` and runs a synchronized `float32` solute-mass advection pass across valid step prefixes (`lane_valid = (first_err_step < 0) | (t < first_err_step)`), reshaping final volumes and relative concentrations into `(B, 8, 12)` plate grids.

---

## 4. Training

### Recipe 4: Single-GPU Saturation & Analytic FLOP Accounting
`run_fill_gpu_ablation` (`labfill/fill_gpu.py`) trains `ProtocolTransformer` with `AdamW(lr=3e-4)` and token-level cross-entropy (`ignore_index = -100`) across 10 configurations (`a_padded_baseline` through `i_cuda_graphs`), measuring wall-clock `real_tokens_per_sec`, `useful_token_fraction`, median `step_time_ms`, `data_wait_fraction` (`SlowTokenizerDataset` performing deterministic `blake2b` CPU work with `num_workers=0` vs `num_workers=2` `spawn` + `prefetch_factor=2`), and PaLM Appendix B analytic FLOPs (`count_batch_training_flops`, `3x` forward FLOPs):
- **Useful FLOPs**: Counts linear projections (`L * (8 d^2 + 4 d f) + 2 d C_out`) only on `real_tokens` and attention (`4 L d * sum_i s_i^2`) only within true unpadded sequence lengths `s_i`.
- **Executed FLOPs**: Counts actual dense `(B, S, S)` or tiled `(B, S, 2W + G)` operations including pad slots and masked cross-document tiles.

### Role in Verifier-Gated Post-Training (RLVR / DPO / SFT)
Recipe 2 (`make_error_twin`, `generate_check_keep`, `batched_repair`) implements the high-throughput **verifier-gated data factory** pattern: sampling `N` noisy candidate protocols, rejecting physically invalid rollouts in one tensor pass, and pairing broken rollouts with minimal verified repairs for SFT, DPO preference pairs, or GRPO reward shaping in [`labbench-posttrain`](https://github.com/yaniguan/labbench-posttrain).

### Measured Benchmark Status (CPU & Single-A100 GPU Measured)
- **Single-A100 GPU Measurements (`benchmarks/results/gpu_2026-11-28.json`, measured `2026-11-28` on UCLA Hoffman2 `g15`, Issue `#35`)**: Recorded on **NVIDIA A100-SXM4-40GB** (CC `8.0`, `40,441 MB` VRAM, Driver `595.58.03`, SM clock up to `1410 / 1410 MHz`, `400.0 W` cap, calibrated BF16 Tensor Core peak `312.00 TFLOPS`), 32-core AMD EPYC 7542 (`4` PyTorch threads), Python `3.11.18`, **PyTorch `2.11.0+cu128`**, **CUDA `12.8`**, Triton `3.6.0`, NumPy `2.2.6`. Standalone `flash_attn_varlen_func` was absent (`False`), so BF16 varlen dispatched through PyTorch `2.11.0+cu128`'s native FlashAttention-2 custom op `torch.nn.attention.varlen.varlen_attn` (`True`) and `h_block_sparse_bf16` executed **compiled Triton `FlexAttention`** (`W=64 + G=4` with cached per-batch `BlockMask`):
  - **Recipe 1 (`T=24, C=8`)**: Batched Torch GPU reaches **`142,731.0 proto/s`** (`114.789 ms`) at `B=16,384` (`2.87x` host Python `49,743.0 proto/s`, `5.30x` 1-thread CPU Torch), while kernel-launch overhead dominates tiny batches (`8.9 proto/s` / `112.974 ms` at `B=1`; `562.9 proto/s` at `B=64`; `8,930.5 proto/s` at `B=1,024`).
  - **Recipe 2**: `0.0%` false positives on valid protocols; `100.0%` recall and `100.0%` single-edit checker pass rate (`K=26`) across all 7 twin classes; `generate_check_keep` (`N=4,096`) keeps `77.1%` at **`33,657.6 candidates/s`** on A100; `batched_repair` runs at **`503.2–504.4 proto/s`**.
  - **Recipe 3**: Checker-gated DAG beam search (`S=16, beam=32`) finds a valid topological plan (`735` candidates checked in **`673.15 ms`** GPU); instrument schedulers run in **`0.21 ms`** (`greedy_arrival`, `2,859.0 s`), **`0.24 ms`** (`greedy_lpt`, `2,696.0 s`), and **`180.56 ms`** (`batched_sa_r256`, `2,688.0 s`).
  - **Recipe 4 (`4-layer d=256`, `512` sequences, `pack_rows_per_batch=8`, 5 seeds, `312.00 TFLOPS` BF16 MFU)**: All 13 configurations complete with `status="ok"`. Useful-token fraction rises from `20.3%` (`a_padded_baseline`, `94,047.1 tok/s`, `0.62%` MFU, `18.5 ms`) to `73.6%` (`b_length_bucketed`, `184,261.6 tok/s`, `1.22%` MFU, `2.02x`), `98.7%–98.9%` on dense/OBFD sequence packing (`c`: `377,847.3 tok/s`, `2.48%` MFU, `3.98x`; `e` BF16: `357,601.5 tok/s`, `2.37%` MFU, `3.91x`; `e1` OBFD BF16: `357,480.2 tok/s`, `2.37%` MFU, `3.73x`), and `100.0%` on `e2_packed_varlen_bf16` (`352,987.8 tok/s`, `2.32%` MFU, `3.62x` via `varlen_attn` FlashAttention-2 BF16 — `8.2x` faster than FP32 `d_varlen_nested_sdpa` at `43,077.7 tok/s`, `0.29%` MFU). Adding `torch.compile` raises throughput to **`495,088.1 tok/s`** (`f_packed_torch_compile`, `3.25%` MFU, `5.18x [4.88x, 9.77x]`, `7.9 ms`) and **`469,111.7 tok/s`** (`f2_varlen_bf16_compile`, `3.08%` MFU, `4.93x [4.77x, 9.47x]`, `8.2 ms`). Compiled `FlexAttention` (`h_block_sparse_bf16`) reaches **`172,410.3 tok/s`** (`1.13%` MFU, `1.82x`), async pinned `DataLoader` (`g2`) doubles tokenizer-bound throughput (`12,990.5 -> 25,498.9 tok/s`, `0.14x -> 0.28x`), and static-shape **CUDA Graphs** (`i_cuda_graphs`) achieve **`824,039.1 tok/s`** (`16.87` useful TFLOPS, **`5.41%` MFU**, **`8.76x [8.10x, 16.66x]`**, `4.9 ms/step`). Warmed 1-step `torch.profiler` device-time attribution records `self_cuda_ms > 0` across top CUDA operators (`Optimizer.step#AdamW.step` `1.086 ms`, `aten::mm` `0.613 ms`, `aten::copy_` `0.417 ms`, `aten::_efficient_attention_backward` / `fmha_cutlassB_bf16_aligned_64x64_k64_sm80` `0.369 ms`).
  - **Recipe 5 (`B=128, T=104`)**: **`181.2 plates/s`** (`706.54 ms` per 128-plate batch; `volume_conserved=True`).
- **CPU Measurements (`benchmarks/results/cpu_2026-11-26_main_v2.json` & historical `cpu_2026-11-18_t1.json`)**: Recorded on a 16-core AuthenticAMD (`--threads 1`, Python `3.11.15`, PyTorch `2.14.0+cpu`, primary reference in `README.md`) and earlier on an 8-core Intel Xeon (`avx2, avx512f, avx512_bf16, amx_bf16, amx_tile`, Python `3.11.16`, PyTorch `2.15.0+cpu`):
  - **Recipe 1 (`T=24, C=8`)**: Batched Torch CPU reaches `225,851.2 proto/s` at `B=16,384` (`1.24x` plain Python's `182,366.9 proto/s`), while Python wins at small batches (`192,049.2` vs `153.3 proto/s` at `B=1`; `244,011.1` vs `104,513.6 proto/s` at `B=1,024`).
  - **Recipe 2**: `0.0%` false positives on valid protocols; `100.0%` recall on all 7 self-consistent twin classes; `generate_check_keep` (`N=4,096`) keeps `77.4%` at `163,078.0 candidates/s`; `batched_repair` (`K=24`) repairs `100.0%` of 6 twin types and `68.8%` of `overflow` at `4,339.0–4,840.7 proto/s` on `main`'s fixed clamp grid.
  - **Recipe 3**: Checker-gated DAG beam search (`S=16, beam=32`) finds a valid topological plan (`735` candidates checked in `43.07 ms`) where naive random topological orders pass only `1.6%`; `batched_sa_r256` reaches `2,688.0 s` makespan (`43.05 ms`) vs `2,696.0 s` (`greedy_lpt`, `0.09 ms`) and `2,859.0 s` (`greedy_arrival`, `0.09 ms`).
  - **Recipe 4 (`4-layer d=256`)**: Useful-token fraction climbs from `30.6%` (`a_padded_baseline`, `1,509.9 real tok/s`) to `58.9%` (`b_length_bucketed`, `3,150.4 tok/s`, `2.09x`) and `92.1%` (`c_sequence_packed`, `3,931.5 tok/s`, `2.60x`). Adding `bfloat16` autocast (`e_packed_bf16_autocast`) yields `8,180.5 real tok/s` (`5.42x` vs baseline on Xeon AMX-BF16). Async `DataLoader` (`g2`) cuts data-wait share from `25.7%` to `10.0%` (`4,957.9 -> 5,574.6 tok/s`). `f_packed_torch_compile` failed cleanly due to missing `g++` (`InductorError`), and `FlexAttention` backward is unsupported on CPU (`h_block_sparse_bf16` ran the tiled fallback at `7,428.2 tok/s`, `4.92x`).
  - **Recipe 5 (`B=128, T=104`)**: `3,823.2 plates/s` (`33.48 ms` per 128-plate batch).
- **Local Test Audit (2026-11-22)**: `16 passed, 1 warning` under `pytest` (Python `3.11.15`, CPU).

---

## 5. History

### Repository & Open PR Branch Evolution

| Commit | Branch / Ref | Date | Summary of Technical Changes |
|---|---|---|---|
| `ae91eb3` | `main` (`origin/main`) | 2026-11-18 | Initial `labfill` release: core tensor protocol encoding (`protocol.py`), batched & plain-Python checkers (`checker.py`), twins/filtering/repair (`twins.py`), DAG beam planner & parallel SA scheduler (`planner.py`), `ProtocolTransformer` saturation ablation (`fill_gpu.py`), 96-well rehearsal (`plate.py`), 5 runnable recipes, `benchmarks/run_all.py`, `docs/related_work.md`, 6 test modules, and GitHub Actions CPU CI. |
| `783283b` | `origin/cpu-benchmark-results` | 2026-11-18 | Saved measured 8-thread CPU JSON parts for Recipes 1, 2, 3, and 5 under `benchmarks/results/parts/`. |
| `5440a0c` | `origin/cpu-benchmark-results` | 2026-11-18 | Added `docs/DESIGN.md` summarizing tensor layout, ecosystem links (`YLM`, `labbench-posttrain`), limits, and roadmap. |
| `d2b0ac0` | `origin/cpu-benchmark-results` | 2026-11-18 | Added Recipe 4 8-thread CPU measurements and assembled full `cpu_2026-11-18.{json,md}` report. |
| `84369b0` | `origin/cpu-benchmark-results` | 2026-11-18 | Added `--threads` and `--tag` flags to `benchmarks/run_all.py` to isolate single-thread runs on shared hosts. |
| `fdc57a8` | `origin/cpu-benchmark-results` | 2026-11-18 | Saved 1-thread CPU benchmark results (`benchmarks/results/cpu_2026-11-18_t1.{json,md}` and `parts_t1/`). |
| `0d5a4d4` | `origin/cpu-benchmark-results` | 2026-11-18 | Published measured 1-thread CPU tables and ablation findings in `README.md`. |
| `d1a7510` | `origin/cpu-benchmark-results` (HEAD) | 2026-11-18 | Hardened `benchmarks/run_all.py` (`assemble_payload` refuses mixed `torch_num_threads` parts, prints per-recipe load averages, clarifies `--fresh` and AMX-BF16 notes) and added `tests/test_run_all.py`. |
| `990ae3d` | `origin/review-fixes-nov18` | 2026-11-18 | Fixed `tiled_local_global_attention` double-counting global keys in blocks 0 and 1; set `AdamW(..., capturable=True)` with error capture in `run_fill_gpu_ablation` config `i_cuda_graphs`; added dense-vs-sparse equivalence and CUDA Graph tests. |
| `14d065a` | `origin/review-fixes-nov18` | 2026-11-18 | Refactored `batched_repair` so intent-changing edits (deleting `INTENT_OPS` or redirecting `dst`) are excluded from `repair_rate` and tracked in `num_fixed_only_by_intent_change`; upgraded edits `4..7` to adaptive capacity/source-fitting volume clamps; stopped double-reporting `swapped_steps` recall as primary-code match. |
| `55eb158` | `origin/review-fixes-nov18` | 2026-11-18 | Updated `check_protocols_python` to return full `LabStateBatch` fields (not just `volume`); added analytical final-volume assertions in `tests/test_plate.py`; bumped `pyproject.toml` minimum to `torch>=2.5`; clarified non-uniform random topological sampling and tautological volume conservation comments. |
| `38f23ee` | `main` | 2026-11-26 | Landed 120-bit overflow-free concentration checks up to `10,000 mL` (`#37`), live 310-protocol `YLM/LabLean` CI conformance (`#38`), compact `step_index` / `twinstep_step_index` alignment (`#39`), `O(N log N)` Segment-Tree OBFD packing, and 5-corpus evaluation (`#40`). |
| `bench/a100-gpu-results` | `main` (`#35`) | 2026-11-28 | Executed full 5-recipe single-A100 benchmark suite (`gpu_2026-11-28.{json,md}`, `parts_gpu/`, `86/86` CUDA `pytest` pass) on Hoffman2 `NVIDIA A100-SXM4-40GB` (`CUDA 12.8`, `PyTorch 2.11.0+cu128`), adding PyTorch `2.11` native `varlen_attn` FlashAttention-2 BF16 + `torch.compile`, CUDA Graph scalar-zeroing fix, warmed `torch.profiler` `self_cuda_ms` reporting, and calibrated `312 TFLOPS` MFU. |

---

## 6. Unique Properties

### Key Invariants & Design Guarantees
1. **LabLean Unit & Well-Index Fidelity**: Volumes use exact `int64` `0.1 uL` steps (`ul`), pipette ranges match `LabLean` (`P2..P1000`), and 96-well coordinates use row-major `0..95` / 1-based `label_1based(65) == "F5"` (`A1..H12`).
2. **Sync-Free, Branch-Free Batched Checking**: Pre-transposing `(B, T) -> (T, B)` and clamping gather/scatter indices allows `check_protocols_batched` to validate arbitrary mixtures of valid and broken protocols without `.item()` calls or dynamic control-flow splits across `B`.
3. **Zero Cross-Sequence Contamination in Packed Training**: `pack_sequence_pairs` resets `position_ids` per packed sequence and isolates attention via `seq_id` block-diagonal masks (`build_block_diag_mask`), verified by perturbation invariance tests (`tests/test_fill_gpu.py`).
4. **Honest Useful-vs-Executed FLOP Separation**: `count_batch_training_flops` credits only non-pad tokens and intra-document `sum(s_i^2)` attention toward useful throughput and MFU, preventing padding FLOP inflation.

### Known Modeling Divergences & Explicit Rule-Set Delta Allowlist (vs. `YLM` LabLean)

`labfill/lablean_io.py` (`LABLEAN_DOCUMENTED_DELTAS`) and `tests/test_lablean_live_parity.py` enforce live CI compilation and evaluation against `yaniguan/YLM` (`lean/LabLean`, pinned commit `55e817b`) across 310 exported protocols (`1` PCR + `4` 96-well serial dilutions + `100` `lablean_compatible` random valid + `100` random corrupted + `105` `7 x 15` error twins): **0 compile errors**, **105/105 valid protocols accepted by both**, **105/105 error twins rejected with identical error code**, **98/100 random corrupted rejected by both** (`85` exact same error code, `13` multi-error check-priority order), and **2/310** accounted for strictly by the four documented rule-set deltas below:

1. **`unseal_extension` (`unseal`)**: `labfill` models `OP_UNSEAL` (`sealed[src] = False` if `sealed[src]` else `ERR_NOT_SEALED`). `LabLean.Step` has no `unseal` constructor (`export_lablean_module(..., strict=True)` raises `ValueError`; `strict=False` emits an explicit `__LABFILL_UNSUPPORTED_UNSEAL_*` sentinel rather than silently dropping the step; `make_random_valid_protocols(..., lablean_compatible=True)` keeps sealed containers sealed through centrifugation without `unseal`).
2. **`per_container_vs_per_reagent_thaw`**: `labfill` tracks `frozen` per container, rejects redundant `OP_THAW` on an already-thawed container (`ERR_FROZEN`), and rejects `OP_INCUBATE` on a frozen container (`ERR_FROZEN`). `LabLean` tracks `Storage` per `Reagent` (exporter emits `.thaw` for every reagent bit in the target container and rejects reagentless `thaw` or conflicting per-container initial `frozen` flags in `strict=True`), treats redundant `.thaw` as a no-op, and does not check `frozen` on `.incubate`.
3. **`high_temp_seal_and_positive_duration_rpm`**: `labfill` requires sealed containers for `OP_INCUBATE` at `temp >= 80 C` (`ERR_NOT_SEALED`), `duration > 0` (`ERR_BAD_DURATION`), and `rpm > 0` (`ERR_BAD_RPM`). `LabLean` ignores step `Time`, permits `rpm = 0` (`Nat`), and does not require sealing on high-temperature `.incubate`.
4. **`rotor_volume_5ul_vs_mass_100mg` (2-slot vs `n`-slot rotor)**: `labfill` models centrifugation as a 2-container volume-difference check (`<= 5.0 uL`, both containers sealed), whereas `LabLean` checks opposite-slot mass balance (`<= 100 mg`, ~`100 uL` aqueous) across an even `n`-slot rotor with container tare and reagent densities.
5. **Aggregated Non-Diluent Solute vs. Per-Reagent Concentration Vectors**: `labfill` combines `int64` reagent presence bitmasks with exact 120-bit integer non-diluent solute tracking (`AMT_SCALE = 10000`, `CONC_TOL_PERMILLE = 1`), catching serial-dilution and large-reservoir back-transfers (`Broken.backUpRow`), whereas `LabLean` tracks independent `(reagent_name, amount)` pairs per reagent.

### Ecosystem Interfaces
- **Upstream / Peer (`L2`–`L4`)**: Shares step semantics and unit conventions with [`YLM`](https://github.com/yaniguan/YLM) (`lean/LabLean`), ingests error-twin sequence lengths from [`twinstep`](https://github.com/yaniguan/twinstep) alongside post-execution causal blame and certified ledger provenance from [`lab-attrib`](https://github.com/yaniguan/lab-attrib), and feeds verifier-filtered rollouts and single-GPU packing recipes into [`labbench-posttrain`](https://github.com/yaniguan/labbench-posttrain).
- **Downstream (`L4`–`L6` & Body Gates)**: Fast pre-screening complements [`lab-rehearsal`](https://github.com/yaniguan/lab-rehearsal) deck dry-runs and [`lab-verify`](https://github.com/yaniguan/lab-verify) default-deny gates, while multi-job multi-instrument scheduling escalates to [`labshift`](https://github.com/yaniguan/labshift) and verified liquid-handling protocols compile to Opentrons Python API v2 via [`stepbot`](https://github.com/yaniguan/stepbot).

---

## 7. 15-Repository Auto-Lab Wire Contract (`autolab-wire/v1`)

`autolab_wire.py` (`REPO_ID = "labfill"`, `LAYER = "L3"`) exposes `process_packet(packet: dict) -> dict` for deterministic cross-repository packet execution across the 15-repository [Auto-Lab](https://github.com/yaniguan/auto-lab) stack:

- **Upstream Inputs (`twinstep` & `lab-attrib`)**: Reads `error_twins.token_lengths` (default `[96, 144, 180, 72]`), optional `prompt_lengths` (`0 <= prompt_len <= token_len`), and optional `pass_rates` / `rollout_rewards` (`p * (1 - p)` frontier weights) produced by `twinstep` while preserving post-execution attribution state (`attribution`, `certified_ledger_entries`) emitted by `lab-attrib`. If `packet["halted"]` is already `True`, `process_packet` returns a deep copy unchanged.
- **BF16 Sequence Packing & `LabFillLean` Verification**: Invokes `labfill.fill_gpu.pack_sequence_pairs`, O(`bin_cap`) `build_cu_seqlens` run-length boundary verification (avoiding O(`bin_cap^2`) boolean masks), and `community_extensions.curriculum_difficulty_packer.materialize_bf16_packed_batch` (falling back to `pack_lengths_pure_python` only if PyTorch is absent) to pack sequence lengths into non-overlapping rows of capacity `bin_cap` (default `512`, auto-aligning up to `2048` / `8192` when `bin_cap` is unspecified). Enforces `LabFillLean.checkPackedBin` (`0 < len`, `offset + len <= bin_cap`, unique `seqId`s and pairwise disjoint intervals, and `sum(packed_slices) == sum(token_lengths)`), halting with `halt_reason = "L3_LABFILL_PACK_BLOCK"` (`bin_count = 0`, `useful_token_ratio = 0.0`) on any overlap (`force_overlapping_slices`) or conservation violation.
- **Downstream Outputs (`labbench-posttrain`)**: Populates `out["packed_batch"]` (`bin_cap`, `bin_count`, `total_real_tokens`, `useful_token_ratio`, `zero_cross_seq_overlap`, `bins`, `cu_seqlens`, `bin_cu_seqlens`, `max_seqlen`, `loss_mask_spans`, `total_completion_tokens`), provides `packed_batch_to_posttrain_tensors(...)`, and appends structured audit entries to `out["trace"]` and `out["bottom_reasoning_traces"]` (`invariant = "checkPackedBin_conserves_tokens"`) for downstream `SplitGuard` and SFT/MPO/DPO/GRPO/GDPO post-training in `labbench-posttrain`.
