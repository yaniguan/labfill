# Plate-Fill & Serial-Dilution `ProtocolDAG` Compiler and Formal Verifier

`labfill/protocol_dag.py` compiles 96-well plate pre-fills, concentrated stock dispenses, and multi-row geometric serial dilutions into the canonical `autolab-protocol-dag/v1` Directed Acyclic Graph (`ProtocolDAG`), formally verifies mass/solute conservation and confluence invariants, and lowers verified wavefronts directly into batched PyTorch / GPU tensors and Segment-Tree CSR token layouts.

---

## 1. Architecture & Causal Serial-Dilution Topology

Traditional flat step lists serialize independent 96-well rows (`A` through `H`) into sequential single-channel transfers, hiding hardware parallelism from 8-channel manifolds and GPU rehearsal kernels. Conversely, naive parallelization without causal edges creates Read-After-Write (`RAW`), Write-After-Read (`WAR`), and Write-After-Write (`WAW`) hazards along a dilution chain.

`PlateDilutionDAGCompiler` (`build_plate_dilution_dag`) constructs the minimal causal graph:

1. **Wavefront 0 (Parallel Upstream Setup)**:
   - Diluent pre-fills (`reservoir:PBS -> r2..rk` for rows `r in A..H`) and concentrated stock loads (`stock -> r1` for rows `r in A..H`) touch disjoint destination wells and draw from homogeneous reservoirs (`Read-After-Read`), forming a single concurrent wavefront (`depth_layers[0]`).
2. **Wavefronts `1 .. 2(k-1)` (Causal Intra-Row Serial Dilution, Parallel Across Rows)**:
   - Within each row `r`, step `i -> i+1` enforces strict causal dependencies:
     - `mix(r_i)` (or `load_stock(r_1)` at `i = 1`) **before** `transfer(r_i -> r_{i+1})` (`MIX_BEFORE_XFER` / `RAW`),
     - `prefill_diluent(r_{i+1})` **before** `transfer(r_i -> r_{i+1})` (`WAW` single-well occupancy and wet-dispense ordering),
     - `transfer(r_i -> r_{i+1})` and `prefill_diluent(r_{i+1})` **before** `mix(r_{i+1})` (`XFER_BEFORE_MIX` / `PREFILL_BEFORE_MIX`).
   - Across independent rows `A..H`, corresponding transfers (`A1->A2 || B1->B2 || ... || H1->H2`) and mixes (`mix(A2) || ... || mix(H2)`) share zero edges and execute in lockstep 8-channel wavefronts.
3. **Final Volume Equalization Wavefront**:
   - `discard(r_k -> waste)` executes strictly **after** `mix(r_k)` (`MIX_BEFORE_DISCARD`), leaving equal final assay volumes across all `k` columns while preserving exact $C_0 \cdot f^{-(j-1)}$ geometric concentrations ($j = 1 \dots k$).

```mermaid
flowchart TD
    S_A1["load_stock: stock -> A1 (100 uL, 10 mM)"]
    P_A2["prefill_diluent: PBS -> A2 (50 uL)"]
    P_A3["prefill_diluent: PBS -> A3 (50 uL)"]
    S_B1["load_stock: stock -> B1 (100 uL, 10 mM)"]
    P_B2["prefill_diluent: PBS -> B2 (50 uL)"]
    P_B3["prefill_diluent: PBS -> B3 (50 uL)"]

    X_A12["transfer: A1 -> A2 (50 uL)"]
    M_A2["mix: A2 (3x 50 uL)"]
    X_A23["transfer: A2 -> A3 (50 uL)"]
    M_A3["mix: A3 (3x 50 uL)"]
    D_A3["discard: A3 -> waste (50 uL)"]

    X_B12["transfer: B1 -> B2 (50 uL)"]
    M_B2["mix: B2 (3x 50 uL)"]
    X_B23["transfer: B2 -> B3 (50 uL)"]
    M_B3["mix: B3 (3x 50 uL)"]
    D_B3["discard: B3 -> waste (50 uL)"]

    S_A1 -->|"RAW (A1)"| X_A12
    P_A2 -->|"WAW (A2)"| X_A12
    X_A12 -->|"XFER_BEFORE_MIX (A2)"| M_A2
    P_A2 -->|"PREFILL_BEFORE_MIX (A2)"| M_A2
    M_A2 -->|"MIX_BEFORE_XFER (A2)"| X_A23
    P_A3 -->|"WAW (A3)"| X_A23
    X_A23 -->|"XFER_BEFORE_MIX (A3)"| M_A3
    P_A3 -->|"PREFILL_BEFORE_MIX (A3)"| M_A3
    M_A3 -->|"MIX_BEFORE_DISCARD (A3)"| D_A3

    S_B1 -->|"RAW (B1)"| X_B12
    P_B2 -->|"WAW (B2)"| X_B12
    X_B12 -->|"XFER_BEFORE_MIX (B2)"| M_B2
    P_B2 -->|"PREFILL_BEFORE_MIX (B2)"| M_B2
    M_B2 -->|"MIX_BEFORE_XFER (B2)"| X_B23
    P_B3 -->|"WAW (B3)"| X_B23
    X_B23 -->|"XFER_BEFORE_MIX (B3)"| M_B3
    P_B3 -->|"PREFILL_BEFORE_MIX (B3)"| M_B3
    M_B3 -->|"MIX_BEFORE_DISCARD (B3)"| D_B3
```

---

## 2. LLM Non-Standard Shorthand Parser & CEGAR Repair (`LLMPlateDilutionCompiler`)

`LLMPlateDilutionCompiler` combines a pluggable `LLMBackend` (`ShorthandPlateDilutionBackend` offline deterministic compiler, `HTTPJSONLLMBackend` using stdlib `urllib.request` for OpenAI, Gemini, and Anthropic JSON schemas, or `CallableLLMBackend` for custom test hooks) with a **Counterexample-Guided Abstraction Refinement (CEGAR)** loop (`compile_shorthand(text, max_repairs=3)`): HTTP LLM backends have no default model: pass `model=...` (or `--model`) or set the `LLM_MODEL` environment variable.

- **Plate-map & dilution shorthand constructs**:
  - Rectangular and prose ranges: `"A1:A6"`, `"A1:H6"`, `"rows A-D columns 1-8"`, `"from A1 through A6"`.
  - `"except ..."` well overrides: e.g. `"Pre-fill A1:A6 with 50 uL PBS (except A1 gets 100 uL of 10 mM stock)..."` excludes `A1` from the `PBS` pre-fill and emits the `100 uL` `10 mM` stock load into `A1`.
  - Fold-factor transfer synthesis: supports `"2-fold"`, `"10-fold"`, `"1:3 dilution"`, etc., computing exact integer transfer volume $V_{\text{xfer}} = V_{\text{prefill}} / (f - 1)$ in nanoliters.
  - Retroactive temporal clauses: normalizes `"Before running a 2-fold 50 uL serial dilution across A1:A6, pre-fill A2:A6 with 50 uL buffer and load 100 uL of 10 mM stock into A1"` and `"After pre-filling ..., run ..."` into causal order.
  - Temperature & duration shorthand: `"RT"` (`25.0 C`), `"on ice"` (`4.0 C`), `"overnight"` / `"O/N"` (`43,200 s`).
- **Fail-Closed Ambiguity Rejection (`AmbiguousDilutionSpecError`)**:
  - Immediately rejects vague or underspecified quantities such as `"add a splash of DMSO to A1"`, `"dilute A1:A6 somehow"`, missing volumes, or unstated stock concentrations rather than hallucinating numbers.
- **CEGAR Repair Loop**:
  - When a candidate plan or DAG fails `FormalPlateDAGVerifier`, structured counterexample diagnostics (`code`, `node_ids`, `resource`, mathematical witness) are fed back to the backend (with optional deterministic symbolic synthesis via `synthesize_cegar_dag_repair` for structural hygiene defects such as missing mix steps, missing hazard edges, pipette selection, or reservoir dead-volume headroom).

---

## 3. Deterministic Rules & Formal Mathematical Verifier (`FormalPlateDAGVerifier`)

`FormalPlateDAGVerifier.verify(dag)` enforces both deterministic physical hygiene rules and four formal invariants:

1. **Deterministic Unit, Solute, Pipette & Mix Hygiene Rules**:
   - Integer nanoliters (`1 uL = 1,000 nL`; `100 nL = 0.1 uL` LabLean unit).
   - Exact rational solute accounting (`1 nL * 1 mM = 1 pmol`, `1,000 pmol = 1 nmol`) via `fractions.Fraction`.
   - LabLean pipette range bounds (`P2: 0.2..2 uL`, `P20: 2..20 uL`, `P200: 20..200 uL`, `P1000: 100..1000 uL`) and back-contamination tip hygiene across `tip_group`s.
   - Mandatory `mix` (`mix_cycles >= 1`) after every serial transfer into well $w_i$ before any downstream aspirate or equalization discard out of $w_i$.
2. **Topological Rank Certificate (`topological_rank_ok`)**:
   - Proves acyclicity by verifying $\forall (u \to v) \in E,\; \tau(u) < \tau(v)$ and returns a concrete directed `cycle_witness` path if a cycle exists.
3. **Exact Liquid Volume & Solute Nanomole Conservation (`conservation_ok`)**:
   - Across every wavefront cut $d \in \{0, \dots, D-1\}$, verifies exact integer volume conservation $\sum V_{\text{in,nl}} = \sum V_{\text{well,nl}} + \sum V_{\text{waste,nl}}$ and exact rational solute conservation $\sum S_{\text{in,nmol}} = \sum S_{\text{well,nmol}} + \sum S_{\text{waste,nmol}}$, plus exact agreement with the theoretical geometric dilution curve $C_0 \cdot f^{-(k-1)}$ in every series well.
4. **Well `[dead_volume_nl, max_volume_nl]` Bounds (`volume_bounds_ok`)**:
   - Verifies across every wavefront (including concurrent multi-channel reservoir draws and mix half-strokes) that source containers retain $\ge \text{dead\_volume\_nl}$ (preventing air aspiration) and destination wells stay $\le \text{max\_volume\_nl}$.
5. **Bernstein Hazard Completeness & Multi-Schedule Confluence (`confluence_ok`)**:
   - Proves transitive-closure ordering over all conflicting `(RAW, WAR, WAW)` resource pairs and simulates `row_major_serial`, `reverse_row_serial`, `wavefront_8channel`, and seeded random topological schedules to verify bit-exact `(8, 12)` final nanoliter volumes and nanomole solute amounts.

---

## 4. Tensor Wavefront Lowering & CLI Usage

Verified `ProtocolDAG` instances bridge directly into `labfill`'s tensor engines:

- `dag.to_tensor_wavefronts(device)` + `simulate_tensor_wavefronts(...)`: `(D, W_max)` 8-channel / GPU wavefront tensors executing each depth layer via vectorized `scatter_add_`.
- `dag.to_protocol_batch(schedule, device)` / `dag.to_csr_protocol_batch(...)`: lowers any topological schedule into `LabStateBatch` + `ProtocolBatch` / `CSRProtocolBatch` compatible with `check_protocols_batched` and `rehearse_96well_protocols`.
- `dag.to_step_dag_problem(device)`: bridges into `labfill.planner.StepDAGProblem` for `batched_beam_plan_dag`.
- `dag.pack_wavefront_tokens_csr(...)` / `pack_protocol_dags_csr(...)`: packs variable-length DAG token sequences into `FastPackedCSR` via `labfill.fast_packer.pack_bfd_segment_tree`.

### CLI Quickstart

```bash
python -m labfill.protocol_dag
python -m labfill.protocol_dag --shorthand "Pre-fill A1:A6 with 50 uL PBS (except A1 gets 100 uL of 10 mM stock), then run a 2-fold 50 uL serial dilution from A1 through A6 with 3x mix at each step; discard 50 uL from A6" --json
python -m labfill.protocol_dag --mermaid
```
