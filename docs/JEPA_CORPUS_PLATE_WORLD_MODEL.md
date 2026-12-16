# `CorpusPlateJEPA`: 5-Corpus Protocol Representation JEPA & Serial-Dilution Intent-to-Action Planner

`labfill.world_model_jepa` implements a Multi-Scale Joint-Embedding Predictive Architecture (`CorpusPlateJEPA`) over `labfill`'s five open wet-lab and chemistry protocol corpora, paired with a **Concentration-Grid Intent-to-Multichannel-Dispense-Action** Latent Cross-Entropy Method (CEM) planner for 96-well microplate serial dilutions.

---

## 1. Architecture Overview

```mermaid
flowchart LR
    C["5 Open Protocol Corpora\n(opentrons, ord, bioplanner, wlp, smolinstruct)"] --> TOK["24-Token Physical Protocol &\nPlate-Dilution State"]
    TOK --> RV["Rank + Value\nDual Token Embedding"]
    META["Corpus Batch Metatoken\n(Active in training, zeroed at inference)"] --> ENC["Multi-Scale Set Transformer\n(3 Scale [CLS] Tokens + Slot Skip)"]
    RV --> ENC
    ENC --> ZT["Corpus-Invariant Latent z_t"]
    ZT --> DYN["Action-Conditioned Dynamics\nf_dyn(z_t, a_t) -> (z_{t+1}, log_unc)"]
    ZT --> SIG["SIGReg Sliced-Wasserstein\nIsotropic Gaussian Anti-Collapse"]
    NXT["Next State x_{t+1}"] --> EMA["EMA Target Encoder\n(Zeroed Corpus Metatoken)"]
    EMA --> ZEMA["Stop-Grad Target z^{EMA}_{t+1}"]
    ZT --> DIL["SerialDilutionIntentPlanner\nLatent CEM + Batched Plate Rehearsal Shield"]
```

### Key Architectural Ingredients
1. **5-Corpus Protocol Trajectory Representation (`FIVE_CORPORA_ORDER`)**:
   - Evaluates directly on `data/open_corpora/{opentrons_shared_data,ord,bioplanner,wlp,smolinstruct}.jsonl` (with a deterministic 5-corpus schema-matched fallback when gitignored `data/` is absent on CI runners).
   - Enforces **Leave-Protocol-Group-Out (`LOAO`)** SHA-256 splits (`train / calib / test`) via `verify_zero_corpus_group_overlap` and **fit-only-on-train** IQR outlier clipping + z-score normalization (`TrainOnlyCorpusScaler`).
2. **`Corpus Batch Metatoken` Zeroed at Inference**:
   - Prepends a learnable corpus metatoken (`corpus_id` $\in \{0..4\}$) during training so the transformer absorbs corpus-specific phrasing/granularity biases (JSON robot commands vs ORD synthesis narratives vs SMolInstruct reaction SMILES), and **zeros the metatoken at inference** (`inference_zero_metatoken=True`) to guarantee corpus-invariant embeddings.
3. **Dual `Rank + Value` Encoding + `SIGReg` Anti-Collapse**:
   - Combines continuous normalized value MLPs with within-sample ordinal rank embeddings (`compute_within_sample_ranks`), 3 multi-scale `[CLS]` readout tokens, an Exponential Moving Average (EMA) target encoder, 2-step closed-loop dynamics unrolling, and **Sliced-Wasserstein Isotropic Gaussian Matching (`SIGReg`)** anti-collapse regularization.

---

## 2. Concentration-Grid Intent-to-Multichannel-Dispense-Action Planner

`SerialDilutionIntentPlanner` maps a user-specified 96-well target solute concentration grid $C_{\text{goal}} \in [0, 1]^{8 \times 12}$ and target well volume grid $V_{\text{goal}} \in \mathbb{R}_+^{8 \times 12}$ to an executable multichannel serial-dilution `ProtocolBatch`:

1. **5-Parameter Multichannel Dispense Space**:
   - `prefill_diluent_ul` (cols `2..8` diluent buffer from trough `96`),
   - `stock_col1_ul` ($1.0\times$ stock analyte from tube `97` into col `1`),
   - `diluent_col1_ul` ($0.0\times$ diluent into col `1` to tune initial concentration $c_0 \le 1.0$),
   - `serial_transfer_ul` (row-parallel `OP_TRANSFER` + `OP_MIX` cascading across cols `1 -> 2 -> ... -> 8`),
   - `final_discard_ul` (equalizing discard from col `8` to waste trough `98`).
2. **Inverse-Dynamics Warm-Started Latent CEM + Batched Integer Tenth-Microliter Shield**:
   - Candidates are proposed around an analytical + inverse-dynamics hybrid prior, scored in `CorpusPlateJEPA` latent space and exact batched `rehearse_96well_protocols` simulation, and shielded by `shield_serial_dilution_params` + `check_protocols_batched` so transient mixing peaks (`prefill_ul + serial_transfer_ul <= 300 uL`), source dead volumes, pipette ranges, and exact `int64` mass conservation hold with **0.0% overflow or underflow violations** even under $2.8\times$ boundary-stress volume intents.

---

## 3. Sci-ML Honesty Checklist

- **Immutable Specification**: `@dataclass(frozen=True)` `CorpusPlateJEPASpec`.
- **Zero-Leakage Group Splits & Train-Only Normalization**: `verify_zero_corpus_group_overlap` + `TrainOnlyCorpusScaler`.
- **Baselines, Ablations & Dual Null Controls**: Compares against `dumb_persistence`, `classical_ridge`, `ablation_no_rank_encoding`, and `ablation_no_corpus_metatoken`, and audits counterfactual latent `Sliced-W2` divergence against both $\epsilon$-jitter **Inert Null** and shuffled **Random Null** perturbations (`SNR > 2.5`).
