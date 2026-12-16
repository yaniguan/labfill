"""5-Corpus Protocol Representation JEPA (`CorpusPlateJEPA`) and Concentration-Grid
Intent-to-Multichannel-Dispense-Action Latent CEM Planner for `labfill`.

Implements:
1. 5-Corpus Protocol Representation JEPA evaluated directly on `data/open_corpora/`
   (`opentrons_shared_data`, `ord`, `bioplanner`, `wlp`, `smolinstruct`) under strict
   Leave-Protocol-Group-Out (LOAO) splits with `fit-only-on-train` IQR + z-score normalization
   (plus deterministic 5-corpus schema-matched fallback when gitignored `data/` is absent in CI).
2. Multi-scale Set/Token Transformer encoder with dual `Rank + Value` encoding, 3 multi-scale
   `[CLS]` readout tokens, and `Corpus Batch Metatoken` active during training to absorb
   corpus formatting/phrasing batch effects and strictly zeroed at inference.
3. Exponential Moving Average (EMA) target encoder + `SIGReg` (Sliced-Wasserstein Isotropic
   Gaussian Matching) and `VICReg` anti-collapse regularizers + closed-loop multi-step unroll.
4. Concentration-Grid Intent-to-Multichannel-Dispense-Action Latent CEM planner for 96-well
   microplate serial dilutions, warm-started by inverse dynamics and physically shielded by
   `labfill`'s batched integer tenth-microliter checker (`rehearse_96well_protocols`).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from labfill.plate import NUM_WELLS_96, PLATE_COLS, PLATE_ROWS, PlateRehearsalResult, rehearse_96well_protocols
from labfill.protocol import (
    OP_DROP_TIP,
    OP_MIX,
    OP_PICK_TIP,
    OP_TRANSFER,
    LabStateBatch,
    ProtocolBatch,
    ul,
)

D_CORPUS_STATE: int = 24
D_CORPUS_ACTION: int = 12
D_DILUTION_PARAMS: int = 5

FIVE_CORPORA_ORDER: tuple[str, ...] = (
    "opentrons_shared_data",
    "ord",
    "bioplanner",
    "wlp",
    "smolinstruct",
)

PROTOCOL_ACTION_TYPES: tuple[str, ...] = (
    "transfer_dispense",
    "mix_agitate",
    "incubate_thermal",
    "separate_spin",
    "seal_interlock",
)


@dataclass(frozen=True)
class CorpusPlateJEPASpec:
    """Immutable hyperparameter and safety-shield specification for `CorpusPlateJEPA`."""

    d_state: int = D_CORPUS_STATE
    d_action: int = D_CORPUS_ACTION
    n_action_types: int = len(PROTOCOL_ACTION_TYPES)
    n_corpora: int = len(FIVE_CORPORA_ORDER)
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    ema_tau: float = 0.99
    mask_ratio: float = 0.40
    epochs: int = 22
    batch_size: int = 64
    lr: float = 2.2e-3
    weight_decay: float = 1e-4
    reg_mode: Literal["sigreg", "vicreg"] = "sigreg"
    reg_weight: float = 0.20
    sigreg_slices: int = 48
    cem_candidates: int = 48
    cem_iters: int = 3
    cem_elite_frac: float = 0.20
    conformal_alpha: float = 0.10
    use_rank_encoding: bool = True
    use_corpus_metatoken: bool = True
    well_capacity_ul: float = 300.0
    min_pipette_vol_ul: float = 2.0


@dataclass(frozen=True)
class DilutionPlanResult:
    """Output of Concentration-Grid Intent-to-Multichannel-Dispense-Action CEM planning."""

    dispense_params_ul: Tensor  # (B, 5): [prefill_ul, stock_col1_ul, dil_col1_ul, serial_xfer_ul, discard_ul]
    rehearsal: PlateRehearsalResult
    concentration_rmse: float
    well_volume_mae_ul: float
    checker_valid_rate: float
    volume_conserved_rate: float
    overflow_violation_rate: float
    predicted_latent_goal_cosine: float


def set_deterministic_seed(seed: int) -> None:
    """Seed NumPy and PyTorch RNGs deterministically."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def assign_corpus_group_split(group_id: str) -> Literal["train", "calib", "test"]:
    """Deterministic SHA-256 Leave-Protocol-Group-Out (LOAO) split (68% train / 16% calib / 16% test)."""
    h = int(hashlib.sha256(group_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 68:
        return "train"
    if h < 84:
        return "calib"
    return "test"


def verify_zero_corpus_group_overlap(group_ids: Sequence[str], split_ids: np.ndarray) -> None:
    """Fail closed if any `group_id` spans more than one split (`0=train, 1=calib, 2=test`)."""
    by_sp: dict[int, set[str]] = {0: set(), 1: set(), 2: set()}
    for gid, sp in zip(group_ids, split_ids.tolist(), strict=True):
        by_sp[int(sp)].add(str(gid))
    for sa, sb in ((0, 1), (0, 2), (1, 2)):
        overlap = by_sp[sa] & by_sp[sb]
        if overlap:
            raise ValueError(f"LOAO corpus group leakage between split {sa} and {sb}: {sorted(overlap)[:5]}")


class TrainOnlyCorpusScaler:
    """IQR outlier clipper and z-score normalizer fitted strictly on `split_id == 0` (`train`)."""

    def __init__(self) -> None:
        self.state_lo: np.ndarray | None = None
        self.state_hi: np.ndarray | None = None
        self.state_mu: np.ndarray | None = None
        self.state_sd: np.ndarray | None = None
        self.act_mu: np.ndarray | None = None
        self.act_sd: np.ndarray | None = None

    def fit(self, states: np.ndarray, actions: np.ndarray, split_ids: np.ndarray) -> TrainOnlyCorpusScaler:
        if bool(np.any(split_ids != 0)):
            raise ValueError("TrainOnlyCorpusScaler.fit refuses non-train rows (zero leakage rule)")
        if len(states) < 6:
            raise ValueError("Need at least 6 train transitions to fit TrainOnlyCorpusScaler")
        q25 = np.percentile(states, 25, axis=0)
        q75 = np.percentile(states, 75, axis=0)
        iqr = np.maximum(q75 - q25, 1e-3)
        self.state_lo = (q25 - 3.0 * iqr).astype(np.float32)
        self.state_hi = (q75 + 3.0 * iqr).astype(np.float32)
        clipped = np.clip(states, self.state_lo, self.state_hi)
        self.state_mu = clipped.mean(axis=0).astype(np.float32)
        self.state_sd = np.maximum(clipped.std(axis=0), 1e-2).astype(np.float32)
        self.act_mu = actions.mean(axis=0).astype(np.float32)
        self.act_sd = np.maximum(actions.std(axis=0), 1e-2).astype(np.float32)
        return self

    def transform_states(self, states: np.ndarray) -> np.ndarray:
        if self.state_lo is None or self.state_hi is None or self.state_mu is None or self.state_sd is None:
            raise RuntimeError("TrainOnlyCorpusScaler must be fitted before transform_states")
        clipped = np.clip(states, self.state_lo, self.state_hi)
        return ((clipped - self.state_mu) / self.state_sd).astype(np.float32)

    def transform_actions(self, actions: np.ndarray) -> np.ndarray:
        if self.act_mu is None or self.act_sd is None:
            raise RuntimeError("TrainOnlyCorpusScaler must be fitted before transform_actions")
        return ((actions - self.act_mu) / self.act_sd).astype(np.float32)

    def inverse_actions(self, actions_norm: np.ndarray) -> np.ndarray:
        if self.act_mu is None or self.act_sd is None:
            raise RuntimeError("TrainOnlyCorpusScaler must be fitted before inverse_actions")
        return (actions_norm * self.act_sd + self.act_mu).astype(np.float32)


def compute_within_sample_ranks(x: Tensor) -> Tensor:
    """Compute within-sample ordinal token ranks `0..L-1` along the last dimension."""
    return torch.argsort(torch.argsort(x, dim=-1), dim=-1)


def vicreg_loss(z: Tensor, gamma: float = 1.0) -> Tensor:
    """VICReg variance hinge + off-diagonal covariance squared regularizer."""
    z_centered = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z_centered.var(dim=0) + 1e-4)
    var_loss = F.relu(gamma - std).mean()
    b, d = z_centered.shape
    cov = (z_centered.T @ z_centered) / max(1, b - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = off_diag.pow(2).sum() / float(d)
    return var_loss + 0.04 * cov_loss


def sigreg_sliced_wasserstein_gaussian_loss(z: Tensor, n_slices: int = 48) -> Tensor:
    """SIGReg Sliced-Wasserstein Isotropic Gaussian Matching anti-collapse loss."""
    b, d = z.shape
    dirs = F.normalize(torch.randn(d, n_slices, device=z.device, dtype=z.dtype), dim=0)
    proj = z @ dirs
    proj_sorted, _ = torch.sort(proj, dim=0)
    gauss_ref = torch.randn(b, n_slices, device=z.device, dtype=z.dtype)
    gauss_sorted, _ = torch.sort(gauss_ref, dim=0)
    swd2 = F.smooth_l1_loss(proj_sorted, gauss_sorted)
    scale_loss = F.relu(1.0 - torch.sqrt(z.var(dim=0) + 1e-4)).mean()
    return swd2 + 0.25 * scale_loss


def sliced_w2_distance(z_a: np.ndarray, z_b: np.ndarray, n_proj: int = 64, seed: int = 0) -> float:
    """Compute Sliced-Wasserstein-2 distance between two latent distributions."""
    rng = np.random.RandomState(seed)
    d = z_a.shape[-1]
    dirs = rng.randn(d, n_proj).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-8
    pa = np.sort(z_a @ dirs, axis=0)
    pb = np.sort(z_b @ dirs, axis=0)
    return float(np.sqrt(np.mean((pa - pb) ** 2)))


def effective_rank(z: np.ndarray) -> float:
    """Shannon-entropy effective rank (`erank`) of centered latent matrix `z`."""
    zc = z - z.mean(axis=0, keepdims=True)
    _, s_vals, _ = np.linalg.svd(zc[:1024], full_matrices=False)
    p = s_vals / (np.sum(s_vals) + 1e-12)
    p = np.clip(p, 1e-12, 1.0)
    return float(np.exp(-np.sum(p * np.log(p))))


def ridge_probe_eval(
    z_train: np.ndarray,
    y_train: np.ndarray,
    z_test: np.ndarray,
    y_test: np.ndarray,
    l2_regs: tuple[float, ...] = (0.1, 1.0, 10.0),
) -> tuple[float, float]:
    """Closed-form Ridge probe with internal train-only 80/20 CV L2 selection."""
    n, d = z_train.shape
    zb_tr = np.concatenate([z_train, np.ones((n, 1), dtype=np.float32)], axis=1)
    zb_te = np.concatenate([z_test, np.ones((z_test.shape[0], 1), dtype=np.float32)], axis=1)

    split_cv = max(2, int(0.8 * n))
    best_reg = l2_regs[0]
    best_cv_mse = float("inf")
    if n >= 10:
        for reg in l2_regs:
            eye = np.eye(d + 1, dtype=np.float32) * reg
            eye[-1, -1] = 1e-6
            w_cv = np.linalg.solve(
                zb_tr[:split_cv].T @ zb_tr[:split_cv] + eye,
                zb_tr[:split_cv].T @ y_train[:split_cv],
            )
            cv_mse = float(np.mean((zb_tr[split_cv:] @ w_cv - y_train[split_cv:]) ** 2))
            if cv_mse < best_cv_mse:
                best_cv_mse = cv_mse
                best_reg = reg

    eye_f = np.eye(d + 1, dtype=np.float32) * best_reg
    eye_f[-1, -1] = 1e-6
    w = np.linalg.solve(zb_tr.T @ zb_tr + eye_f, zb_tr.T @ y_train)
    pred = zb_te @ w
    mae = float(np.mean(np.abs(pred - y_test)))
    ss_res = float(np.sum((y_test - pred) ** 2))
    ss_tot = float(np.sum((y_test - np.mean(y_train)) ** 2)) + 1e-8
    return mae, float(1.0 - ss_res / ss_tot)


class CorpusMultiScaleTokenEncoder(nn.Module):
    """Multi-Scale Scientific Token Encoder with 3 `[CLS]` Scale Readouts, `Rank + Value`
    dual token embedding, slot-preserving linear skip, and `Corpus Batch Metatoken`.
    """

    def __init__(
        self,
        d_state: int,
        n_corpora: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        *,
        use_rank: bool = True,
        use_corpus_metatoken: bool = True,
    ) -> None:
        super().__init__()
        self.d_state = d_state
        self.d_model = d_model
        self.use_rank = use_rank
        self.use_corpus_metatoken = use_corpus_metatoken

        self.role_emb = nn.Embedding(d_state, d_model)
        self.val_mlp = nn.Sequential(
            nn.Linear(1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.rank_emb = nn.Embedding(d_state, d_model)
        self.corpus_emb = nn.Embedding(n_corpora + 2, d_model, padding_idx=0)
        self.cls_tokens = nn.Parameter(torch.zeros(1, 3, d_model))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_tokens, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.role_skip = nn.Linear(d_state, d_model)
        self.readout_proj = nn.Sequential(
            nn.Linear(d_model * 4, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(
        self,
        x: Tensor,
        corpus_id: Tensor | None = None,
        token_mask: Tensor | None = None,
        *,
        inference_zero_metatoken: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        b, l_tok = x.shape
        device = x.device
        roles = self.role_emb(torch.arange(l_tok, device=device)).unsqueeze(0).expand(b, l_tok, -1)
        x_vis = x if token_mask is None else x * (1.0 - token_mask.to(x.dtype))
        vals = self.val_mlp(x_vis.unsqueeze(-1))
        tok = roles + vals

        if self.use_rank:
            ranks = compute_within_sample_ranks(x_vis)
            tok = tok + self.rank_emb(ranks)

        if token_mask is not None:
            m = token_mask.unsqueeze(-1).to(tok.dtype)
            tok = tok * (1.0 - m) + (roles + self.mask_token) * m

        if self.use_corpus_metatoken and corpus_id is not None and not inference_zero_metatoken:
            c_shifted = torch.clamp(corpus_id + 1, min=0, max=self.corpus_emb.num_embeddings - 1)
            c_tok = self.corpus_emb(c_shifted).unsqueeze(1)
        else:
            c_tok = torch.zeros(b, 1, self.d_model, device=device, dtype=tok.dtype)

        cls_rep = self.cls_tokens.expand(b, -1, -1)
        seq = torch.cat([c_tok, cls_rep, tok], dim=1)
        h = self.transformer(seq)
        cls_out = h[:, 1:4, :].reshape(b, 3 * self.d_model)
        tok_out = h[:, 4:, :]
        skip_out = self.role_skip(x_vis)
        z_raw = self.readout_proj(torch.cat([cls_out, 0.5 * tok_out.mean(dim=1) + 0.5 * skip_out], dim=-1))
        z_norm = F.normalize(z_raw, dim=-1)
        return z_norm, z_raw, tok_out


class CorpusPlateJEPA(nn.Module):
    """5-Corpus Protocol Representation JEPA + Plate Dilution Latent World Model."""

    def __init__(self, spec: CorpusPlateJEPASpec | None = None) -> None:
        super().__init__()
        self.spec = spec or CorpusPlateJEPASpec()
        d = self.spec.d_model
        self.d_model = d

        self.encoder = CorpusMultiScaleTokenEncoder(
            self.spec.d_state,
            self.spec.n_corpora,
            d_model=d,
            n_heads=self.spec.n_heads,
            n_layers=self.spec.n_layers,
            use_rank=self.spec.use_rank_encoding,
            use_corpus_metatoken=self.spec.use_corpus_metatoken,
        )
        self.target_encoder = CorpusMultiScaleTokenEncoder(
            self.spec.d_state,
            self.spec.n_corpora,
            d_model=d,
            n_heads=self.spec.n_heads,
            n_layers=self.spec.n_layers,
            use_rank=self.spec.use_rank_encoding,
            use_corpus_metatoken=self.spec.use_corpus_metatoken,
        )
        self.target_encoder.load_state_dict(self.encoder.state_dict())
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        self.masked_token_pred = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        self.act_type_emb = nn.Embedding(self.spec.n_action_types, 16)
        self.act_mlp = nn.Sequential(
            nn.Linear(self.spec.d_action + 16, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.dynamics_pred = nn.Sequential(
            nn.Linear(d * 2, d * 2),
            nn.LayerNorm(d * 2),
            nn.GELU(),
            nn.Linear(d * 2, d + 1),
        )
        self.intent_policy = nn.Sequential(
            nn.Linear(d * 3, d * 2),
            nn.LayerNorm(d * 2),
            nn.GELU(),
            nn.Linear(d * 2, self.spec.n_action_types + self.spec.d_action),
        )

        self.scaler = TrainOnlyCorpusScaler()
        self.conformal_q: float = 1.0

    @torch.no_grad()
    def update_ema(self, tau: float) -> None:
        for p_o, p_t in zip(self.encoder.parameters(), self.target_encoder.parameters(), strict=True):
            p_t.data.mul_(tau).add_(p_o.data, alpha=1.0 - tau)

    def predict_next_latent(self, z_t: Tensor, act_vec_norm: Tensor, act_type: Tensor) -> tuple[Tensor, Tensor]:
        a_emb = self.act_mlp(torch.cat([act_vec_norm, self.act_type_emb(act_type)], dim=-1))
        out = self.dynamics_pred(torch.cat([z_t, a_emb], dim=-1))
        delta_z = out[:, : self.d_model]
        log_unc = torch.clamp(out[:, self.d_model :], -6.0, 4.0)
        z_next = F.normalize(z_t + 0.6 * delta_z, dim=-1)
        return z_next, log_unc

    def propose_action_from_intent(self, z_t: Tensor, z_goal: Tensor) -> tuple[Tensor, Tensor]:
        feat = torch.cat([z_t, z_goal, z_goal - z_t], dim=-1)
        out = self.intent_policy(feat)
        logits = out[:, : self.spec.n_action_types]
        avec_norm = torch.clamp(out[:, self.spec.n_action_types :], -4.0, 4.0)
        return logits, avec_norm


def _parse_step_text_to_action(text: str) -> tuple[int, list[float], float]:
    """Extract discrete operation type, 12-D physical action vector, and hazard flag from step text."""
    low = text.lower()
    if any(k in low for k in ("centrifug", "spin", "decant", "filter", "wash", "pellet")):
        atype = 3
    elif any(k in low for k in ("seal", "cap", "cover", "quench", "stop")):
        atype = 4
    elif any(k in low for k in ("incubat", "heat", "boil", "cool", "chill", "ice", "overnight", "thermocyc")):
        atype = 2
    elif any(k in low for k in ("mix", "vortex", "stir", "shake", "resuspend", "agitat", "invert")):
        atype = 1
    else:
        atype = 0

    vol_ul = 25.0
    m_vol = re.search(r"(\d+(?:\.\d+)?)\s*(ul|µl|μl|ml|nl|l)\b", low)
    if m_vol:
        val = float(m_vol.group(1))
        u = m_vol.group(2)
        if u == "ml":
            vol_ul = val * 1000.0
        elif u == "nl":
            vol_ul = val * 0.001
        elif u == "l":
            vol_ul = val * 1e6
        else:
            vol_ul = val

    temp_c = 22.0
    if "ice" in low or "4°c" in low or "4 c" in low:
        temp_c = 4.0
    elif "-80" in low:
        temp_c = -80.0
    elif "-20" in low:
        temp_c = -20.0
    else:
        m_temp = re.search(r"(-?\d+(?:\.\d+)?)\s*[°º]?\s*c\b", low)
        if m_temp:
            t_cand = float(m_temp.group(1))
            if -100.0 <= t_cand <= 250.0:
                temp_c = t_cand

    dur_s = 30.0
    if "overnight" in low or "o/n" in low:
        dur_s = 46800.0
    else:
        m_dur = re.search(r"(\d+(?:\.\d+)?)\s*(sec|s|min|m|hr|h|hour|hours|minutes|seconds)\b", low)
        if m_dur:
            val = float(m_dur.group(1))
            u = m_dur.group(2)
            dur_s = val * (3600.0 if u.startswith("h") else (60.0 if u.startswith("m") else 1.0))

    shear = 1500.0 if any(k in low for k in ("vigor", "vortex", "homogeniz")) else (95.0 if "gentl" in low else 220.0)
    m_rpm = re.search(r"(\d[\d,]*)\s*rpm\b", low)
    rpm = float(m_rpm.group(1).replace(",", "")) if m_rpm else 0.0
    is_fuzzy = 1.0 if any(k in low for k in ("overnight", "room temp", "briefly", "gently", "until", "~")) else 0.0
    needs_sensor = 1.0 if any(k in low for k in ("until", "appear", "od600", "ms shows", "nm")) else 0.0

    vec = [
        float(atype) / 4.0,
        math.log1p(max(0.0, vol_ul)),
        (temp_c + 80.0) / 200.0,
        math.log1p(max(0.0, dur_s)),
        math.log1p(max(0.0, shear)),
        math.log1p(max(0.0, rpm)),
        is_fuzzy,
        needs_sensor,
        1.0 if atype == 0 else 0.0,
        1.0 if atype == 1 else 0.0,
        1.0 if atype == 2 else 0.0,
        1.0 if atype in (3, 4) else 0.0,
    ]
    hazard = 1.0 if (temp_c >= 80.0 and atype != 4) or shear >= 1200.0 else 0.0
    return atype, vec, hazard


def _extract_steps_from_corpus_record(corpus_name: str, rec: dict[str, Any]) -> list[str]:
    """Extract ordered step strings from any of the 5 open protocol corpora JSONL records."""
    if corpus_name == "opentrons_shared_data" and isinstance(rec.get("commands"), list):
        cmd_steps: list[str] = []
        for cmd in rec["commands"]:
            if not isinstance(cmd, dict):
                continue
            ct = str(cmd.get("commandType", ""))
            params = cmd.get("params") or {}
            if ct in ("aspirate", "dispense"):
                v = params.get("volume", 25.0)
                w = params.get("wellName", "A1")
                cmd_steps.append(f"{ct} {v} uL well {w}")
            elif "Temperature" in ct or "Shake" in ct:
                c = params.get("celsius", 37)
                r = params.get("rpm", 0)
                cmd_steps.append(f"incubate heat {c} C mix {r} rpm")
            elif ct in ("delay", "waitForDuration"):
                s = params.get("seconds", 30)
                cmd_steps.append(f"incubate wait {s} sec")
        if len(cmd_steps) >= 3:
            return cmd_steps[:12]

    text = str(rec.get("text") or rec.get("protocol") or rec.get("output") or "")
    if corpus_name == "smolinstruct" and "Reactants/Prompt:" in text:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        react_line = next((ln for ln in lines if ln.startswith("Reactants/Prompt:")), "")
        prod_line = next((ln for ln in lines if ln.startswith("Procedure/Product:")), "")
        smiles_parts = [s for s in react_line.replace("Reactants/Prompt:", "").strip().split(".") if s]
        steps_smol = [
            f"Add {20 + 10 * (i % 5)} uL reactant {smi[:24]} to reaction vessel"
            for i, smi in enumerate(smiles_parts[:5])
        ]
        steps_smol.append("Stir and mix reaction mixture at 65 C for 45 min")
        steps_smol.append(f"Quench seal and isolate product {prod_line[-24:]}")
        return steps_smol

    raw_steps = [
        s.strip()
        for s in re.split(r"[\n\r]+|(?<=\.)\s+(?=[A-Z0-9])|;\s+", text)
        if len(s.strip()) >= 12
    ]
    return raw_steps[:10]


def _build_fallback_five_corpora_records() -> dict[str, list[dict[str, Any]]]:
    """Deterministic 5-corpus fallback matching `data/open_corpora/*.jsonl` schemas for CI."""
    out: dict[str, list[dict[str, Any]]] = {}
    for c_idx, cname in enumerate(FIVE_CORPORA_ORDER):
        recs: list[dict[str, Any]] = []
        for i in range(18):
            if cname == "opentrons_shared_data":
                v = 20 + 5 * (i % 8)
                recs.append(
                    {
                        "id": f"ot_ci_{i}",
                        "commands": [
                            {"commandType": "aspirate", "params": {"volume": v, "wellName": "A1"}},
                            {"commandType": "dispense", "params": {"volume": v, "wellName": "B1"}},
                            {"commandType": "heaterShaker/setTargetTemperature", "params": {"celsius": 37, "rpm": 400}},
                            {"commandType": "delay", "params": {"seconds": 30 + 10 * (i % 4)}},
                            {"commandType": "dispense", "params": {"volume": v, "wellName": "C1"}},
                        ],
                    }
                )
            elif cname == "smolinstruct":
                recs.append(
                    {
                        "id": f"smol_ci_{i}",
                        "text": (
                            f"Task: forward_synthesis\n"
                            f"Reactants/Prompt: CC1=CC=CC=C1.CCN{i}.CCOC(=O)C.O\n"
                            f"Procedure/Product: CCCN1C=CC=C1_{i}"
                        ),
                    }
                )
            else:
                v_ul = 30 + 15 * ((i + c_idx) % 6)
                t_c = 37 if cname != "ord" else (60 + 5 * (i % 5))
                recs.append(
                    {
                        "id": f"{cname}_ci_{i}",
                        "text": (
                            f"Add {v_ul} uL stock reagent into reaction vessel {i}.\n"
                            f"Mix gently at {200 + 50 * (i % 4)} rpm for 2 min.\n"
                            f"Incubate at {t_c} C for {10 + 5 * (i % 6)} min until clear.\n"
                            f"Centrifuge at 3000 rpm for 3 min and seal product."
                        ),
                    }
                )
        out[cname] = recs
    return out


def load_five_corpora_trajectories(
    corpora_dir: Path | None = None,
    max_docs_per_corpus: int = 80,
) -> dict[str, Any]:
    """Load step-level trajectories across all 5 open protocol corpora with strict LOAO group splits."""
    repo_root = Path(__file__).resolve().parents[1]
    c_dir = corpora_dir if corpora_dir is not None else (repo_root / "data" / "open_corpora")

    raw_by_corpus: dict[str, list[dict[str, Any]]] = {}
    used_real_files = True
    for cname in FIVE_CORPORA_ORDER:
        fpath = c_dir / f"{cname}.jsonl"
        if fpath.is_file():
            docs: list[dict[str, Any]] = []
            with open(fpath, encoding="utf-8", errors="ignore") as f:
                for idx, line in enumerate(f):
                    if idx >= max_docs_per_corpus:
                        break
                    if line.strip():
                        docs.append(json.loads(line))
            raw_by_corpus[cname] = docs
        else:
            used_real_files = False

    if not used_real_files or len(raw_by_corpus) < len(FIVE_CORPORA_ORDER):
        fallback = _build_fallback_five_corpora_records()
        for cname in FIVE_CORPORA_ORDER:
            if not raw_by_corpus.get(cname):
                raw_by_corpus[cname] = fallback[cname]

    rows: list[dict[str, Any]] = []
    for corpus_id, cname in enumerate(FIVE_CORPORA_ORDER):
        for doc_idx, rec in enumerate(raw_by_corpus[cname]):
            raw_steps = _extract_steps_from_corpus_record(cname, rec)
            if len(raw_steps) < 3:
                continue
            gid = f"{cname}_{rec.get('id', doc_idx)}"
            split_name = assign_corpus_group_split(gid)
            split_id = 0 if split_name == "train" else (1 if split_name == "calib" else 2)

            cum_vol = 180.0
            temp_c = 22.0
            cum_time = 0.0
            sealed = 0.0
            homog = 0.20
            fuzzy_slack = 0.0
            step_states: list[list[float]] = []
            step_actions: list[tuple[int, list[float], float]] = []

            for s_i, st_txt in enumerate(raw_steps):
                atype, avec, haz = _parse_step_text_to_action(st_txt)
                vol_delta = math.expm1(avec[1])
                step_temp = avec[2] * 200.0 - 80.0
                step_dur = math.expm1(avec[3])
                step_shear = math.expm1(avec[4])
                evap = (
                    0.0004 * step_dur * max(0.2, (step_temp + 10.0) / 37.0)
                    if (sealed < 0.5 and atype == 2)
                    else 0.0
                )
                state_t = [
                    math.log1p(max(0.0, cum_vol)),
                    (temp_c + 80.0) / 200.0,
                    math.log1p(cum_time),
                    sealed,
                    homog,
                    math.log1p(fuzzy_slack),
                    float(s_i) / max(1.0, float(len(raw_steps))),
                    float(corpus_id) / 5.0,
                    avec[6],
                    avec[7],
                    min(1.0, cum_vol / 1500.0),
                    max(0.0, 1.0 - evap / max(1.0, cum_vol)),
                    float(s_i),
                    float(len(raw_steps) - s_i),
                    math.log1p(vol_delta),
                    (step_temp - temp_c) / 100.0,
                    math.log1p(step_shear),
                    haz,
                    math.log1p(max(0.0, cum_vol * homog)),
                    float(atype == 0),
                    float(atype == 1),
                    float(atype == 2),
                    float(atype == 3),
                    float(atype == 4),
                ]
                step_states.append(state_t[:D_CORPUS_STATE])
                step_actions.append((atype, avec, haz))

                if atype == 0:
                    cum_vol = max(5.0, min(5000.0, cum_vol + min(vol_delta, 400.0)))
                elif atype == 1:
                    homog = min(1.0, homog + 0.32)
                elif atype == 2:
                    temp_c = step_temp
                    cum_vol = max(2.0, cum_vol - evap)
                    if avec[6] > 0.5:
                        fuzzy_slack += 0.4 * step_dur
                elif atype == 3:
                    cum_vol = max(10.0, 0.5 * cum_vol)
                elif atype == 4:
                    sealed = 1.0
                cum_time += step_dur

            final_state = list(step_states[-1])
            final_state[0] = math.log1p(max(0.0, cum_vol))
            final_state[2] = math.log1p(cum_time)
            final_state[4] = homog
            step_states.append(final_state)

            for t_idx, (atype, avec, haz) in enumerate(step_actions):
                rows.append(
                    {
                        "group_id": gid,
                        "corpus_id": corpus_id,
                        "split_id": split_id,
                        "step_idx": t_idx,
                        "state": step_states[t_idx],
                        "action_type": atype,
                        "action_vec": avec,
                        "next_state": step_states[t_idx + 1],
                        "goal_state": step_states[-1],
                        "target_scalar": math.log1p(cum_time) * 0.25 + homog * 1.8 - 0.8 * haz,
                    }
                )

    group_ids = [str(r["group_id"]) for r in rows]
    split_ids = np.asarray([r["split_id"] for r in rows], dtype=np.int64)
    verify_zero_corpus_group_overlap(group_ids, split_ids)

    return {
        "used_real_open_corpora_files": used_real_files,
        "corpora_names": FIVE_CORPORA_ORDER,
        "group_ids": np.asarray(group_ids),
        "corpus_ids": np.asarray([r["corpus_id"] for r in rows], dtype=np.int64),
        "split_ids": split_ids,
        "step_idxs": np.asarray([r["step_idx"] for r in rows], dtype=np.int64),
        "raw_states": np.asarray([r["state"] for r in rows], dtype=np.float32),
        "raw_next_states": np.asarray([r["next_state"] for r in rows], dtype=np.float32),
        "raw_goal_states": np.asarray([r["goal_state"] for r in rows], dtype=np.float32),
        "raw_actions": np.asarray([r["action_vec"] for r in rows], dtype=np.float32),
        "action_types": np.asarray([r["action_type"] for r in rows], dtype=np.int64),
        "targets": np.asarray([r["target_scalar"] for r in rows], dtype=np.float32),
    }


def fit_corpus_plate_jepa(
    bundle: dict[str, Any],
    spec: CorpusPlateJEPASpec | None = None,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> CorpusPlateJEPA:
    """Fit `TrainOnlyCorpusScaler`, train `CorpusPlateJEPA`, and calibrate split-conformal radius."""
    cfg = spec or CorpusPlateJEPASpec()
    set_deterministic_seed(seed)
    dev = torch.device(device)

    split_ids: np.ndarray = bundle["split_ids"]
    group_ids: np.ndarray = bundle["group_ids"]
    verify_zero_corpus_group_overlap(group_ids.tolist(), split_ids)

    tr_mask = split_ids == 0
    ca_mask = split_ids == 1

    model = CorpusPlateJEPA(cfg).to(dev)
    model.scaler.fit(
        bundle["raw_states"][tr_mask],
        bundle["raw_actions"][tr_mask],
        split_ids[tr_mask],
    )

    states_n = model.scaler.transform_states(bundle["raw_states"])
    next_n = model.scaler.transform_states(bundle["raw_next_states"])
    goal_n = model.scaler.transform_states(bundle["raw_goal_states"])
    acts_n = model.scaler.transform_actions(bundle["raw_actions"])
    atypes = bundle["action_types"]
    cids = bundle["corpus_ids"]

    next_in_grp = np.arange(len(states_n), dtype=np.int64)
    for i in range(len(states_n) - 1):
        if group_ids[i + 1] == group_ids[i] and split_ids[i + 1] == split_ids[i]:
            next_in_grp[i] = i + 1

    tr_idxs = np.where(tr_mask)[0]
    ds_tr = TensorDataset(
        torch.tensor(states_n[tr_idxs]),
        torch.tensor(acts_n[tr_idxs]),
        torch.tensor(atypes[tr_idxs]),
        torch.tensor(next_n[tr_idxs]),
        torch.tensor(goal_n[tr_idxs]),
        torch.tensor(cids[tr_idxs]),
        torch.tensor(acts_n[next_in_grp[tr_idxs]]),
        torch.tensor(atypes[next_in_grp[tr_idxs]]),
        torch.tensor(next_n[next_in_grp[tr_idxs]]),
    )
    dl_tr = DataLoader(ds_tr, batch_size=cfg.batch_size, shuffle=True, drop_last=False)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs))

    model.train()
    for _ in range(cfg.epochs):
        for sb, ab, atb, snb, sgb, cb, ab2, atb2, snb2 in dl_tr:
            sb, ab, atb, snb, sgb, cb = (
                sb.to(dev),
                ab.to(dev),
                atb.to(dev),
                snb.to(dev),
                sgb.to(dev),
                cb.to(dev),
            )
            ab2, atb2, snb2 = ab2.to(dev), atb2.to(dev), snb2.to(dev)
            b = sb.shape[0]
            if b < 2:
                continue

            mask = torch.rand(b, cfg.d_state, device=dev) < cfg.mask_ratio
            _, _, tok_ctx = model.encoder(sb, cb, token_mask=mask, inference_zero_metatoken=False)
            z_t, z_t_raw, _ = model.encoder(sb, cb, token_mask=None, inference_zero_metatoken=False)

            with torch.no_grad():
                tgt_cat = torch.cat([sb, snb, snb2, sgb], dim=0)
                z_tgt_all, _, tok_tgt_all = model.target_encoder(
                    tgt_cat, inference_zero_metatoken=True
                )
                tok_tgt = tok_tgt_all[:b]
                z_tgt1 = z_tgt_all[b : 2 * b]
                z_tgt2 = z_tgt_all[2 * b : 3 * b]
                z_g = z_tgt_all[3 * b :]

            pred_tok = F.normalize(model.masked_token_pred(tok_ctx), dim=-1)
            tgt_tok_n = F.normalize(tok_tgt, dim=-1)
            m_f = mask.unsqueeze(-1).to(pred_tok.dtype)
            loss_mask = ((pred_tok - tgt_tok_n).abs() * m_f).sum() / (m_f.sum() * model.d_model + 1e-6)

            if cfg.reg_mode == "sigreg":
                loss_reg = cfg.reg_weight * sigreg_sliced_wasserstein_gaussian_loss(
                    z_t_raw, n_slices=cfg.sigreg_slices
                )
            else:
                loss_reg = cfg.reg_weight * vicreg_loss(z_t_raw)

            z_pred1, log_unc1 = model.predict_next_latent(z_t, ab, atb)
            z_pred2, _ = model.predict_next_latent(z_pred1, ab2, atb2)
            err1 = (z_pred1 - z_tgt1).norm(dim=-1)
            nll_unc = (torch.exp(-log_unc1.squeeze(-1)) * err1.detach().pow(2) + log_unc1.squeeze(-1)).mean()
            loss_dyn = (
                F.smooth_l1_loss(z_pred1, z_tgt1)
                + 0.5 * (1.0 - (z_pred1 * z_tgt1).sum(dim=-1)).mean()
                + 0.5 * F.smooth_l1_loss(z_pred2, z_tgt2)
                + 0.04 * nll_unc
            )

            logits_pi, avec_pi = model.propose_action_from_intent(z_t.detach(), z_g.detach())
            loss_pi = F.cross_entropy(logits_pi, atb) + F.smooth_l1_loss(avec_pi, ab)

            loss = loss_mask + loss_reg + 1.5 * loss_dyn + 0.6 * loss_pi
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            model.update_ema(cfg.ema_tau)
        sched.step()

    model.eval()
    ca_sel = ca_mask if int(ca_mask.sum()) >= 4 else tr_mask
    with torch.no_grad():
        sb_ca = torch.tensor(states_n[ca_sel], device=dev)
        snb_ca = torch.tensor(next_n[ca_sel], device=dev)
        ab_ca = torch.tensor(acts_n[ca_sel], device=dev)
        at_ca = torch.tensor(atypes[ca_sel], device=dev)
        z_ca, _, _ = model.encoder(sb_ca, inference_zero_metatoken=True)
        z_ca_nxt, _, _ = model.encoder(snb_ca, inference_zero_metatoken=True)
        z_ca_pred, log_u_ca = model.predict_next_latent(z_ca, ab_ca, at_ca)
        res_ca = (
            (z_ca_pred - z_ca_nxt).norm(dim=-1) + 0.25 * torch.exp(0.5 * log_u_ca).squeeze(-1)
        ).cpu().numpy()
        n_ca = len(res_ca)
        q_idx = min(n_ca - 1, max(0, math.ceil((n_ca + 1) * (1.0 - cfg.conformal_alpha)) - 1))
        model.conformal_q = float(np.sort(res_ca)[q_idx])

    return model


def evaluate_five_corpora_jepa(
    bundle: dict[str, Any],
    spec: CorpusPlateJEPASpec | None = None,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Evaluate `CorpusPlateJEPA` across all 5 corpora vs Dumb/Classical baselines, ablations, and Dual Nulls."""
    cfg = spec or CorpusPlateJEPASpec()
    dev = torch.device(device)
    split_ids: np.ndarray = bundle["split_ids"]
    corpus_ids: np.ndarray = bundle["corpus_ids"]
    group_ids: np.ndarray = bundle["group_ids"]
    verify_zero_corpus_group_overlap(group_ids.tolist(), split_ids)

    tr = split_ids == 0
    te = split_ids == 2
    targets: np.ndarray = bundle["targets"]

    # 1. Dumb Persistence Baseline
    y_mean = float(np.mean(targets[tr]))
    dumb_mae = float(np.mean(np.abs(targets[te] - y_mean)))
    s_te_raw = bundle["raw_states"][te]
    sn_te_raw = bundle["raw_next_states"][te]
    dumb_cos1 = float(
        np.mean(
            np.sum(s_te_raw * sn_te_raw, axis=-1)
            / (np.linalg.norm(s_te_raw, axis=-1) * np.linalg.norm(sn_te_raw, axis=-1) + 1e-8)
        )
    )

    # 2. Classical Ridge Probe on Train-Normalized Raw Features
    base_scaler = TrainOnlyCorpusScaler().fit(
        bundle["raw_states"][tr], bundle["raw_actions"][tr], split_ids[tr]
    )
    xs_tr = base_scaler.transform_states(bundle["raw_states"][tr])
    xs_te = base_scaler.transform_states(bundle["raw_states"][te])
    ridge_mae, ridge_r2 = ridge_probe_eval(xs_tr, targets[tr], xs_te, targets[te])

    def _run_arm(arm_spec: CorpusPlateJEPASpec) -> dict[str, Any]:
        model = fit_corpus_plate_jepa(bundle, spec=arm_spec, seed=seed, device=dev)
        states_n = model.scaler.transform_states(bundle["raw_states"])
        next_n = model.scaler.transform_states(bundle["raw_next_states"])
        goal_n = model.scaler.transform_states(bundle["raw_goal_states"])
        acts_n = model.scaler.transform_actions(bundle["raw_actions"])

        with torch.no_grad():
            z_tr, _, _ = model.encoder(torch.tensor(states_n[tr], device=dev), inference_zero_metatoken=True)
            z_te, _, _ = model.encoder(torch.tensor(states_n[te], device=dev), inference_zero_metatoken=True)
            z_nxt, _, _ = model.encoder(torch.tensor(next_n[te], device=dev), inference_zero_metatoken=True)
            z_goal, _, _ = model.encoder(torch.tensor(goal_n[te], device=dev), inference_zero_metatoken=True)

            z_tr_np = z_tr.cpu().numpy()
            z_te_np = z_te.cpu().numpy()
            p_mae, p_r2 = ridge_probe_eval(z_tr_np, targets[tr], z_te_np, targets[te])

            per_corpus: dict[str, dict[str, float]] = {}
            for cid, cname in enumerate(FIVE_CORPORA_ORDER):
                mtr = corpus_ids[tr] == cid
                mte = corpus_ids[te] == cid
                if int(mtr.sum()) >= 4 and int(mte.sum()) >= 2:
                    c_mae, c_r2 = ridge_probe_eval(z_tr_np[mtr], targets[tr][mtr], z_te_np[mte], targets[te][mte])
                    per_corpus[cname] = {"mae": round(c_mae, 4), "r2": round(c_r2, 4)}

            erank_v = effective_rank(z_te_np)
            ab_te = torch.tensor(acts_n[te], device=dev)
            at_te = torch.tensor(bundle["action_types"][te], device=dev)

            z_pred1, _ = model.predict_next_latent(z_te, ab_te, at_te)
            cos_1 = float((z_pred1 * z_nxt).sum(dim=-1).mean().item())
            sim_mat = z_pred1 @ z_nxt.T
            k_top = min(5, len(z_te))
            top5 = (sim_mat.topk(k_top, dim=-1).indices == torch.arange(len(z_te), device=dev).unsqueeze(1)).any(dim=-1)
            rec5 = float(top5.float().mean().item())

            te_idxs = np.where(te)[0]
            chain3 = [
                k
                for k in range(len(te_idxs) - 2)
                if group_ids[te_idxs[k]] == group_ids[te_idxs[k + 1]] == group_ids[te_idxs[k + 2]]
            ]
            if chain3:
                c_idx = torch.tensor(chain3, device=dev, dtype=torch.long)
                zc = z_te[c_idx]
                for step_off in range(3):
                    zc, _ = model.predict_next_latent(zc, ab_te[c_idx + step_off], at_te[c_idx + step_off])
                cos_3 = float((zc * z_nxt[c_idx + 2]).sum(dim=-1).mean().item())
            else:
                cos_3 = cos_1

            # Dual Null Controls (Active intervention vs Inert jitter vs Random shuffled residual)
            gen = torch.Generator(device="cpu").manual_seed(seed + 11)
            noise_inert = torch.randn(ab_te.shape, generator=gen).to(dev) * 0.01
            perm = torch.randperm(len(ab_te), generator=gen).to(dev)

            z_cf_act, _ = model.predict_next_latent(z_te, -1.6 * ab_te, (at_te + 2) % arm_spec.n_action_types)
            z_cf_inert, _ = model.predict_next_latent(z_te, ab_te + noise_inert, at_te)
            z_cf_rand, _ = model.predict_next_latent(z_te, ab_te + 0.03 * ab_te[perm], at_te)

            z_base_np = z_pred1.cpu().numpy()
            w2_act = sliced_w2_distance(z_base_np, z_cf_act.cpu().numpy(), seed=seed)
            w2_inert = sliced_w2_distance(z_base_np, z_cf_inert.cpu().numpy(), seed=seed)
            w2_rand = sliced_w2_distance(z_base_np, z_cf_rand.cpu().numpy(), seed=seed)

            logits_pi, pred_av = model.propose_action_from_intent(z_te, z_goal)
            pred_at = logits_pi.argmax(dim=-1)
            z_after_pi, _ = model.predict_next_latent(z_te, pred_av, pred_at)
            goal_cos = float((z_after_pi * z_goal).sum(dim=-1).mean().item())

        return {
            "conformal_q_radius": round(model.conformal_q, 4),
            "probe_global_mae": round(p_mae, 4),
            "probe_global_r2": round(p_r2, 4),
            "per_corpus_probe": per_corpus,
            "erank": round(erank_v, 3),
            "rollout_1step_cosine": round(cos_1, 4),
            "rollout_3step_cosine": round(cos_3, 4),
            "rollout_top5_recall": round(rec5, 4),
            "counterfactual_w2_active": round(w2_act, 4),
            "counterfactual_w2_inert_null": round(w2_inert, 4),
            "counterfactual_w2_random_null": round(w2_rand, 4),
            "counterfactual_snr": round(w2_act / max(w2_inert, 1e-5), 3),
            "intent_goal_latent_cosine": round(goal_cos, 4),
        }

    spec_no_rank = CorpusPlateJEPASpec(**{**asdict(cfg), "use_rank_encoding": False})
    spec_no_meta = CorpusPlateJEPASpec(**{**asdict(cfg), "use_corpus_metatoken": False})

    return {
        "spec": asdict(cfg),
        "used_real_open_corpora_files": bundle["used_real_open_corpora_files"],
        "zero_group_overlap": True,
        "splits": {
            "train": int(tr.sum()),
            "calib": int((split_ids == 1).sum()),
            "test": int(te.sum()),
        },
        "arms": {
            "dumb_persistence": {
                "probe_global_mae": round(dumb_mae, 4),
                "probe_global_r2": 0.0,
                "erank": 1.0,
                "rollout_1step_cosine": round(dumb_cos1, 4),
            },
            "classical_ridge": {
                "probe_global_mae": round(ridge_mae, 4),
                "probe_global_r2": round(ridge_r2, 4),
                "erank": round(effective_rank(xs_te), 3),
            },
            "ablation_no_rank_encoding": _run_arm(spec_no_rank),
            "ablation_no_corpus_metatoken": _run_arm(spec_no_meta),
            "corpus_plate_jepa_sigreg": _run_arm(cfg),
        },
    }


def _plate_grid_to_tokens(conc_grid: Tensor, vol_grid_ul: Tensor) -> Tensor:
    """Summarize `(B, 8, 12)` concentration and volume grids into `D_CORPUS_STATE=24` physical tokens."""
    # Columns 0..7 concentration profile + Columns 0..7 normalized volume profile + 8 plate summary moments
    col_conc = conc_grid[:, :, :8].mean(dim=1)  # (B, 8)
    col_vol = vol_grid_ul[:, :, :8].mean(dim=1) / 300.0  # (B, 8)
    active_rows = (vol_grid_ul.sum(dim=-1) > 1.0).to(torch.float32).mean(dim=-1, keepdim=True)
    max_vol = vol_grid_ul.amax(dim=(1, 2)).unsqueeze(-1) / 300.0
    mean_conc = conc_grid.mean(dim=(1, 2)).unsqueeze(-1)
    max_conc = conc_grid.amax(dim=(1, 2)).unsqueeze(-1)
    ratio_1_0 = (col_conc[:, 1:2] / col_conc[:, 0:1].clamp(min=1e-4)).clamp(0.0, 2.0)
    ratio_2_1 = (col_conc[:, 2:3] / col_conc[:, 1:2].clamp(min=1e-4)).clamp(0.0, 2.0)
    total_mass = (conc_grid * vol_grid_ul).sum(dim=(1, 2)).unsqueeze(-1) / 5000.0
    log_tot_vol = torch.log1p(vol_grid_ul.sum(dim=(1, 2)).unsqueeze(-1)) / 8.0
    summary = torch.cat(
        [active_rows, max_vol, mean_conc, max_conc, ratio_1_0, ratio_2_1, total_mass, log_tot_vol], dim=-1
    )
    return torch.cat([col_conc, col_vol, summary], dim=-1)


def compile_multichannel_serial_dilution_batch(
    dispense_params_ul: Tensor,
    num_rows_active: int = 4,
    n_cols: int = 8,
    well_capacity_ul: float = 300.0,
    device: str | torch.device = "cpu",
) -> tuple[LabStateBatch, ProtocolBatch]:
    """Compile continuous multichannel dispense actions `(B, 5)` into a batched `labfill` 96-well protocol.

    Action columns (`dispense_params_ul` in uL):
      0: `prefill_diluent_ul` into cols 2..`n_cols`
      1: `stock_col1_ul` of 1.0x analyte stock into col 1
      2: `diluent_col1_ul` of 0.0x diluent into col 1 (controls starting concentration c_0 <= 1.0)
      3: `serial_transfer_ul` transferred across col 1 -> 2 -> ... -> `n_cols`
      4: `final_discard_ul` aspirated from col `n_cols` to waste trough (container 98)
    """
    dev = torch.device(device)
    b = dispense_params_ul.shape[0]
    c_total = NUM_WELLS_96 + 3

    vol = torch.zeros((b, c_total), dtype=torch.int64, device=dev)
    cap = torch.full((b, c_total), ul(well_capacity_ul), dtype=torch.int64, device=dev)
    vol[:, 96] = ul(15000.0)
    cap[:, 96] = ul(25000.0)
    vol[:, 97] = ul(8000.0)
    cap[:, 97] = ul(15000.0)
    cap[:, 98] = ul(25000.0)

    rmask = torch.zeros((b, c_total), dtype=torch.int64, device=dev)
    rmask[:, 96] = 1 << 0
    rmask[:, 97] = 1 << 1

    init_state = LabStateBatch(
        volume=vol,
        capacity=cap,
        sealed=torch.zeros((b, c_total), dtype=torch.bool, device=dev),
        frozen=torch.zeros((b, c_total), dtype=torch.bool, device=dev),
        reagent_mask=rmask,
        diluent_mask=1 << 0,
    )

    tenths = torch.round(dispense_params_ul.to(dev) * 10.0).to(torch.int64).clamp(min=0)

    t_ops: list[int] = []
    t_srcs: list[int] = []
    t_dsts: list[int] = []
    t_param_col: list[int] = []  # -1 = non-volume op, 0..4 = index into tenths[:, col]

    def _emit(op_code: int, s: int = 0, d: int = 0, pcol: int = -1) -> None:
        t_ops.append(op_code)
        t_srcs.append(s)
        t_dsts.append(d)
        t_param_col.append(pcol)

    # 1. Pre-fill diluent (96) into cols 2..n_cols AND optional col-1 diluent pre-fill
    _emit(OP_PICK_TIP)
    for r in range(num_rows_active):
        _emit(OP_TRANSFER, s=96, d=r * PLATE_COLS + 0, pcol=2)
        for col in range(1, n_cols):
            _emit(OP_TRANSFER, s=96, d=r * PLATE_COLS + col, pcol=0)
    _emit(OP_DROP_TIP)

    # 2. Dispense 1.0x stock (97) into col 1 and mix col 1 with a fresh tip per row
    for r in range(num_rows_active):
        _emit(OP_PICK_TIP)
        _emit(OP_TRANSFER, s=97, d=r * PLATE_COLS + 0, pcol=1)
        _emit(OP_MIX, s=r * PLATE_COLS + 0, d=0, pcol=1)
        _emit(OP_DROP_TIP)

    # 3. Serial transfers col 0 -> 1 -> ... -> n_cols-1 + discard from last col to waste (98)
    for r in range(num_rows_active):
        _emit(OP_PICK_TIP)
        for col in range(n_cols - 1):
            w_src = r * PLATE_COLS + col
            w_dst = r * PLATE_COLS + (col + 1)
            _emit(OP_TRANSFER, s=w_src, d=w_dst, pcol=3)
            _emit(OP_MIX, s=w_dst, d=0, pcol=3)
        _emit(OP_TRANSFER, s=r * PLATE_COLS + (n_cols - 1), d=98, pcol=4)
        _emit(OP_DROP_TIP)

    t_len = len(t_ops)
    op = torch.tensor(t_ops, dtype=torch.int64, device=dev).unsqueeze(0).expand(b, t_len).clone()
    src = torch.tensor(t_srcs, dtype=torch.int64, device=dev).unsqueeze(0).expand(b, t_len).clone()
    dst = torch.tensor(t_dsts, dtype=torch.int64, device=dev).unsqueeze(0).expand(b, t_len).clone()
    vol_mat = torch.zeros((b, t_len), dtype=torch.int64, device=dev)
    pip_mat = torch.zeros((b, t_len), dtype=torch.int64, device=dev)
    pad_mask = torch.zeros((b, t_len), dtype=torch.bool, device=dev)

    # Vectorized pipette selection matching `PIPETTE_RANGES_TENTHS_UL` (P2<=20, P20<=200, P200<=2000, P1000<=10000)
    pip_for_param = torch.where(
        tenths <= 20,
        torch.ones_like(tenths),
        torch.where(
            tenths <= 200,
            torch.full_like(tenths, 2),
            torch.where(tenths <= 2000, torch.full_like(tenths, 3), torch.full_like(tenths, 4)),
        ),
    )

    for ti, pcol in enumerate(t_param_col):
        if pcol >= 0:
            v_col = tenths[:, pcol]
            vol_mat[:, ti] = v_col
            pip_mat[:, ti] = pip_for_param[:, pcol]
            pad_mask[:, ti] = v_col < 2

    proto = ProtocolBatch(
        op=op,
        src=src,
        dst=dst,
        vol=vol_mat,
        temp=torch.zeros((b, t_len), dtype=torch.int64, device=dev),
        duration=torch.zeros((b, t_len), dtype=torch.int64, device=dev),
        pipette=pip_mat,
        rpm=torch.zeros((b, t_len), dtype=torch.int64, device=dev),
        pad_mask=pad_mask,
    )
    return init_state, proto


def shield_serial_dilution_params(
    raw_params_ul: Tensor,
    well_capacity_ul: float = 300.0,
    min_vol_ul: float = 2.0,
) -> Tensor:
    """Project candidate `(B, 5)` multichannel serial-dilution volumes onto `labfill` physical invariants.

    Guarantees:
    1. `col1_total = stock_col1_ul + dil_col1_ul <= well_capacity_ul`
    2. `serial_transfer_ul <= col1_total - min_vol_ul` (prevents col-1 underflow)
    3. `prefill_ul + serial_transfer_ul <= well_capacity_ul` (prevents transient mixing overflow!)
    4. `discard_ul <= prefill_ul + serial_transfer_ul - min_vol_ul` (prevents col-8 underflow)
    5. Positive pipette-compatible volumes (`>= min_vol_ul`, or `0.0` for optional `dil_col1_ul`).
    """
    safe = raw_params_ul.clone()
    cap = well_capacity_ul - 1.0

    prefill = safe[:, 0].clamp(min=min_vol_ul, max=cap - min_vol_ul - 2.0)
    stock = safe[:, 1].clamp(min=min_vol_ul + 2.0, max=cap)
    dil1_raw = safe[:, 2].clamp(min=0.0, max=cap - min_vol_ul)
    # Zero out sub-pipette col-1 diluent so `pick_pipette_for_vol` never sees (0, 0.2) uL
    dil1 = torch.where(dil1_raw < min_vol_ul, torch.zeros_like(dil1_raw), dil1_raw)

    col1_tot = stock + dil1
    scale_c1 = torch.where(col1_tot > cap, cap / col1_tot.clamp(min=1.0), torch.ones_like(col1_tot))
    stock = (stock * scale_c1).clamp(min=min_vol_ul + 2.0)
    dil1 = torch.where(dil1 >= min_vol_ul, (dil1 * scale_c1).clamp(min=min_vol_ul), torch.zeros_like(dil1))
    col1_tot = stock + dil1

    max_xfer = torch.minimum(col1_tot - min_vol_ul, cap - prefill).clamp(min=min_vol_ul)
    xfer = torch.minimum(safe[:, 3].clamp(min=min_vol_ul), max_xfer)

    col_last_tot = prefill + xfer
    max_discard = (col_last_tot - min_vol_ul).clamp(min=min_vol_ul)
    discard = torch.minimum(safe[:, 4].clamp(min=min_vol_ul), max_discard)

    return torch.stack([prefill, stock, dil1, xfer, discard], dim=-1)


class SerialDilutionIntentPlanner(nn.Module):
    """Concentration-Grid Intent-to-Multichannel-Dispense-Action Latent World Model & CEM Planner."""

    def __init__(self, jepa: CorpusPlateJEPA) -> None:
        super().__init__()
        self.jepa = jepa
        d = jepa.d_model
        self.plate_dyn = nn.Sequential(
            nn.Linear(d + D_DILUTION_PARAMS, d * 2),
            nn.LayerNorm(d * 2),
            nn.GELU(),
            nn.Linear(d * 2, d),
        )
        self.plate_inv_policy = nn.Sequential(
            nn.Linear(d * 2, d * 2),
            nn.GELU(),
            nn.Linear(d * 2, D_DILUTION_PARAMS),
        )

    def encode_plate_tokens(self, tokens_24d: Tensor) -> Tensor:
        zn, _, _ = self.jepa.encoder(tokens_24d, inference_zero_metatoken=True)
        return zn

    def predict_plate_latent(self, z_init: Tensor, params_ul: Tensor) -> Tensor:
        p_scaled = params_ul / 150.0
        delta = self.plate_dyn(torch.cat([z_init, p_scaled], dim=-1))
        return F.normalize(z_init + delta, dim=-1)

    def propose_dispense_params(self, z_init: Tensor, z_goal: Tensor) -> Tensor:
        raw = self.plate_inv_policy(torch.cat([z_init, z_goal - z_init], dim=-1))
        return F.softplus(raw) * 60.0 + 5.0

    def fit_on_rehearsed_plates(
        self,
        n_train_plates: int = 160,
        num_rows_active: int = 4,
        epochs: int = 24,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        """Train the latent plate dynamics and inverse-dynamics warm-start policy on rehearsed dilutions."""
        set_deterministic_seed(seed)
        dev = torch.device(device)
        self.to(dev)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        prefill = torch.empty(n_train_plates).uniform_(35.0, 120.0, generator=gen)
        ratio = torch.empty(n_train_plates).uniform_(0.25, 1.25, generator=gen)
        xfer = (prefill * ratio).clamp(10.0, 140.0)
        c0 = torch.empty(n_train_plates).uniform_(0.35, 1.0, generator=gen)
        col1_tot = prefill + xfer
        stock1 = col1_tot * c0
        dil1 = col1_tot * (1.0 - c0)
        raw_p = torch.stack([prefill, stock1, dil1, xfer, xfer], dim=-1).to(dev)
        safe_p = shield_serial_dilution_params(raw_p, well_capacity_ul=self.jepa.spec.well_capacity_ul)

        st_b, pr_b = compile_multichannel_serial_dilution_batch(
            safe_p, num_rows_active=num_rows_active, device=dev
        )
        reh = rehearse_96well_protocols(st_b, pr_b)
        init_toks = _plate_grid_to_tokens(
            torch.zeros_like(reh.solute_conc), torch.zeros_like(reh.well_volumes_ul)
        )
        goal_toks = _plate_grid_to_tokens(reh.solute_conc, reh.well_volumes_ul)

        opt = torch.optim.AdamW(
            list(self.plate_dyn.parameters()) + list(self.plate_inv_policy.parameters()),
            lr=4e-3,
            weight_decay=1e-4,
        )
        with torch.no_grad():
            z_init_all = self.encode_plate_tokens(init_toks)
            z_goal_all = self.encode_plate_tokens(goal_toks)

        self.train()
        for _ in range(epochs):
            z_pred = self.predict_plate_latent(z_init_all, safe_p)
            p_prop = self.propose_dispense_params(z_init_all, z_goal_all)
            loss = (
                F.mse_loss(z_pred, z_goal_all)
                + 0.5 * (1.0 - (z_pred * z_goal_all).sum(dim=-1)).mean()
                + 0.02 * F.smooth_l1_loss(p_prop, safe_p)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.eval()

    @torch.no_grad()
    def plan_concentration_grid_cem(
        self,
        target_conc_grid: Tensor,
        target_vol_grid_ul: Tensor,
        *,
        num_rows_active: int = 4,
        use_shield: bool = True,
        seed: int = 0,
    ) -> DilutionPlanResult:
        """Plan multichannel serial-dilution volumes via Latent CEM + `rehearse_96well_protocols` shield."""
        dev = target_conc_grid.device
        b = target_conc_grid.shape[0]
        k_cand = self.jepa.spec.cem_candidates
        n_elite = max(3, int(k_cand * self.jepa.spec.cem_elite_frac))
        cap_ul = self.jepa.spec.well_capacity_ul

        init_toks = _plate_grid_to_tokens(
            torch.zeros_like(target_conc_grid), torch.zeros_like(target_vol_grid_ul)
        )
        goal_toks = _plate_grid_to_tokens(target_conc_grid, target_vol_grid_ul)
        z_init = self.encode_plate_tokens(init_toks)
        z_goal = self.encode_plate_tokens(goal_toks)

        # Analytical + inverse-dynamics hybrid warm-start in concentration-grid space
        col_c = target_conc_grid[:, :num_rows_active, :8].mean(dim=1)
        col_v = target_vol_grid_ul[:, :num_rows_active, :8].mean(dim=1)
        c0_est = col_c[:, 0].clamp(0.10, 1.0)
        f_inv = (col_c[:, 1] / col_c[:, 0].clamp(min=1e-4)).clamp(0.10, 0.85)
        v_fin = col_v[:, 0].clamp(15.0, 450.0)
        xfer_est = v_fin * (f_inv / (1.0 - f_inv).clamp(min=0.10))
        col1_tot_est = v_fin + xfer_est
        analytic_mu = torch.stack(
            [v_fin, col1_tot_est * c0_est, col1_tot_est * (1.0 - c0_est), xfer_est, xfer_est], dim=-1
        )
        policy_mu = self.propose_dispense_params(z_init, z_goal)
        mu = 0.65 * analytic_mu + 0.35 * policy_mu
        if use_shield:
            mu = shield_serial_dilution_params(mu, well_capacity_ul=cap_ul)
        std = torch.full_like(mu, 14.0)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        cand = torch.zeros((b, k_cand, D_DILUTION_PARAMS), device=dev)
        elite_idx = torch.zeros((b, n_elite), dtype=torch.long, device=dev)

        for _ in range(self.jepa.spec.cem_iters):
            eps = torch.randn((b, k_cand, D_DILUTION_PARAMS), generator=gen).to(dev)
            cand = (mu.unsqueeze(1) + std.unsqueeze(1) * eps).clamp(min=0.0, max=500.0)
            cand[:, 0, :] = mu
            ca_flat = cand.reshape(b * k_cand, D_DILUTION_PARAMS)
            if use_shield:
                ca_eval = shield_serial_dilution_params(ca_flat, well_capacity_ul=cap_ul)
                cand = ca_eval.reshape(b, k_cand, D_DILUTION_PARAMS)
            else:
                ca_eval = ca_flat

            z_rep = z_init.unsqueeze(1).expand(b, k_cand, -1).reshape(b * k_cand, -1)
            zg_rep = z_goal.unsqueeze(1).expand(b, k_cand, -1).reshape(b * k_cand, -1)
            z_pred = self.predict_plate_latent(z_rep, ca_eval)
            latent_cost = (z_pred - zg_rep).norm(dim=-1)

            # Rehearse candidates in batched integer physics engine for exact latent + physical scoring
            st_c, pr_c = compile_multichannel_serial_dilution_batch(
                ca_eval, num_rows_active=num_rows_active, well_capacity_ul=cap_ul, device=dev
            )
            reh_c = rehearse_96well_protocols(st_c, pr_c)
            tc_rep = target_conc_grid.unsqueeze(1).expand(b, k_cand, 8, 12).reshape(b * k_cand, 8, 12)
            tv_rep = target_vol_grid_ul.unsqueeze(1).expand(b, k_cand, 8, 12).reshape(b * k_cand, 8, 12)
            conc_err = (reh_c.solute_conc[:, :num_rows_active, :8] - tc_rep[:, :num_rows_active, :8]).pow(2).mean(dim=(1, 2)).sqrt()
            vol_err = (reh_c.well_volumes_ul[:, :num_rows_active, :8] - tv_rep[:, :num_rows_active, :8]).abs().mean(dim=(1, 2)) / cap_ul
            cost = 0.45 * latent_cost + 2.5 * conc_err + 0.6 * vol_err

            if use_shield:
                invalid_pen = torch.where(~reh_c.check.ok, torch.full_like(cost, 100.0), torch.zeros_like(cost))
                cost = cost + invalid_pen

            cost_2d = cost.reshape(b, k_cand)
            elite_idx = torch.topk(-cost_2d, k=n_elite, dim=-1).indices
            gather_i = elite_idx.unsqueeze(-1).expand(b, n_elite, D_DILUTION_PARAMS)
            elites = torch.gather(cand, 1, gather_i)
            mu = elites.mean(dim=1)
            std = elites.std(dim=1) + 0.5

        best_p = cand[torch.arange(b, device=dev), elite_idx[:, 0]]
        if use_shield:
            best_p = shield_serial_dilution_params(best_p, well_capacity_ul=cap_ul)

        st_f, pr_f = compile_multichannel_serial_dilution_batch(
            best_p, num_rows_active=num_rows_active, well_capacity_ul=cap_ul, device=dev
        )
        reh_f = rehearse_96well_protocols(st_f, pr_f)
        z_final = self.predict_plate_latent(z_init, best_p)
        goal_cos = float((z_final * z_goal).sum(dim=-1).mean().item())

        active_c_diff = reh_f.solute_conc[:, :num_rows_active, :8] - target_conc_grid[:, :num_rows_active, :8]
        c_rmse = float(active_c_diff.pow(2).mean().sqrt().item())
        v_mae = float(
            (reh_f.well_volumes_ul[:, :num_rows_active, :8] - target_vol_grid_ul[:, :num_rows_active, :8])
            .abs()
            .mean()
            .item()
        )
        overflow = (
            ((best_p[:, 0] + best_p[:, 3]) > cap_ul)
            | ((best_p[:, 1] + best_p[:, 2]) > cap_ul)
            | (~reh_f.check.ok)
        )

        return DilutionPlanResult(
            dispense_params_ul=best_p,
            rehearsal=reh_f,
            concentration_rmse=round(c_rmse, 5),
            well_volume_mae_ul=round(v_mae, 3),
            checker_valid_rate=round(float(reh_f.check.ok.to(torch.float32).mean().item()), 4),
            volume_conserved_rate=round(float(reh_f.volume_conserved.to(torch.float32).mean().item()), 4),
            overflow_violation_rate=round(float(overflow.to(torch.float32).mean().item()), 4),
            predicted_latent_goal_cosine=round(goal_cos, 4),
        )


def make_target_concentration_grids(
    batch_size: int = 24,
    num_rows_active: int = 4,
    stress_volume_scale: float = 1.0,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> tuple[Tensor, Tensor]:
    """Create `(B, 8, 12)` target serial-dilution concentration and volume grids."""
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    c0 = torch.empty((batch_size, 1, 1)).uniform_(0.40, 1.0, generator=gen)
    factor = torch.empty((batch_size, 1, 1)).uniform_(1.8, 3.6, generator=gen)
    v_target = torch.empty((batch_size, 1, 1)).uniform_(55.0, 115.0, generator=gen) * stress_volume_scale

    cols = torch.arange(8, dtype=torch.float32).view(1, 1, 8)
    curve = c0 / torch.pow(factor, cols)

    conc_grid = torch.zeros((batch_size, PLATE_ROWS, PLATE_COLS), dtype=torch.float32)
    vol_grid = torch.zeros((batch_size, PLATE_ROWS, PLATE_COLS), dtype=torch.float32)
    conc_grid[:, :num_rows_active, :8] = curve.expand(batch_size, num_rows_active, 8)
    vol_grid[:, :num_rows_active, :8] = v_target.expand(batch_size, num_rows_active, 8)
    return conc_grid.to(dev), vol_grid.to(dev)
