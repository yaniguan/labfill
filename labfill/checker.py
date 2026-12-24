"""Batched protocol checker in PyTorch, vectorized CSR active-cohort fastpath, and Python reference.

Fast pre-filter for high-throughput candidate screening, planning, and RL rewards.
LabLean (Lean 4) remains the formal source of truth before physical robot execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor

from labfill.protocol import (
    AMT_SCALE,
    CONC_TOL_PERMILLE,
    ERR_BAD_CONTAINER,
    ERR_BAD_DURATION,
    ERR_BAD_OP,
    ERR_BAD_PIPETTE,
    ERR_BAD_RPM,
    ERR_BAD_TEMP,
    ERR_CONTAMINATED,
    ERR_FROZEN,
    ERR_NO_TIP,
    ERR_NOT_ENOUGH,
    ERR_NOT_SEALED,
    ERR_OK,
    ERR_OVERFLOW,
    ERR_SAME_CONTAINER,
    ERR_SEALED,
    ERR_TIP_ALREADY_ON,
    ERR_UNBALANCED,
    HIGH_TEMP_SEAL_C,
    MAX_CONTAINER_VOL_TENTHS_UL,
    MAX_INCUBATE_C,
    MAX_RPM,
    MIN_INCUBATE_C,
    OP_CENTRIFUGE,
    OP_DROP_TIP,
    OP_INCUBATE,
    OP_MIX,
    OP_NOOP,
    OP_PICK_TIP,
    OP_SEAL,
    OP_THAW,
    OP_TRANSFER,
    OP_UNSEAL,
    PIP_NONE,
    PIP_P2,
    PIP_P1000,
    PIPETTE_RANGES_TENTHS_UL,
    ROTOR_TOL_TENTHS_UL,
    LabStateBatch,
    ProtocolBatch,
    default_device,
)

# Below 85.0 mL (850,000 tenths of uL), 1001 * (vol * 10,000) * vol <= 7.23e18 < INT64_MAX (9.22e18),
# so native 64-bit integer multiplication is 100% exact without 120-bit limb splitting.
_FAST_I64_MAX_CAP_TENTHS_UL = 850_000
_LIMB30_MASK = (1 << 30) - 1
_PIP_MIN_NP = np.array([1, 2, 20, 200, 1000, 1], dtype=np.int64)
_PIP_MAX_NP = np.array([0, 20, 200, 2000, 10000, 0], dtype=np.int64)


@dataclass
class CheckResult:
    """Result of checking B protocols.

    - ok: (B,) bool, True iff protocol had no errors
    - err_code: (B,) int64, ERR_OK (0) or first failing error code
    - first_err_step: (B,) int64, -1 if valid else 0-based step index of first error
    - final_state: LabStateBatch after executing all valid steps (frozen at failure step if invalid)
    """

    ok: Tensor
    err_code: Tensor
    first_err_step: Tensor
    final_state: LabStateBatch


@dataclass
class CSRProtocolBatch:
    """Compressed Sparse Row (CSR) encoding of ``B`` variable-length protocols (zero pad slots).

    Stores only active non-padded, non-noop steps across ``B`` protocols in contiguous 1D tensors,
    preserving exact original 0-based ``step_indices`` so ``first_err_step`` matches ``ProtocolBatch``
    even when padded batches contain sparse or interior ``pad_mask`` / ``OP_NOOP`` slots.
    """

    cu_steps: Tensor       # (B + 1,) int32 cumulative active-step offsets
    step_indices: Tensor   # (M,) int64 original 0-based step slot per active step
    op: Tensor             # (M,) int64
    src: Tensor            # (M,) int64
    dst: Tensor            # (M,) int64
    vol: Tensor            # (M,) int64
    temp: Tensor           # (M,) int64
    duration: Tensor       # (M,) int64
    pipette: Tensor        # (M,) int64
    rpm: Tensor            # (M,) int64
    max_active_steps: int = 0

    @property
    def batch_size(self) -> int:
        return max(int(self.cu_steps.numel()) - 1, 0)

    @property
    def total_active_steps(self) -> int:
        return int(self.op.numel())

    @property
    def device(self) -> torch.device:
        return self.op.device

    def to(self, device: str | torch.device, non_blocking: bool = False) -> "CSRProtocolBatch":
        dev = torch.device(device)
        return CSRProtocolBatch(
            cu_steps=self.cu_steps.to(dev, dtype=torch.int32, non_blocking=non_blocking),
            step_indices=self.step_indices.to(dev, non_blocking=non_blocking),
            op=self.op.to(dev, non_blocking=non_blocking),
            src=self.src.to(dev, non_blocking=non_blocking),
            dst=self.dst.to(dev, non_blocking=non_blocking),
            vol=self.vol.to(dev, non_blocking=non_blocking),
            temp=self.temp.to(dev, non_blocking=non_blocking),
            duration=self.duration.to(dev, non_blocking=non_blocking),
            pipette=self.pipette.to(dev, non_blocking=non_blocking),
            rpm=self.rpm.to(dev, non_blocking=non_blocking),
            max_active_steps=self.max_active_steps,
        )

    @classmethod
    def from_protocol_batch(cls, protocols: ProtocolBatch) -> "CSRProtocolBatch":
        """Compact a padded ``(B, T)`` ``ProtocolBatch`` into an unpadded ``CSRProtocolBatch``."""
        b, t = protocols.op.shape
        dev = protocols.device
        assert protocols.pad_mask is not None and protocols.rpm is not None

        if b == 0 or t == 0:
            z_cu = torch.zeros((b + 1,), dtype=torch.int32, device=dev)
            z_1d = torch.empty((0,), dtype=torch.int64, device=dev)
            return cls(
                cu_steps=z_cu,
                step_indices=z_1d,
                op=z_1d.clone(),
                src=z_1d.clone(),
                dst=z_1d.clone(),
                vol=z_1d.clone(),
                temp=z_1d.clone(),
                duration=z_1d.clone(),
                pipette=z_1d.clone(),
                rpm=z_1d.clone(),
                max_active_steps=0,
            )

        if dev.type == "cpu":
            op_np = np.ascontiguousarray(protocols.op.detach().numpy())
            pad_np = np.ascontiguousarray(protocols.pad_mask.detach().numpy())
            keep = (~pad_np) & (op_np != OP_NOOP)
            row_counts = keep.sum(axis=1, dtype=np.int32)
            cu_np = np.empty(b + 1, dtype=np.int32)
            cu_np[0] = 0
            np.cumsum(row_counts, dtype=np.int32, out=cu_np[1:])
            max_k = int(row_counts.max())
            flat_idx = np.flatnonzero(keep)
            raw_cols = (flat_idx % t).astype(np.int64, copy=False)

            def _gather_1d(ten: Tensor) -> Tensor:
                arr = np.ascontiguousarray(ten.detach().numpy()).ravel()
                return torch.from_numpy(arr[flat_idx])

            return cls(
                cu_steps=torch.from_numpy(cu_np),
                step_indices=torch.from_numpy(raw_cols),
                op=torch.from_numpy(op_np.ravel()[flat_idx]),
                src=_gather_1d(protocols.src),
                dst=_gather_1d(protocols.dst),
                vol=_gather_1d(protocols.vol),
                temp=_gather_1d(protocols.temp),
                duration=_gather_1d(protocols.duration),
                pipette=_gather_1d(protocols.pipette),
                rpm=_gather_1d(protocols.rpm),
                max_active_steps=max_k,
            )

        keep_t = (~protocols.pad_mask) & (protocols.op != OP_NOOP)
        counts_t = keep_t.sum(dim=1, dtype=torch.int32)
        cu_t = torch.zeros((b + 1,), dtype=torch.int32, device=dev)
        torch.cumsum(counts_t, dim=0, dtype=torch.int32, out=cu_t[1:])
        max_k = int(counts_t.max().item()) if b > 0 else 0
        nz = torch.nonzero(keep_t, as_tuple=False)
        cols = nz[:, 1].to(torch.int64)
        flat_m = keep_t.reshape(-1)
        return cls(
            cu_steps=cu_t,
            step_indices=cols,
            op=protocols.op.reshape(-1)[flat_m],
            src=protocols.src.reshape(-1)[flat_m],
            dst=protocols.dst.reshape(-1)[flat_m],
            vol=protocols.vol.reshape(-1)[flat_m],
            temp=protocols.temp.reshape(-1)[flat_m],
            duration=protocols.duration.reshape(-1)[flat_m],
            pipette=protocols.pipette.reshape(-1)[flat_m],
            rpm=protocols.rpm.reshape(-1)[flat_m],
            max_active_steps=max_k,
        )

    @classmethod
    def from_steps_list(
        cls,
        protocols: Sequence[Sequence[dict[str, Any]]],
        device: str | torch.device | None = None,
    ) -> "CSRProtocolBatch":
        """Build a ``CSRProtocolBatch`` directly from step dicts without ``(B, T_max)`` padding."""
        dev = default_device(device)
        b = len(protocols)
        if b == 0:
            z_cu = torch.zeros((1,), dtype=torch.int32, device=dev)
            z_1d = torch.empty((0,), dtype=torch.int64, device=dev)
            return cls(
                cu_steps=z_cu,
                step_indices=z_1d,
                op=z_1d.clone(),
                src=z_1d.clone(),
                dst=z_1d.clone(),
                vol=z_1d.clone(),
                temp=z_1d.clone(),
                duration=z_1d.clone(),
                pipette=z_1d.clone(),
                rpm=z_1d.clone(),
                max_active_steps=0,
            )

        cu_np = np.empty(b + 1, dtype=np.int32)
        cu_np[0] = 0
        total_active = sum(
            1 for steps in protocols for st in steps if int(st.get("op", OP_NOOP)) != OP_NOOP
        )
        idx_np = np.empty(total_active, dtype=np.int64)
        op_np = np.empty(total_active, dtype=np.int64)
        src_np = np.empty(total_active, dtype=np.int64)
        dst_np = np.empty(total_active, dtype=np.int64)
        vol_np = np.empty(total_active, dtype=np.int64)
        temp_np = np.empty(total_active, dtype=np.int64)
        dur_np = np.empty(total_active, dtype=np.int64)
        pip_np = np.empty(total_active, dtype=np.int64)
        rpm_np = np.empty(total_active, dtype=np.int64)

        cursor = 0
        max_k = 0
        for row_i, steps in enumerate(protocols):
            row_start = cursor
            for step_j, st in enumerate(steps):
                op_v = int(st.get("op", OP_NOOP))
                if op_v == OP_NOOP:
                    continue
                idx_np[cursor] = step_j
                op_np[cursor] = op_v
                src_np[cursor] = int(st.get("src", 0))
                dst_np[cursor] = int(st.get("dst", 0))
                vol_np[cursor] = int(st.get("vol", 0))
                temp_np[cursor] = int(st.get("temp", 0))
                dur_np[cursor] = int(st.get("duration", 0))
                pip_np[cursor] = int(st.get("pipette", PIP_NONE))
                rpm_np[cursor] = int(st.get("rpm", 0))
                cursor += 1
            row_k = cursor - row_start
            if row_k > max_k:
                max_k = row_k
            cu_np[row_i + 1] = cursor

        csr_cpu = cls(
            cu_steps=torch.from_numpy(cu_np),
            step_indices=torch.from_numpy(idx_np),
            op=torch.from_numpy(op_np),
            src=torch.from_numpy(src_np),
            dst=torch.from_numpy(dst_np),
            vol=torch.from_numpy(vol_np),
            temp=torch.from_numpy(temp_np),
            duration=torch.from_numpy(dur_np),
            pipette=torch.from_numpy(pip_np),
            rpm=torch.from_numpy(rpm_np),
            max_active_steps=max_k,
        )
        return csr_cpu if dev.type == "cpu" else csr_cpu.to(dev)


_PIPETTE_BOUNDS_CACHE: dict[torch.device, tuple[Tensor, Tensor]] = {}


def _pipette_bounds_tensors(device: torch.device) -> tuple[Tensor, Tensor]:
    # Cached per device: building them is a host-to-device copy, which is illegal inside CUDA graph
    # capture, so the first (warmup) call creates them and every later call reuses the same buffers.
    dev = torch.device(device)
    cached = _PIPETTE_BOUNDS_CACHE.get(dev)
    if cached is None:
        # Index 0..5: 0 and 5 are invalid (min > max so range check fails cleanly)
        mins = torch.tensor([1, 2, 20, 200, 1000, 1], dtype=torch.int64, device=dev)
        maxs = torch.tensor([0, 20, 200, 2000, 10000, 0], dtype=torch.int64, device=dev)
        cached = _PIPETTE_BOUNDS_CACHE[dev] = (mins, maxs)
    return cached


def _validate_batch_alignment(
    init_state: LabStateBatch,
    protocols: ProtocolBatch | CSRProtocolBatch,
) -> None:
    if init_state.batch_size != protocols.batch_size:
        raise ValueError(
            f"Batch size mismatch: init_state.batch_size={init_state.batch_size} != "
            f"protocols.batch_size={protocols.batch_size}"
        )
    if init_state.num_containers < 1:
        raise ValueError(
            f"init_state must have at least 1 container (C >= 1), got C={init_state.num_containers}"
        )
    if init_state.device != protocols.device:
        raise ValueError(
            f"Device mismatch: init_state on {init_state.device} != protocols on {protocols.device}"
        )


def _mul_u120_limbs(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """Exact 120-bit unsigned product ``(hi60, lo60)`` of non-negative ``int64`` tensors ``x, y < 2^60``."""
    x_pos = x.clamp(min=0)
    y_pos = y.clamp(min=0)
    x_hi = x_pos >> 30
    x_lo = x_pos & _LIMB30_MASK
    y_hi = y_pos >> 30
    y_lo = y_pos & _LIMB30_MASK

    p_hh = x_hi * y_hi
    p_hl = x_hi * y_lo
    p_lh = x_lo * y_hi
    p_ll = x_lo * y_lo

    mid = p_hl + p_lh + (p_ll >> 30)
    lo = ((mid & _LIMB30_MASK) << 30) | (p_ll & _LIMB30_MASK)
    hi = p_hh + (mid >> 30)
    return hi, lo


def _gt_mul_u120(a: Tensor, b: Tensor, c: Tensor, d: Tensor) -> Tensor:
    """Return exact integer comparison ``a * b > c * d`` for non-negative ``int64`` tensors ``< 2^60``."""
    lhs_hi, lhs_lo = _mul_u120_limbs(a, b)
    rhs_hi, rhs_lo = _mul_u120_limbs(c, d)
    return (lhs_hi > rhs_hi) | ((lhs_hi == rhs_hi) & (lhs_lo > rhs_lo))


def _mul_div_floor_exact(amt: Tensor, vol_num: Tensor, vol_den: Tensor) -> Tensor:
    """Return exact ``(amt * vol_num) // vol_den`` without ``int64`` overflow for ``0 <= vol_num <= MAX``."""
    a_pos = amt.clamp(min=0)
    v_pos = vol_num.clamp(min=0, max=MAX_CONTAINER_VOL_TENTHS_UL)
    d_pos = vol_den.clamp(min=1)
    q = a_pos // d_pos
    r = a_pos % d_pos
    return q * v_pos + (r * v_pos) // d_pos


def _mul_u120_limbs_np(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x_pos = np.maximum(x, 0)
    y_pos = np.maximum(y, 0)
    x_hi = x_pos >> 30
    x_lo = x_pos & _LIMB30_MASK
    y_hi = y_pos >> 30
    y_lo = y_pos & _LIMB30_MASK

    p_hh = x_hi * y_hi
    p_hl = x_hi * y_lo
    p_lh = x_lo * y_hi
    p_ll = x_lo * y_lo

    mid = p_hl + p_lh + (p_ll >> 30)
    lo = ((mid & _LIMB30_MASK) << 30) | (p_ll & _LIMB30_MASK)
    hi = p_hh + (mid >> 30)
    return hi, lo


def _gt_mul_u120_np(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    lhs_hi, lhs_lo = _mul_u120_limbs_np(a, b)
    rhs_hi, rhs_lo = _mul_u120_limbs_np(c, d)
    return (lhs_hi > rhs_hi) | ((lhs_hi == rhs_hi) & (lhs_lo > rhs_lo))


def _mul_div_floor_exact_np(amt: np.ndarray, vol_num: np.ndarray, vol_den: np.ndarray) -> np.ndarray:
    a_pos = np.maximum(amt, 0)
    v_pos = np.clip(vol_num, 0, MAX_CONTAINER_VOL_TENTHS_UL)
    d_pos = np.maximum(vol_den, 1)
    q = a_pos // d_pos
    r = a_pos % d_pos
    return q * v_pos + (r * v_pos) // d_pos


def _touch_solute(
    t_has: Tensor,
    t_amt: Tensor,
    t_vol: Tensor,
    l_amt: Tensor,
    l_vol: Tensor,
    active_mask: Tensor,
    *,
    use_i64_fast: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    valid_l = active_mask & (l_amt > 0) & (l_vol > 0)
    if use_i64_fast:
        lower = (~t_has) | (t_amt * l_vol > l_amt * t_vol)
    else:
        lower = (~t_has) | _gt_mul_u120(t_amt, l_vol, l_amt, t_vol)
    upd = valid_l & lower
    t_has = torch.where(valid_l, torch.ones_like(t_has), t_has)
    t_amt = torch.where(upd, l_amt, t_amt)
    t_vol = torch.where(upd, l_vol, t_vol)
    return t_has, t_amt, t_vol


def _execute_csr_numpy_arrays(
    init_state: LabStateBatch,
    cu_steps: np.ndarray,
    step_indices: np.ndarray,
    op_f: np.ndarray,
    src_f: np.ndarray,
    dst_f: np.ndarray,
    vol_f: np.ndarray,
    temp_f: np.ndarray,
    dur_f: np.ndarray,
    pip_f: np.ndarray,
    rpm_f: np.ndarray,
    max_k: int,
) -> CheckResult:
    """Vectorized Active-Cohort CSR rule engine over contiguous NumPy arrays (100% LabLean parity)."""
    b, c = init_state.volume.shape
    assert (
        init_state.reagent_mask is not None
        and init_state.has_tip is not None
        and init_state.tip_mask is not None
    )

    vol = np.array(init_state.volume.detach().numpy(), dtype=np.int64, copy=True, order="C")
    cap = np.ascontiguousarray(init_state.capacity.detach().numpy())
    sealed = np.array(init_state.sealed.detach().numpy(), dtype=np.bool_, copy=True, order="C")
    frozen = np.array(init_state.frozen.detach().numpy(), dtype=np.bool_, copy=True, order="C")
    rmask = np.array(init_state.reagent_mask.detach().numpy(), dtype=np.int64, copy=True, order="C")
    has_tip = np.array(init_state.has_tip.detach().numpy(), dtype=np.bool_, copy=True, order="C")
    tip_mask = np.array(init_state.tip_mask.detach().numpy(), dtype=np.int64, copy=True, order="C")
    dil_mask = int(init_state.diluent_mask)

    err_code = np.zeros(b, dtype=np.int64)
    first_err_step = np.full(b, -1, dtype=np.int64)

    bad_cap = (cap < 0).any(axis=1)
    bad_neg_vol = (vol < 0).any(axis=1)
    bad_overfull = (vol > cap).any(axis=1)
    bad_masks = (rmask < 0).any(axis=1) | (tip_mask < 0) | ((~has_tip) & (tip_mask != 0))
    err_code = np.where((err_code == 0) & bad_cap, ERR_BAD_CONTAINER, err_code)
    err_code = np.where((err_code == 0) & bad_neg_vol, ERR_NOT_ENOUGH, err_code)
    err_code = np.where((err_code == 0) & bad_overfull, ERR_OVERFLOW, err_code)
    err_code = np.where((err_code == 0) & bad_masks, ERR_CONTAMINATED, err_code)
    first_err_step = np.where(err_code != ERR_OK, 0, first_err_step)

    has_non_dil = ((rmask & (~dil_mask)) != 0) & (vol > 0)
    solute_amt = np.where(has_non_dil, vol * AMT_SCALE, 0).astype(np.int64, copy=False)
    tip_has_solute = has_tip & ((tip_mask & (~dil_mask)) != 0)
    tip_min_amt = np.where(tip_has_solute, AMT_SCALE, 0).astype(np.int64)
    tip_min_vol = np.ones(b, dtype=np.int64)

    use_i64 = int(cap.max()) <= _FAST_I64_MAX_CAP_TENTHS_UL if cap.size > 0 else True
    row_counts = cu_steps[1:] - cu_steps[:-1]

    if max_k > 0:
        active_lanes = np.flatnonzero((err_code == ERR_OK) & (row_counts > 0)).astype(np.int32)
        for k in range(max_k):
            if k > 0:
                active_lanes = active_lanes[row_counts[active_lanes] > k]
            if active_lanes.size == 0:
                break

            pos = cu_steps[active_lanes] + k
            op_t = op_f[pos]
            src_t = src_f[pos]
            dst_t = dst_f[pos]
            vol_t = vol_f[pos]
            temp_t = temp_f[pos]
            dur_t = dur_f[pos]
            pip_t = pip_f[pos]
            rpm_t = rpm_f[pos]

            m = active_lanes.size
            step_err = np.zeros(m, dtype=np.int64)

            bad_op = (op_t < OP_NOOP) | (op_t > OP_CENTRIFUGE)
            step_err[bad_op] = ERR_BAD_OP

            uses_src = op_t >= OP_TRANSFER
            uses_dst = (op_t == OP_TRANSFER) | (op_t == OP_CENTRIFUGE)
            bad_c = (uses_src & ((src_t < 0) | (src_t >= c))) | (
                uses_dst & ((dst_t < 0) | (dst_t >= c))
            )
            step_err[(step_err == 0) & bad_c] = ERR_BAD_CONTAINER

            src_c = np.clip(src_t, 0, c - 1)
            dst_c = np.clip(dst_t, 0, c - 1)

            src_vol = vol[active_lanes, src_c]
            dst_vol = vol[active_lanes, dst_c]
            dst_cap = cap[active_lanes, dst_c]
            src_sealed = sealed[active_lanes, src_c]
            dst_sealed = sealed[active_lanes, dst_c]
            src_frozen = frozen[active_lanes, src_c]
            src_rmask = rmask[active_lanes, src_c]
            src_amt = solute_amt[active_lanes, src_c]
            ht = has_tip[active_lanes]
            tm = tip_mask[active_lanes]
            ths = tip_has_solute[active_lanes]
            tma = tip_min_amt[active_lanes]
            tmv = tip_min_vol[active_lanes]

            pip_c = np.clip(pip_t, 0, 5)
            valid_pip = (
                (pip_t >= PIP_P2)
                & (pip_t <= PIP_P1000)
                & (vol_t >= _PIP_MIN_NP[pip_c])
                & (vol_t <= _PIP_MAX_NP[pip_c])
            )

            is_pick = op_t == OP_PICK_TIP
            is_drop = op_t == OP_DROP_TIP
            is_xfer = op_t == OP_TRANSFER
            is_mix = op_t == OP_MIX
            is_pip_op = is_xfer | is_mix

            step_err[(step_err == 0) & is_pick & ht] = ERR_TIP_ALREADY_ON
            step_err[(step_err == 0) & (is_drop | is_pip_op) & (~ht)] = ERR_NO_TIP
            step_err[(step_err == 0) & is_pip_op & (~valid_pip)] = ERR_BAD_PIPETTE
            step_err[(step_err == 0) & is_xfer & (src_t == dst_t)] = ERR_SAME_CONTAINER
            step_err[
                (step_err == 0) & ((is_xfer & (src_sealed | dst_sealed)) | (is_mix & src_sealed))
            ] = ERR_SEALED
            step_err[(step_err == 0) & is_pip_op & src_frozen] = ERR_FROZEN

            bit_contam = (tm & (~src_rmask)) != 0
            if use_i64:
                conc_contam = (
                    ths
                    & (src_vol > 0)
                    & (
                        (1000 * np.maximum(src_amt, 0)) * tmv
                        > ((1000 + CONC_TOL_PERMILLE) * np.maximum(tma, 0)) * src_vol
                    )
                )
            else:
                conc_contam = (
                    ths
                    & (src_vol > 0)
                    & _gt_mul_u120_np(
                        1000 * np.maximum(src_amt, 0),
                        tmv,
                        (1000 + CONC_TOL_PERMILLE) * np.maximum(tma, 0),
                        src_vol,
                    )
                )
            step_err[(step_err == 0) & is_pip_op & (bit_contam | conc_contam)] = ERR_CONTAMINATED
            step_err[(step_err == 0) & is_pip_op & (src_vol < vol_t)] = ERR_NOT_ENOUGH
            step_err[(step_err == 0) & is_xfer & (dst_vol + vol_t > dst_cap)] = ERR_OVERFLOW

            is_inc = op_t == OP_INCUBATE
            step_err[
                (step_err == 0) & is_inc & ((temp_t < MIN_INCUBATE_C) | (temp_t > MAX_INCUBATE_C))
            ] = ERR_BAD_TEMP
            step_err[(step_err == 0) & is_inc & (dur_t <= 0)] = ERR_BAD_DURATION
            step_err[(step_err == 0) & is_inc & src_frozen] = ERR_FROZEN
            step_err[(step_err == 0) & is_inc & (temp_t >= HIGH_TEMP_SEAL_C) & (~src_sealed)] = (
                ERR_NOT_SEALED
            )

            is_thaw = op_t == OP_THAW
            step_err[(step_err == 0) & is_thaw & (~src_frozen)] = ERR_FROZEN

            is_seal = op_t == OP_SEAL
            is_unseal = op_t == OP_UNSEAL
            step_err[(step_err == 0) & is_seal & src_sealed] = ERR_SEALED
            step_err[(step_err == 0) & is_unseal & (~src_sealed)] = ERR_NOT_SEALED

            is_spin = op_t == OP_CENTRIFUGE
            step_err[(step_err == 0) & is_spin & (src_t == dst_t)] = ERR_SAME_CONTAINER
            step_err[(step_err == 0) & is_spin & ((rpm_t <= 0) | (rpm_t > MAX_RPM))] = ERR_BAD_RPM
            step_err[(step_err == 0) & is_spin & (dur_t <= 0)] = ERR_BAD_DURATION
            step_err[(step_err == 0) & is_spin & ((~src_sealed) | (~dst_sealed))] = ERR_NOT_SEALED
            step_err[
                (step_err == 0) & is_spin & (np.abs(src_vol - dst_vol) > ROTOR_TOL_TENTHS_UL)
            ] = ERR_UNBALANCED

            failed = step_err != ERR_OK
            if failed.any():
                fl = active_lanes[failed]
                err_code[fl] = step_err[failed]
                first_err_step[fl] = step_indices[pos[failed]]

            ok_m = ~failed
            if not ok_m.any():
                break

            ok_lanes = active_lanes[ok_m]
            op_ok = op_t[ok_m]
            src_c_ok = src_c[ok_m]
            dst_c_ok = dst_c[ok_m]
            vol_ok = vol_t[ok_m]

            pick_m = op_ok == OP_PICK_TIP
            drop_m = op_ok == OP_DROP_TIP
            pd_m = pick_m | drop_m
            if pd_m.any():
                pd_l = ok_lanes[pd_m]
                has_tip[pd_l] = pick_m[pd_m]
                tip_mask[pd_l] = 0
                tip_has_solute[pd_l] = False
                tip_min_amt[pd_l] = 0
                tip_min_vol[pd_l] = 1

            xfer_m = op_ok == OP_TRANSFER
            if xfer_m.any():
                xl = ok_lanes[xfer_m]
                xs = src_c_ok[xfer_m]
                xd = dst_c_ok[xfer_m]
                xv = vol_ok[xfer_m]
                sv = vol[xl, xs]
                dv = vol[xl, xd]
                sa = solute_amt[xl, xs]
                da = solute_amt[xl, xd]
                srm = rmask[xl, xs]
                drm = rmask[xl, xd]

                if use_i64:
                    rem_sa = (sa * (sv - xv)) // sv
                    moved_a = (sa * xv) // sv
                else:
                    rem_sa = _mul_div_floor_exact_np(sa, sv - xv, sv)
                    moved_a = _mul_div_floor_exact_np(sa, xv, sv)
                post_da = da + moved_a
                post_dv = dv + xv

                vs = (sa > 0) & (sv > 0)
                if vs.any():
                    ths_x = tip_has_solute[xl]
                    tma_x = tip_min_amt[xl]
                    tmv_x = tip_min_vol[xl]
                    if use_i64:
                        lower_s = (~ths_x) | (tma_x * sv > sa * tmv_x)
                    else:
                        lower_s = (~ths_x) | _gt_mul_u120_np(tma_x, sv, sa, tmv_x)
                    upd_s = vs & lower_s
                    tip_has_solute[xl] = ths_x | vs
                    tip_min_amt[xl] = np.where(upd_s, sa, tma_x)
                    tip_min_vol[xl] = np.where(upd_s, sv, tmv_x)

                vd = (post_da > 0) & (post_dv > 0)
                if vd.any():
                    ths_x = tip_has_solute[xl]
                    tma_x = tip_min_amt[xl]
                    tmv_x = tip_min_vol[xl]
                    if use_i64:
                        lower_d = (~ths_x) | (tma_x * post_dv > post_da * tmv_x)
                    else:
                        lower_d = (~ths_x) | _gt_mul_u120_np(tma_x, post_dv, post_da, tmv_x)
                    upd_d = vd & lower_d
                    tip_has_solute[xl] = ths_x | vd
                    tip_min_amt[xl] = np.where(upd_d, post_da, tma_x)
                    tip_min_vol[xl] = np.where(upd_d, post_dv, tmv_x)

                vol[xl, xs] = sv - xv
                vol[xl, xd] = post_dv
                solute_amt[xl, xs] = rem_sa
                solute_amt[xl, xd] = post_da
                rmask[xl, xd] = drm | srm
                tip_mask[xl] |= srm | drm

            mix_m = op_ok == OP_MIX
            if mix_m.any():
                ml = ok_lanes[mix_m]
                ms = src_c_ok[mix_m]
                sv = vol[ml, ms]
                sa = solute_amt[ml, ms]
                srm = rmask[ml, ms]
                vs = (sa > 0) & (sv > 0)
                if vs.any():
                    ths_x = tip_has_solute[ml]
                    tma_x = tip_min_amt[ml]
                    tmv_x = tip_min_vol[ml]
                    if use_i64:
                        lower_m = (~ths_x) | (tma_x * sv > sa * tmv_x)
                    else:
                        lower_m = (~ths_x) | _gt_mul_u120_np(tma_x, sv, sa, tmv_x)
                    upd_m = vs & lower_m
                    tip_has_solute[ml] = ths_x | vs
                    tip_min_amt[ml] = np.where(upd_m, sa, tma_x)
                    tip_min_vol[ml] = np.where(upd_m, sv, tmv_x)
                tip_mask[ml] |= srm

            thaw_m = op_ok == OP_THAW
            if thaw_m.any():
                frozen[ok_lanes[thaw_m], src_c_ok[thaw_m]] = False
            seal_m = op_ok == OP_SEAL
            if seal_m.any():
                sealed[ok_lanes[seal_m], src_c_ok[seal_m]] = True
            unseal_m = op_ok == OP_UNSEAL
            if unseal_m.any():
                sealed[ok_lanes[unseal_m], src_c_ok[unseal_m]] = False

            active_lanes = ok_lanes

    final_st = LabStateBatch(
        volume=torch.from_numpy(vol),
        capacity=init_state.capacity.clone(),
        sealed=torch.from_numpy(sealed),
        frozen=torch.from_numpy(frozen),
        reagent_mask=torch.from_numpy(rmask),
        has_tip=torch.from_numpy(has_tip),
        tip_mask=torch.from_numpy(tip_mask),
        diluent_mask=init_state.diluent_mask,
    )
    return CheckResult(
        ok=torch.from_numpy(err_code == ERR_OK),
        err_code=torch.from_numpy(err_code),
        first_err_step=torch.from_numpy(first_err_step),
        final_state=final_st,
    )


def _check_protocols_csr_torch(
    init_state: LabStateBatch,
    csr: CSRProtocolBatch,
) -> CheckResult:
    """Active-cohort CSR rule checker on PyTorch CUDA / ``torch.compile`` tensors."""
    st = init_state.clone()
    b, c = st.volume.shape
    dev = st.device
    assert st.reagent_mask is not None and st.has_tip is not None and st.tip_mask is not None

    err_code = torch.zeros((b,), dtype=torch.int64, device=dev)
    first_err_step = torch.full((b,), -1, dtype=torch.int64, device=dev)
    zero_b = torch.zeros((b,), dtype=torch.int64, device=dev)
    pip_min, pip_max = _pipette_bounds_tensors(dev)

    bad_cap = (st.capacity < 0).any(dim=1)
    bad_neg_vol = (st.volume < 0).any(dim=1)
    bad_overfull = (st.volume > st.capacity).any(dim=1)
    bad_masks = (
        (st.reagent_mask < 0).any(dim=1)
        | (st.tip_mask < 0)
        | ((~st.has_tip) & (st.tip_mask != 0))
    )
    err_code = torch.where((err_code == 0) & bad_cap, ERR_BAD_CONTAINER, err_code)
    err_code = torch.where((err_code == 0) & bad_neg_vol, ERR_NOT_ENOUGH, err_code)
    err_code = torch.where((err_code == 0) & bad_overfull, ERR_OVERFLOW, err_code)
    err_code = torch.where((err_code == 0) & bad_masks, ERR_CONTAMINATED, err_code)
    first_err_step = torch.where(err_code != ERR_OK, zero_b, first_err_step)

    dil_mask = int(st.diluent_mask)
    has_non_dil = ((st.reagent_mask & (~dil_mask)) != 0) & (st.volume > 0)
    solute_amt = torch.where(has_non_dil, st.volume * AMT_SCALE, torch.zeros_like(st.volume))
    tip_has_solute = st.has_tip & ((st.tip_mask & (~dil_mask)) != 0)
    tip_min_amt = torch.where(
        tip_has_solute, torch.full((b,), AMT_SCALE, dtype=torch.int64, device=dev), zero_b
    )
    tip_min_vol = torch.ones((b,), dtype=torch.int64, device=dev)

    is_capturing = dev.type == "cuda" and torch.cuda.is_current_stream_capturing()
    use_i64_fast = (
        not torch.compiler.is_compiling()
        and not is_capturing
        and bool(int(st.capacity.max().item()) <= _FAST_I64_MAX_CAP_TENTHS_UL)
    )

    cu_i64 = csr.cu_steps.to(torch.int64)
    row_counts = cu_i64[1:] - cu_i64[:-1]
    active_lanes = torch.nonzero((err_code == ERR_OK) & (row_counts > 0), as_tuple=False).flatten()

    for k in range(csr.max_active_steps):
        if k > 0:
            active_lanes = active_lanes[row_counts[active_lanes] > k]
        if active_lanes.numel() == 0:
            break

        pos = cu_i64[active_lanes] + k
        op_t = csr.op[pos]
        src_t = csr.src[pos]
        dst_t = csr.dst[pos]
        vol_t = csr.vol[pos]
        temp_t = csr.temp[pos]
        dur_t = csr.duration[pos]
        pip_t = csr.pipette[pos]
        rpm_t = csr.rpm[pos]

        m = int(active_lanes.numel())
        zero_m = torch.zeros((m,), dtype=torch.int64, device=dev)
        one_m = torch.ones((m,), dtype=torch.int64, device=dev)
        true_m = torch.ones((m,), dtype=torch.bool, device=dev)
        false_m = torch.zeros((m,), dtype=torch.bool, device=dev)
        step_err = zero_m.clone()

        bad_op = (op_t < OP_NOOP) | (op_t > OP_CENTRIFUGE)
        step_err = torch.where((step_err == 0) & bad_op, ERR_BAD_OP, step_err)

        uses_src = op_t >= OP_TRANSFER
        uses_dst = (op_t == OP_TRANSFER) | (op_t == OP_CENTRIFUGE)
        bad_c = (uses_src & ((src_t < 0) | (src_t >= c))) | (
            uses_dst & ((dst_t < 0) | (dst_t >= c))
        )
        step_err = torch.where((step_err == 0) & bad_c, ERR_BAD_CONTAINER, step_err)

        src_c = src_t.clamp(0, c - 1)
        dst_c = dst_t.clamp(0, c - 1)

        src_vol = st.volume[active_lanes, src_c]
        dst_vol = st.volume[active_lanes, dst_c]
        dst_cap = st.capacity[active_lanes, dst_c]
        src_sealed = st.sealed[active_lanes, src_c]
        dst_sealed = st.sealed[active_lanes, dst_c]
        src_frozen = st.frozen[active_lanes, src_c]
        src_rmask = st.reagent_mask[active_lanes, src_c]
        dst_rmask = st.reagent_mask[active_lanes, dst_c]
        src_amt = solute_amt[active_lanes, src_c]
        dst_amt = solute_amt[active_lanes, dst_c]
        ht = st.has_tip[active_lanes]
        tm = st.tip_mask[active_lanes]
        ths = tip_has_solute[active_lanes]
        tma = tip_min_amt[active_lanes]
        tmv = tip_min_vol[active_lanes]

        pip_c = pip_t.clamp(0, 5)
        valid_pip = (
            (pip_t >= PIP_P2)
            & (pip_t <= PIP_P1000)
            & (vol_t >= pip_min.gather(0, pip_c))
            & (vol_t <= pip_max.gather(0, pip_c))
        )

        is_pick = op_t == OP_PICK_TIP
        is_drop = op_t == OP_DROP_TIP
        is_xfer = op_t == OP_TRANSFER
        is_mix = op_t == OP_MIX
        is_pip_op = is_xfer | is_mix

        step_err = torch.where((step_err == 0) & is_pick & ht, ERR_TIP_ALREADY_ON, step_err)
        step_err = torch.where((step_err == 0) & (is_drop | is_pip_op) & (~ht), ERR_NO_TIP, step_err)
        step_err = torch.where((step_err == 0) & is_pip_op & (~valid_pip), ERR_BAD_PIPETTE, step_err)
        step_err = torch.where((step_err == 0) & is_xfer & (src_t == dst_t), ERR_SAME_CONTAINER, step_err)
        step_err = torch.where(
            (step_err == 0) & ((is_xfer & (src_sealed | dst_sealed)) | (is_mix & src_sealed)),
            ERR_SEALED,
            step_err,
        )
        step_err = torch.where((step_err == 0) & is_pip_op & src_frozen, ERR_FROZEN, step_err)

        bit_contam = (tm & (~src_rmask)) != 0
        if use_i64_fast:
            conc_contam = (
                ths
                & (src_vol > 0)
                & (
                    (1000 * src_amt.clamp(min=0)) * tmv
                    > ((1000 + CONC_TOL_PERMILLE) * tma.clamp(min=0)) * src_vol
                )
            )
        else:
            conc_contam = (
                ths
                & (src_vol > 0)
                & _gt_mul_u120(
                    1000 * src_amt.clamp(min=0),
                    tmv,
                    (1000 + CONC_TOL_PERMILLE) * tma.clamp(min=0),
                    src_vol,
                )
            )
        step_err = torch.where(
            (step_err == 0) & is_pip_op & (bit_contam | conc_contam),
            ERR_CONTAMINATED,
            step_err,
        )
        step_err = torch.where((step_err == 0) & is_pip_op & (src_vol < vol_t), ERR_NOT_ENOUGH, step_err)
        step_err = torch.where(
            (step_err == 0) & is_xfer & (dst_vol + vol_t > dst_cap), ERR_OVERFLOW, step_err
        )

        is_inc = op_t == OP_INCUBATE
        step_err = torch.where(
            (step_err == 0) & is_inc & ((temp_t < MIN_INCUBATE_C) | (temp_t > MAX_INCUBATE_C)),
            ERR_BAD_TEMP,
            step_err,
        )
        step_err = torch.where((step_err == 0) & is_inc & (dur_t <= 0), ERR_BAD_DURATION, step_err)
        step_err = torch.where((step_err == 0) & is_inc & src_frozen, ERR_FROZEN, step_err)
        step_err = torch.where(
            (step_err == 0) & is_inc & (temp_t >= HIGH_TEMP_SEAL_C) & (~src_sealed),
            ERR_NOT_SEALED,
            step_err,
        )

        is_thaw = op_t == OP_THAW
        step_err = torch.where((step_err == 0) & is_thaw & (~src_frozen), ERR_FROZEN, step_err)

        is_seal = op_t == OP_SEAL
        is_unseal = op_t == OP_UNSEAL
        step_err = torch.where((step_err == 0) & is_seal & src_sealed, ERR_SEALED, step_err)
        step_err = torch.where((step_err == 0) & is_unseal & (~src_sealed), ERR_NOT_SEALED, step_err)

        is_spin = op_t == OP_CENTRIFUGE
        step_err = torch.where((step_err == 0) & is_spin & (src_t == dst_t), ERR_SAME_CONTAINER, step_err)
        step_err = torch.where(
            (step_err == 0) & is_spin & ((rpm_t <= 0) | (rpm_t > MAX_RPM)), ERR_BAD_RPM, step_err
        )
        step_err = torch.where((step_err == 0) & is_spin & (dur_t <= 0), ERR_BAD_DURATION, step_err)
        step_err = torch.where(
            (step_err == 0) & is_spin & ((~src_sealed) | (~dst_sealed)), ERR_NOT_SEALED, step_err
        )
        step_err = torch.where(
            (step_err == 0) & is_spin & ((src_vol - dst_vol).abs() > ROTOR_TOL_TENTHS_UL),
            ERR_UNBALANCED,
            step_err,
        )

        failed_now = step_err != ERR_OK
        err_code[active_lanes] = torch.where(failed_now, step_err, err_code[active_lanes])
        first_err_step[active_lanes] = torch.where(
            failed_now, csr.step_indices[pos], first_err_step[active_lanes]
        )

        ok_now = ~failed_now
        pick_ok = ok_now & is_pick
        drop_ok = ok_now & is_drop
        xfer_ok = ok_now & is_xfer
        mix_ok = ok_now & is_mix
        thaw_ok = ok_now & is_thaw
        seal_ok = ok_now & is_seal
        unseal_ok = ok_now & is_unseal

        st.has_tip[active_lanes] = torch.where(pick_ok, true_m, torch.where(drop_ok, false_m, ht))
        new_tm = torch.where(pick_ok | drop_ok, zero_m, tm)
        new_tm = torch.where(xfer_ok, new_tm | src_rmask | dst_rmask, new_tm)
        new_tm = torch.where(mix_ok, new_tm | src_rmask, new_tm)
        st.tip_mask[active_lanes] = new_tm

        ths = torch.where(pick_ok | drop_ok, false_m, ths)
        tma = torch.where(pick_ok | drop_ok, zero_m, tma)
        tmv = torch.where(pick_ok | drop_ok, one_m, tmv)

        safe_src_vol = src_vol.clamp(min=1)
        if use_i64_fast:
            rem_src_amt = (src_amt.clamp(min=0) * (src_vol - vol_t).clamp(min=0)) // safe_src_vol
            moved_amt = (src_amt.clamp(min=0) * vol_t.clamp(min=0)) // safe_src_vol
        else:
            rem_src_amt = _mul_div_floor_exact(src_amt, src_vol - vol_t, safe_src_vol)
            moved_amt = _mul_div_floor_exact(src_amt, vol_t, safe_src_vol)
        post_dst_amt = dst_amt + moved_amt
        post_dst_vol = dst_vol + vol_t

        ths, tma, tmv = _touch_solute(
            ths, tma, tmv, src_amt, src_vol, xfer_ok, use_i64_fast=use_i64_fast
        )
        ths, tma, tmv = _touch_solute(
            ths, tma, tmv, post_dst_amt, post_dst_vol, xfer_ok, use_i64_fast=use_i64_fast
        )
        ths, tma, tmv = _touch_solute(
            ths, tma, tmv, src_amt, src_vol, mix_ok, use_i64_fast=use_i64_fast
        )
        tip_has_solute[active_lanes] = ths
        tip_min_amt[active_lanes] = tma
        tip_min_vol[active_lanes] = tmv

        if bool(xfer_ok.any().item()):
            xl = active_lanes[xfer_ok]
            xs = src_c[xfer_ok]
            xd = dst_c[xfer_ok]
            xv = vol_t[xfer_ok]
            st.volume[xl, xs] = src_vol[xfer_ok] - xv
            st.volume[xl, xd] = post_dst_vol[xfer_ok]
            solute_amt[xl, xs] = rem_src_amt[xfer_ok]
            solute_amt[xl, xd] = post_dst_amt[xfer_ok]
            st.reagent_mask[xl, xd] = dst_rmask[xfer_ok] | src_rmask[xfer_ok]

        st.frozen[active_lanes, src_c] = torch.where(thaw_ok, false_m, src_frozen)
        st.sealed[active_lanes, src_c] = torch.where(
            seal_ok, true_m, torch.where(unseal_ok, false_m, src_sealed)
        )
        active_lanes = active_lanes[ok_now]

    return CheckResult(
        ok=(err_code == ERR_OK),
        err_code=err_code,
        first_err_step=first_err_step,
        final_state=st,
    )


def check_protocols_csr(
    init_state: LabStateBatch,
    csr_protocols: CSRProtocolBatch,
) -> CheckResult:
    """Validate ``B`` variable-length CSR protocols via active-cohort compaction (zero pad work)."""
    _validate_batch_alignment(init_state, csr_protocols)
    dev = init_state.device
    b = init_state.batch_size
    if b == 0:
        return CheckResult(
            ok=torch.zeros((0,), dtype=torch.bool, device=dev),
            err_code=torch.zeros((0,), dtype=torch.int64, device=dev),
            first_err_step=torch.zeros((0,), dtype=torch.int64, device=dev),
            final_state=init_state.clone(),
        )

    if dev.type == "cpu" and not torch.compiler.is_compiling():
        return _execute_csr_numpy_arrays(
            init_state=init_state,
            cu_steps=np.ascontiguousarray(csr_protocols.cu_steps.detach().numpy(), dtype=np.int32),
            step_indices=np.ascontiguousarray(
                csr_protocols.step_indices.detach().numpy(), dtype=np.int64
            ),
            op_f=np.ascontiguousarray(csr_protocols.op.detach().numpy(), dtype=np.int64),
            src_f=np.ascontiguousarray(csr_protocols.src.detach().numpy(), dtype=np.int64),
            dst_f=np.ascontiguousarray(csr_protocols.dst.detach().numpy(), dtype=np.int64),
            vol_f=np.ascontiguousarray(csr_protocols.vol.detach().numpy(), dtype=np.int64),
            temp_f=np.ascontiguousarray(csr_protocols.temp.detach().numpy(), dtype=np.int64),
            dur_f=np.ascontiguousarray(csr_protocols.duration.detach().numpy(), dtype=np.int64),
            pip_f=np.ascontiguousarray(csr_protocols.pipette.detach().numpy(), dtype=np.int64),
            rpm_f=np.ascontiguousarray(csr_protocols.rpm.detach().numpy(), dtype=np.int64),
            max_k=csr_protocols.max_active_steps,
        )

    return _check_protocols_csr_torch(init_state, csr_protocols)


def check_protocols_batched_dense_torch(
    init_state: LabStateBatch,
    protocols: ProtocolBatch,
    *,
    sync_free: bool = False,
) -> CheckResult:
    """CUDA-Graph-safe ``(T, B)`` PyTorch tensor checker over padded batches.

    By default the call issues a few host-device syncs: the state clone re-validates volume limits and
    a ``capacity.max()`` probe picks the int64 fast path. With ``sync_free=True`` (implied while a CUDA
    graph is capturing) both are skipped and the exact 120-bit path runs, so the call never syncs.
    """
    _validate_batch_alignment(init_state, protocols)
    dev = init_state.device
    is_capturing = dev.type == "cuda" and torch.cuda.is_current_stream_capturing()
    skip_syncs = sync_free or is_capturing
    st = init_state.clone(validate=not skip_syncs)
    b, c = st.volume.shape
    t_steps = protocols.max_steps

    if b == 0:
        return CheckResult(
            ok=torch.zeros((0,), dtype=torch.bool, device=dev),
            err_code=torch.zeros((0,), dtype=torch.int64, device=dev),
            first_err_step=torch.zeros((0,), dtype=torch.int64, device=dev),
            final_state=st,
        )

    err_code = torch.zeros((b,), dtype=torch.int64, device=dev)
    first_err_step = torch.full((b,), -1, dtype=torch.int64, device=dev)
    zero_b = torch.zeros((b,), dtype=torch.int64, device=dev)
    one_b = torch.ones((b,), dtype=torch.int64, device=dev)
    true_b = torch.ones((b,), dtype=torch.bool, device=dev)
    false_b = torch.zeros((b,), dtype=torch.bool, device=dev)
    pip_min, pip_max = _pipette_bounds_tensors(dev)

    # Initial-state well-formedness checks (matching LabLean initChecks prior to step 0)
    bad_cap = (st.capacity < 0).any(dim=1)
    bad_neg_vol = (st.volume < 0).any(dim=1)
    bad_overfull = (st.volume > st.capacity).any(dim=1)
    bad_masks = (
        (st.reagent_mask < 0).any(dim=1)
        | (st.tip_mask < 0)
        | ((~st.has_tip) & (st.tip_mask != 0))
    )
    err_code = torch.where((err_code == 0) & bad_cap, ERR_BAD_CONTAINER, err_code)
    err_code = torch.where((err_code == 0) & bad_neg_vol, ERR_NOT_ENOUGH, err_code)
    err_code = torch.where((err_code == 0) & bad_overfull, ERR_OVERFLOW, err_code)
    err_code = torch.where((err_code == 0) & bad_masks, ERR_CONTAMINATED, err_code)
    first_err_step = torch.where(err_code != ERR_OK, zero_b, first_err_step)

    # Track non-diluent solute amounts (1e-5 uL integer units) and minimum touched concentration on tip
    dil_mask = int(st.diluent_mask)
    has_non_dil = ((st.reagent_mask & (~dil_mask)) != 0) & (st.volume > 0)
    solute_amt = torch.where(has_non_dil, st.volume * AMT_SCALE, torch.zeros_like(st.volume))
    tip_has_solute = st.has_tip & ((st.tip_mask & (~dil_mask)) != 0)
    tip_min_amt = torch.where(
        tip_has_solute, torch.full((b,), AMT_SCALE, dtype=torch.int64, device=dev), zero_b
    )
    tip_min_vol = one_b.clone()

    use_i64_fast = (
        not torch.compiler.is_compiling()
        and not skip_syncs
        and c > 0
        and bool(int(st.capacity.max().item()) <= _FAST_I64_MAX_CAP_TENTHS_UL)
    )

    # Transpose (B, T) -> (T, B) contiguous once so per-step vectors have stride 1
    op_tb = protocols.op.transpose(0, 1).contiguous()
    src_tb = protocols.src.transpose(0, 1).contiguous()
    dst_tb = protocols.dst.transpose(0, 1).contiguous()
    vol_tb = protocols.vol.transpose(0, 1).contiguous()
    temp_tb = protocols.temp.transpose(0, 1).contiguous()
    dur_tb = protocols.duration.transpose(0, 1).contiguous()
    pip_tb = protocols.pipette.transpose(0, 1).contiguous()
    rpm_tb = protocols.rpm.transpose(0, 1).contiguous()
    pad_tb = protocols.pad_mask.transpose(0, 1).contiguous()

    for t in range(t_steps):
        op_t = op_tb[t]
        padded = pad_tb[t]
        active = (err_code == ERR_OK) & (~padded) & (op_t != OP_NOOP)

        src_t = src_tb[t]
        dst_t = dst_tb[t]
        vol_t = vol_tb[t]
        temp_t = temp_tb[t]
        dur_t = dur_tb[t]
        pip_t = pip_tb[t]
        rpm_t = rpm_tb[t]

        step_err = zero_b.clone()

        # 1. Valid op check (1..9 since NOOP=0 is excluded from active)
        bad_op = (op_t < OP_NOOP) | (op_t > OP_CENTRIFUGE)
        step_err = torch.where((step_err == 0) & bad_op, ERR_BAD_OP, step_err)

        # 2. Container index bounds check (op >= OP_TRANSFER uses src; TRANSFER and CENTRIFUGE use dst)
        uses_src = op_t >= OP_TRANSFER
        uses_dst = (op_t == OP_TRANSFER) | (op_t == OP_CENTRIFUGE)
        bad_c = (uses_src & ((src_t < 0) | (src_t >= c))) | (
            uses_dst & ((dst_t < 0) | (dst_t >= c))
        )
        step_err = torch.where((step_err == 0) & bad_c, ERR_BAD_CONTAINER, step_err)

        # Safe clamped 2D indices for row-wise gather / scatter (no syncs, CUDA-graph friendly)
        src_c2 = src_t.clamp(0, c - 1).unsqueeze(1)
        dst_c2 = dst_t.clamp(0, c - 1).unsqueeze(1)

        src_vol = st.volume.gather(1, src_c2).squeeze(1)
        dst_vol = st.volume.gather(1, dst_c2).squeeze(1)
        dst_cap = st.capacity.gather(1, dst_c2).squeeze(1)
        src_sealed = st.sealed.gather(1, src_c2).squeeze(1)
        dst_sealed = st.sealed.gather(1, dst_c2).squeeze(1)
        src_frozen = st.frozen.gather(1, src_c2).squeeze(1)
        src_rmask = st.reagent_mask.gather(1, src_c2).squeeze(1)
        dst_rmask = st.reagent_mask.gather(1, dst_c2).squeeze(1)
        src_amt = solute_amt.gather(1, src_c2).squeeze(1)
        dst_amt = solute_amt.gather(1, dst_c2).squeeze(1)

        pip_c = pip_t.clamp(0, 5)
        valid_pip = (
            (pip_t >= PIP_P2)
            & (pip_t <= PIP_P1000)
            & (vol_t >= pip_min.gather(0, pip_c))
            & (vol_t <= pip_max.gather(0, pip_c))
        )

        is_pick = op_t == OP_PICK_TIP
        is_drop = op_t == OP_DROP_TIP
        is_xfer = op_t == OP_TRANSFER
        is_mix = op_t == OP_MIX
        is_pip_op = is_xfer | is_mix

        step_err = torch.where(
            (step_err == 0) & is_pick & st.has_tip, ERR_TIP_ALREADY_ON, step_err
        )
        step_err = torch.where(
            (step_err == 0) & (is_drop | is_pip_op) & (~st.has_tip), ERR_NO_TIP, step_err
        )
        step_err = torch.where(
            (step_err == 0) & is_pip_op & (~valid_pip), ERR_BAD_PIPETTE, step_err
        )
        step_err = torch.where(
            (step_err == 0) & is_xfer & (src_t == dst_t), ERR_SAME_CONTAINER, step_err
        )
        step_err = torch.where(
            (step_err == 0) & ((is_xfer & (src_sealed | dst_sealed)) | (is_mix & src_sealed)),
            ERR_SEALED,
            step_err,
        )
        step_err = torch.where(
            (step_err == 0) & is_pip_op & src_frozen, ERR_FROZEN, step_err
        )
        bit_contam = (st.tip_mask & (~src_rmask)) != 0
        if use_i64_fast:
            conc_contam = (
                tip_has_solute
                & (src_vol > 0)
                & (
                    (1000 * src_amt.clamp(min=0)) * tip_min_vol
                    > ((1000 + CONC_TOL_PERMILLE) * tip_min_amt.clamp(min=0)) * src_vol
                )
            )
        else:
            conc_contam = (
                tip_has_solute
                & (src_vol > 0)
                & _gt_mul_u120(
                    1000 * src_amt.clamp(min=0),
                    tip_min_vol,
                    (1000 + CONC_TOL_PERMILLE) * tip_min_amt.clamp(min=0),
                    src_vol,
                )
            )
        step_err = torch.where(
            (step_err == 0) & is_pip_op & (bit_contam | conc_contam),
            ERR_CONTAMINATED,
            step_err,
        )
        step_err = torch.where(
            (step_err == 0) & is_pip_op & (src_vol < vol_t), ERR_NOT_ENOUGH, step_err
        )
        step_err = torch.where(
            (step_err == 0) & is_xfer & (dst_vol + vol_t > dst_cap), ERR_OVERFLOW, step_err
        )

        # OP_INCUBATE: valid temp/duration, thawed container, and sealed if >= HIGH_TEMP_SEAL_C
        is_inc = op_t == OP_INCUBATE
        step_err = torch.where(
            (step_err == 0) & is_inc & ((temp_t < MIN_INCUBATE_C) | (temp_t > MAX_INCUBATE_C)),
            ERR_BAD_TEMP,
            step_err,
        )
        step_err = torch.where(
            (step_err == 0) & is_inc & (dur_t <= 0), ERR_BAD_DURATION, step_err
        )
        step_err = torch.where(
            (step_err == 0) & is_inc & src_frozen, ERR_FROZEN, step_err
        )
        step_err = torch.where(
            (step_err == 0) & is_inc & (temp_t >= HIGH_TEMP_SEAL_C) & (~src_sealed),
            ERR_NOT_SEALED,
            step_err,
        )

        # OP_THAW: reject redundant thaw on an already-thawed container
        is_thaw = op_t == OP_THAW
        step_err = torch.where(
            (step_err == 0) & is_thaw & (~src_frozen), ERR_FROZEN, step_err
        )

        # OP_SEAL / OP_UNSEAL
        is_seal = op_t == OP_SEAL
        is_unseal = op_t == OP_UNSEAL
        step_err = torch.where((step_err == 0) & is_seal & src_sealed, ERR_SEALED, step_err)
        step_err = torch.where(
            (step_err == 0) & is_unseal & (~src_sealed), ERR_NOT_SEALED, step_err
        )

        # OP_CENTRIFUGE
        is_spin = op_t == OP_CENTRIFUGE
        step_err = torch.where(
            (step_err == 0) & is_spin & (src_t == dst_t), ERR_SAME_CONTAINER, step_err
        )
        step_err = torch.where(
            (step_err == 0) & is_spin & ((rpm_t <= 0) | (rpm_t > MAX_RPM)),
            ERR_BAD_RPM,
            step_err,
        )
        step_err = torch.where(
            (step_err == 0) & is_spin & (dur_t <= 0), ERR_BAD_DURATION, step_err
        )
        step_err = torch.where(
            (step_err == 0) & is_spin & ((~src_sealed) | (~dst_sealed)),
            ERR_NOT_SEALED,
            step_err,
        )
        step_err = torch.where(
            (step_err == 0) & is_spin & ((src_vol - dst_vol).abs() > ROTOR_TOL_TENTHS_UL),
            ERR_UNBALANCED,
            step_err,
        )

        failed_now = active & (step_err != ERR_OK)
        err_code = torch.where(failed_now, step_err, err_code)
        first_err_step = torch.where(failed_now, t, first_err_step)

        # Sync-free state transitions on active lanes that passed all checks
        ok_now = active & (step_err == ERR_OK)
        pick_ok = ok_now & is_pick
        drop_ok = ok_now & is_drop
        xfer_ok = ok_now & is_xfer
        mix_ok = ok_now & is_mix
        thaw_ok = ok_now & is_thaw
        seal_ok = ok_now & is_seal
        unseal_ok = ok_now & is_unseal

        st.has_tip = torch.where(pick_ok, true_b, torch.where(drop_ok, false_b, st.has_tip))
        st.tip_mask = torch.where(pick_ok | drop_ok, zero_b, st.tip_mask)
        st.tip_mask = torch.where(
            xfer_ok, st.tip_mask | src_rmask | dst_rmask, st.tip_mask
        )
        st.tip_mask = torch.where(mix_ok, st.tip_mask | src_rmask, st.tip_mask)

        tip_has_solute = torch.where(pick_ok | drop_ok, false_b, tip_has_solute)
        tip_min_amt = torch.where(pick_ok | drop_ok, zero_b, tip_min_amt)
        tip_min_vol = torch.where(pick_ok | drop_ok, one_b, tip_min_vol)

        safe_src_vol = src_vol.clamp(min=1)
        if use_i64_fast:
            rem_src_amt = (src_amt.clamp(min=0) * (src_vol - vol_t).clamp(min=0)) // safe_src_vol
            moved_amt = (src_amt.clamp(min=0) * vol_t.clamp(min=0)) // safe_src_vol
        else:
            rem_src_amt = _mul_div_floor_exact(src_amt, src_vol - vol_t, safe_src_vol)
            moved_amt = _mul_div_floor_exact(src_amt, vol_t, safe_src_vol)
        post_dst_amt = dst_amt + moved_amt
        post_dst_vol = dst_vol + vol_t

        tip_has_solute, tip_min_amt, tip_min_vol = _touch_solute(
            tip_has_solute, tip_min_amt, tip_min_vol, src_amt, src_vol, xfer_ok, use_i64_fast=use_i64_fast
        )
        tip_has_solute, tip_min_amt, tip_min_vol = _touch_solute(
            tip_has_solute, tip_min_amt, tip_min_vol, post_dst_amt, post_dst_vol, xfer_ok, use_i64_fast=use_i64_fast
        )
        tip_has_solute, tip_min_amt, tip_min_vol = _touch_solute(
            tip_has_solute, tip_min_amt, tip_min_vol, src_amt, src_vol, mix_ok, use_i64_fast=use_i64_fast
        )

        delta_v = torch.where(xfer_ok, vol_t, zero_b).unsqueeze(1)
        st.volume.scatter_add_(1, src_c2, -delta_v)
        st.volume.scatter_add_(1, dst_c2, delta_v)

        solute_amt.scatter_add_(
            1, src_c2, torch.where(xfer_ok, rem_src_amt - src_amt, zero_b).unsqueeze(1)
        )
        solute_amt.scatter_add_(
            1, dst_c2, torch.where(xfer_ok, moved_amt, zero_b).unsqueeze(1)
        )

        new_dst_rm = torch.where(xfer_ok, dst_rmask | src_rmask, dst_rmask).unsqueeze(1)
        st.reagent_mask.scatter_(1, dst_c2, new_dst_rm)

        new_frozen = torch.where(thaw_ok, false_b, src_frozen).unsqueeze(1)
        st.frozen.scatter_(1, src_c2, new_frozen)

        new_sealed = torch.where(
            seal_ok, true_b, torch.where(unseal_ok, false_b, src_sealed)
        ).unsqueeze(1)
        st.sealed.scatter_(1, src_c2, new_sealed)

    return CheckResult(
        ok=(err_code == ERR_OK),
        err_code=err_code,
        first_err_step=first_err_step,
        final_state=st,
    )


def check_protocols_batched(
    init_state: LabStateBatch,
    protocols: ProtocolBatch,
) -> CheckResult:
    """Check ``B`` protocols simultaneously (CPU active-cohort CSR fastpath; CUDA sync-free tensor path)."""
    _validate_batch_alignment(init_state, protocols)
    dev = init_state.device
    b = init_state.batch_size
    if b == 0:
        return CheckResult(
            ok=torch.zeros((0,), dtype=torch.bool, device=dev),
            err_code=torch.zeros((0,), dtype=torch.int64, device=dev),
            first_err_step=torch.zeros((0,), dtype=torch.int64, device=dev),
            final_state=init_state.clone(),
        )

    if dev.type == "cpu" and not torch.compiler.is_compiling():
        t = protocols.max_steps
        assert protocols.pad_mask is not None and protocols.rpm is not None
        op_np = np.ascontiguousarray(protocols.op.detach().numpy())
        pad_np = np.ascontiguousarray(protocols.pad_mask.detach().numpy())
        keep = (~pad_np) & (op_np != OP_NOOP)
        row_counts = keep.sum(axis=1, dtype=np.int32)
        cu_np = np.empty(b + 1, dtype=np.int32)
        cu_np[0] = 0
        np.cumsum(row_counts, dtype=np.int32, out=cu_np[1:])
        max_k = int(row_counts.max())
        if max_k == 0:
            empty_i64 = np.empty(0, dtype=np.int64)
            return _execute_csr_numpy_arrays(
                init_state=init_state,
                cu_steps=cu_np,
                step_indices=empty_i64,
                op_f=empty_i64,
                src_f=empty_i64,
                dst_f=empty_i64,
                vol_f=empty_i64,
                temp_f=empty_i64,
                dur_f=empty_i64,
                pip_f=empty_i64,
                rpm_f=empty_i64,
                max_k=0,
            )

        flat_idx = np.flatnonzero(keep)
        raw_cols = (flat_idx % t).astype(np.int64, copy=False)
        return _execute_csr_numpy_arrays(
            init_state=init_state,
            cu_steps=cu_np,
            step_indices=raw_cols,
            op_f=op_np.ravel()[flat_idx],
            src_f=np.ascontiguousarray(protocols.src.detach().numpy()).ravel()[flat_idx],
            dst_f=np.ascontiguousarray(protocols.dst.detach().numpy()).ravel()[flat_idx],
            vol_f=np.ascontiguousarray(protocols.vol.detach().numpy()).ravel()[flat_idx],
            temp_f=np.ascontiguousarray(protocols.temp.detach().numpy()).ravel()[flat_idx],
            dur_f=np.ascontiguousarray(protocols.duration.detach().numpy()).ravel()[flat_idx],
            pip_f=np.ascontiguousarray(protocols.pipette.detach().numpy()).ravel()[flat_idx],
            rpm_f=np.ascontiguousarray(protocols.rpm.detach().numpy()).ravel()[flat_idx],
            max_k=max_k,
        )

    return check_protocols_batched_dense_torch(init_state, protocols)


def export_python_inputs(
    init_state: LabStateBatch,
    protocols: ProtocolBatch,
) -> dict[str, Any]:
    """Convert tensor batch to plain Python nested lists for pure-Python baseline timing."""
    _validate_batch_alignment(init_state, protocols)
    st_cpu = init_state.to("cpu")
    pr_cpu = protocols.to("cpu")
    return {
        "volume": st_cpu.volume.tolist(),
        "capacity": st_cpu.capacity.tolist(),
        "sealed": st_cpu.sealed.tolist(),
        "frozen": st_cpu.frozen.tolist(),
        "reagent_mask": st_cpu.reagent_mask.tolist(),
        "has_tip": st_cpu.has_tip.tolist(),
        "tip_mask": st_cpu.tip_mask.tolist(),
        "diluent_mask": int(st_cpu.diluent_mask),
        "op": pr_cpu.op.tolist(),
        "src": pr_cpu.src.tolist(),
        "dst": pr_cpu.dst.tolist(),
        "vol": pr_cpu.vol.tolist(),
        "temp": pr_cpu.temp.tolist(),
        "duration": pr_cpu.duration.tolist(),
        "pipette": pr_cpu.pipette.tolist(),
        "rpm": pr_cpu.rpm.tolist(),
        "pad_mask": pr_cpu.pad_mask.tolist(),
    }


def check_protocols_python_lists(
    py_data: dict[str, Any],
) -> tuple[list[bool], list[int], list[int], dict[str, list[Any]]]:
    """Plain-Python reference loop checking one protocol at a time over Python lists.

    Returns (oks, err_codes, first_err_steps, final_state) where final_state maps each
    LabStateBatch field (volume, sealed, frozen, reagent_mask, has_tip, tip_mask) to per-protocol values.
    """
    b = len(py_data["volume"])
    c = len(py_data["volume"][0]) if b > 0 else 0
    t_steps = len(py_data["op"][0]) if b > 0 else 0
    dil_mask = int(py_data.get("diluent_mask", 0))

    oks: list[bool] = []
    errs: list[int] = []
    err_steps: list[int] = []
    final_state: dict[str, list[Any]] = {
        "volume": [],
        "sealed": [],
        "frozen": [],
        "reagent_mask": [],
        "has_tip": [],
        "tip_mask": [],
    }

    uses_src_ops = {
        OP_TRANSFER,
        OP_MIX,
        OP_INCUBATE,
        OP_THAW,
        OP_SEAL,
        OP_UNSEAL,
        OP_CENTRIFUGE,
    }
    uses_dst_ops = {OP_TRANSFER, OP_CENTRIFUGE}

    for i in range(b):
        vol = list(py_data["volume"][i])
        cap = py_data["capacity"][i]
        sealed = list(py_data["sealed"][i])
        frozen = list(py_data["frozen"][i])
        rmask = list(py_data["reagent_mask"][i])
        has_tip = bool(py_data["has_tip"][i])
        tip_mask = int(py_data["tip_mask"][i])

        ops_i = py_data["op"][i]
        srcs_i = py_data["src"][i]
        dsts_i = py_data["dst"][i]
        vols_i = py_data["vol"][i]
        temps_i = py_data["temp"][i]
        durs_i = py_data["duration"][i]
        pips_i = py_data["pipette"][i]
        rpms_i = py_data["rpm"][i]
        pads_i = py_data["pad_mask"][i]

        e_code = ERR_OK
        e_step = -1

        # Initial-state well-formedness checks (matching check_protocols_batched)
        if any(cp < 0 for cp in cap):
            e_code, e_step = ERR_BAD_CONTAINER, 0
        elif any(v < 0 for v in vol):
            e_code, e_step = ERR_NOT_ENOUGH, 0
        elif any(v > cp for v, cp in zip(vol, cap, strict=True)):
            e_code, e_step = ERR_OVERFLOW, 0
        elif any(rm < 0 for rm in rmask) or tip_mask < 0 or ((not has_tip) and tip_mask != 0):
            e_code, e_step = ERR_CONTAMINATED, 0

        solute_amt = [
            v * AMT_SCALE if ((rm & (~dil_mask)) != 0 and v > 0) else 0
            for v, rm in zip(vol, rmask, strict=True)
        ]
        tip_has_solute = has_tip and ((tip_mask & (~dil_mask)) != 0)
        tip_min_amt = AMT_SCALE if tip_has_solute else 0
        tip_min_vol = 1

        def _py_touch(l_amt: int, l_vol: int) -> None:
            nonlocal tip_has_solute, tip_min_amt, tip_min_vol
            if l_amt > 0 and l_vol > 0:
                if (not tip_has_solute) or (l_amt * tip_min_vol < tip_min_amt * l_vol):
                    tip_min_amt = l_amt
                    tip_min_vol = l_vol
                tip_has_solute = True

        for t in range(t_steps if e_code == ERR_OK else 0):
            if pads_i[t]:
                continue
            op = ops_i[t]
            if op == OP_NOOP:
                continue

            if op < OP_NOOP or op > OP_CENTRIFUGE:
                e_code, e_step = ERR_BAD_OP, t
                break

            s = srcs_i[t]
            d = dsts_i[t]
            if op in uses_src_ops and (s < 0 or s >= c):
                e_code, e_step = ERR_BAD_CONTAINER, t
                break
            if op in uses_dst_ops and (d < 0 or d >= c):
                e_code, e_step = ERR_BAD_CONTAINER, t
                break

            if op == OP_PICK_TIP:
                if has_tip:
                    e_code, e_step = ERR_TIP_ALREADY_ON, t
                    break
                has_tip = True
                tip_mask = 0
                tip_has_solute = False
                tip_min_amt = 0
                tip_min_vol = 1

            elif op == OP_DROP_TIP:
                if not has_tip:
                    e_code, e_step = ERR_NO_TIP, t
                    break
                has_tip = False
                tip_mask = 0
                tip_has_solute = False
                tip_min_amt = 0
                tip_min_vol = 1

            elif op == OP_TRANSFER:
                v = vols_i[t]
                p = pips_i[t]
                if not has_tip:
                    e_code, e_step = ERR_NO_TIP, t
                    break
                if p not in PIPETTE_RANGES_TENTHS_UL or not (
                    PIPETTE_RANGES_TENTHS_UL[p][0] <= v <= PIPETTE_RANGES_TENTHS_UL[p][1]
                ):
                    e_code, e_step = ERR_BAD_PIPETTE, t
                    break
                if s == d:
                    e_code, e_step = ERR_SAME_CONTAINER, t
                    break
                if sealed[s] or sealed[d]:
                    e_code, e_step = ERR_SEALED, t
                    break
                if frozen[s]:
                    e_code, e_step = ERR_FROZEN, t
                    break
                conc_bad = (
                    tip_has_solute
                    and vol[s] > 0
                    and (
                        1000 * solute_amt[s] * tip_min_vol
                        > (1000 + CONC_TOL_PERMILLE) * tip_min_amt * vol[s]
                    )
                )
                if (tip_mask & (~rmask[s])) != 0 or conc_bad:
                    e_code, e_step = ERR_CONTAMINATED, t
                    break
                if vol[s] < v:
                    e_code, e_step = ERR_NOT_ENOUGH, t
                    break
                if vol[d] + v > cap[d]:
                    e_code, e_step = ERR_OVERFLOW, t
                    break

                old_s_rm = rmask[s]
                old_d_rm = rmask[d]
                old_s_vol = vol[s]
                old_s_amt = solute_amt[s]
                rem_s_amt = (old_s_amt * (old_s_vol - v)) // old_s_vol
                moved_amt = (old_s_amt * v) // old_s_vol
                new_d_amt = solute_amt[d] + moved_amt
                new_d_vol = vol[d] + v

                _py_touch(old_s_amt, old_s_vol)
                _py_touch(new_d_amt, new_d_vol)

                vol[s] -= v
                vol[d] = new_d_vol
                solute_amt[s] = rem_s_amt
                solute_amt[d] = new_d_amt
                rmask[d] = old_d_rm | old_s_rm
                tip_mask = tip_mask | old_s_rm | old_d_rm

            elif op == OP_MIX:
                v = vols_i[t]
                p = pips_i[t]
                if not has_tip:
                    e_code, e_step = ERR_NO_TIP, t
                    break
                if p not in PIPETTE_RANGES_TENTHS_UL or not (
                    PIPETTE_RANGES_TENTHS_UL[p][0] <= v <= PIPETTE_RANGES_TENTHS_UL[p][1]
                ):
                    e_code, e_step = ERR_BAD_PIPETTE, t
                    break
                if sealed[s]:
                    e_code, e_step = ERR_SEALED, t
                    break
                if frozen[s]:
                    e_code, e_step = ERR_FROZEN, t
                    break
                conc_bad = (
                    tip_has_solute
                    and vol[s] > 0
                    and (
                        1000 * solute_amt[s] * tip_min_vol
                        > (1000 + CONC_TOL_PERMILLE) * tip_min_amt * vol[s]
                    )
                )
                if (tip_mask & (~rmask[s])) != 0 or conc_bad:
                    e_code, e_step = ERR_CONTAMINATED, t
                    break
                if vol[s] < v:
                    e_code, e_step = ERR_NOT_ENOUGH, t
                    break
                _py_touch(solute_amt[s], vol[s])
                tip_mask = tip_mask | rmask[s]

            elif op == OP_INCUBATE:
                tc = temps_i[t]
                dur = durs_i[t]
                if tc < MIN_INCUBATE_C or tc > MAX_INCUBATE_C:
                    e_code, e_step = ERR_BAD_TEMP, t
                    break
                if dur <= 0:
                    e_code, e_step = ERR_BAD_DURATION, t
                    break
                if frozen[s]:
                    e_code, e_step = ERR_FROZEN, t
                    break
                if tc >= HIGH_TEMP_SEAL_C and (not sealed[s]):
                    e_code, e_step = ERR_NOT_SEALED, t
                    break

            elif op == OP_THAW:
                if not frozen[s]:
                    e_code, e_step = ERR_FROZEN, t
                    break
                frozen[s] = False

            elif op == OP_SEAL:
                if sealed[s]:
                    e_code, e_step = ERR_SEALED, t
                    break
                sealed[s] = True

            elif op == OP_UNSEAL:
                if not sealed[s]:
                    e_code, e_step = ERR_NOT_SEALED, t
                    break
                sealed[s] = False

            elif op == OP_CENTRIFUGE:
                rpm = rpms_i[t]
                dur = durs_i[t]
                if s == d:
                    e_code, e_step = ERR_SAME_CONTAINER, t
                    break
                if rpm <= 0 or rpm > MAX_RPM:
                    e_code, e_step = ERR_BAD_RPM, t
                    break
                if dur <= 0:
                    e_code, e_step = ERR_BAD_DURATION, t
                    break
                if (not sealed[s]) or (not sealed[d]):
                    e_code, e_step = ERR_NOT_SEALED, t
                    break
                if abs(vol[s] - vol[d]) > ROTOR_TOL_TENTHS_UL:
                    e_code, e_step = ERR_UNBALANCED, t
                    break

        oks.append(e_code == ERR_OK)
        errs.append(e_code)
        err_steps.append(e_step)
        final_state["volume"].append(vol)
        final_state["sealed"].append(sealed)
        final_state["frozen"].append(frozen)
        final_state["reagent_mask"].append(rmask)
        final_state["has_tip"].append(has_tip)
        final_state["tip_mask"].append(tip_mask)

    return oks, errs, err_steps, final_state


def check_protocols_python(
    init_state: LabStateBatch,
    protocols: ProtocolBatch,
) -> CheckResult:
    """Plain-Python reference checker returning a CheckResult matching check_protocols_batched."""
    _validate_batch_alignment(init_state, protocols)
    dev = init_state.device
    if init_state.batch_size == 0:
        return CheckResult(
            ok=torch.zeros((0,), dtype=torch.bool, device=dev),
            err_code=torch.zeros((0,), dtype=torch.int64, device=dev),
            first_err_step=torch.zeros((0,), dtype=torch.int64, device=dev),
            final_state=init_state.clone(),
        )
    py_data = export_python_inputs(init_state, protocols)
    oks, errs, err_steps, fs = check_protocols_python_lists(py_data)

    final_st = LabStateBatch(
        volume=torch.tensor(fs["volume"], dtype=torch.int64, device=dev),
        capacity=init_state.capacity.clone(),
        sealed=torch.tensor(fs["sealed"], dtype=torch.bool, device=dev),
        frozen=torch.tensor(fs["frozen"], dtype=torch.bool, device=dev),
        reagent_mask=torch.tensor(fs["reagent_mask"], dtype=torch.int64, device=dev),
        has_tip=torch.tensor(fs["has_tip"], dtype=torch.bool, device=dev),
        tip_mask=torch.tensor(fs["tip_mask"], dtype=torch.int64, device=dev),
        diluent_mask=init_state.diluent_mask,
    )
    return CheckResult(
        ok=torch.tensor(oks, dtype=torch.bool, device=dev),
        err_code=torch.tensor(errs, dtype=torch.int64, device=dev),
        first_err_step=torch.tensor(err_steps, dtype=torch.int64, device=dev),
        final_state=final_st,
    )
