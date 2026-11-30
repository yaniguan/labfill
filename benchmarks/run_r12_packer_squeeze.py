#!/usr/bin/env python3
"""Round 12 (`R12`) Benchmark: Segment-Tree BFD/FFD Packer, CSR Rule Checker & Pinned Prefetcher.

Measures Before (`O(N * B)` linear bin scan + per-sequence `torch.arange` / `(T, B)` dense checker)
vs After (`O(N log B)` array-backed segment tree + pre-allocated NumPy `int32` CSR `cu_seqlens` &
`position_ids` + active-cohort CSR rule checker) across `1,000`, `10,000`, and `50,000` protocols,
writing `benchmarks/results/r12_packer_squeeze.json`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from labfill.checker import (
    CSRProtocolBatch,
    _gt_mul_u120,
    _mul_div_floor_exact,
    _pipette_bounds_tensors,
    _touch_solute,
    check_protocols_batched,
    check_protocols_csr,
)
from labfill.fast_packer import (
    CSRPackWorkspace,
    pack_bfd_linear_scan,
    pack_bfd_segment_tree,
    pack_ff_linear_scan,
    pack_ff_segment_tree,
    pack_ffd_linear_scan,
    pack_ffd_segment_tree,
)
from labfill.fill_gpu import (
    AsyncPinnedPackPrefetcher,
    ProtocolTransformer,
    build_batches_from_items,
    generate_protocol_sequences,
    packed_sequence_ce_loss,
)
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
    PIP_P2,
    PIP_P1000,
    ROTOR_TOL_TENTHS_UL,
    LabStateBatch,
    ProtocolBatch,
    make_random_protocols,
)


def _naive_materialize_csr_from_bins(
    bins: list[list[tuple[int, int, int]]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-R12 baseline CSR materializer: Python cumulative offsets + per-sequence `torch.arange`."""
    flat_lens = [ln for b in bins for (_idx, _off, ln) in b]
    offsets = [0]
    acc = 0
    for ln in flat_lens:
        acc += ln
        offsets.append(acc)
    cu = torch.tensor(offsets, dtype=torch.int32)
    pos = torch.cat([torch.arange(ln, dtype=torch.int32) for ln in flat_lens], dim=0)
    return cu, pos


def _legacy_dense_checker_u120(init_state: LabStateBatch, protocols: ProtocolBatch) -> Any:
    """Pre-R12 `(T, B)` PyTorch checker baseline (unconditional 120-bit limbs across all padded steps)."""
    st = init_state.clone()
    b, c = st.volume.shape
    t_steps = protocols.max_steps
    dev = st.device
    assert st.reagent_mask is not None and st.has_tip is not None and st.tip_mask is not None
    assert protocols.pad_mask is not None and protocols.rpm is not None

    err_code = torch.zeros((b,), dtype=torch.int64, device=dev)
    first_err_step = torch.full((b,), -1, dtype=torch.int64, device=dev)
    zero_b = torch.zeros((b,), dtype=torch.int64, device=dev)
    one_b = torch.ones((b,), dtype=torch.int64, device=dev)
    true_b = torch.ones((b,), dtype=torch.bool, device=dev)
    false_b = torch.zeros((b,), dtype=torch.bool, device=dev)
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
    tip_min_vol = one_b.clone()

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
        bad_op = (op_t < OP_NOOP) | (op_t > OP_CENTRIFUGE)
        step_err = torch.where((step_err == 0) & bad_op, ERR_BAD_OP, step_err)

        uses_src = op_t >= OP_TRANSFER
        uses_dst = (op_t == OP_TRANSFER) | (op_t == OP_CENTRIFUGE)
        bad_c = (uses_src & ((src_t < 0) | (src_t >= c))) | (
            uses_dst & ((dst_t < 0) | (dst_t >= c))
        )
        step_err = torch.where((step_err == 0) & bad_c, ERR_BAD_CONTAINER, step_err)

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

        step_err = torch.where((step_err == 0) & is_pick & st.has_tip, ERR_TIP_ALREADY_ON, step_err)
        step_err = torch.where((step_err == 0) & (is_drop | is_pip_op) & (~st.has_tip), ERR_NO_TIP, step_err)
        step_err = torch.where((step_err == 0) & is_pip_op & (~valid_pip), ERR_BAD_PIPETTE, step_err)
        step_err = torch.where((step_err == 0) & is_xfer & (src_t == dst_t), ERR_SAME_CONTAINER, step_err)
        step_err = torch.where(
            (step_err == 0) & ((is_xfer & (src_sealed | dst_sealed)) | (is_mix & src_sealed)),
            ERR_SEALED,
            step_err,
        )
        step_err = torch.where((step_err == 0) & is_pip_op & src_frozen, ERR_FROZEN, step_err)
        bit_contam = (st.tip_mask & (~src_rmask)) != 0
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

        failed_now = active & (step_err != ERR_OK)
        err_code = torch.where(failed_now, step_err, err_code)
        first_err_step = torch.where(failed_now, t, first_err_step)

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
        st.tip_mask = torch.where(xfer_ok, st.tip_mask | src_rmask | dst_rmask, st.tip_mask)
        st.tip_mask = torch.where(mix_ok, st.tip_mask | src_rmask, st.tip_mask)

        tip_has_solute = torch.where(pick_ok | drop_ok, false_b, tip_has_solute)
        tip_min_amt = torch.where(pick_ok | drop_ok, zero_b, tip_min_amt)
        tip_min_vol = torch.where(pick_ok | drop_ok, one_b, tip_min_vol)

        safe_src_vol = src_vol.clamp(min=1)
        rem_src_amt = _mul_div_floor_exact(src_amt, src_vol - vol_t, safe_src_vol)
        moved_amt = _mul_div_floor_exact(src_amt, vol_t, safe_src_vol)
        post_dst_amt = dst_amt + moved_amt
        post_dst_vol = dst_vol + vol_t

        tip_has_solute, tip_min_amt, tip_min_vol = _touch_solute(
            tip_has_solute, tip_min_amt, tip_min_vol, src_amt, src_vol, xfer_ok, use_i64_fast=False
        )
        tip_has_solute, tip_min_amt, tip_min_vol = _touch_solute(
            tip_has_solute, tip_min_amt, tip_min_vol, post_dst_amt, post_dst_vol, xfer_ok, use_i64_fast=False
        )
        tip_has_solute, tip_min_amt, tip_min_vol = _touch_solute(
            tip_has_solute, tip_min_amt, tip_min_vol, src_amt, src_vol, mix_ok, use_i64_fast=False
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

    return err_code == ERR_OK, err_code, first_err_step, st


def _make_skewed_protocol_batch(
    batch_size: int,
    max_steps: int = 64,
    seed: int = 42,
) -> tuple[LabStateBatch, ProtocolBatch]:
    """Generate skewed-length protocols (`6..64` steps, median ~14) mirroring real protocol corpora."""
    st, pr = make_random_protocols(
        batch_size=batch_size,
        max_steps=max_steps,
        num_containers=8,
        error_prob=0.45,
        seed=seed,
        device="cpu",
    )
    assert pr.pad_mask is not None
    rng = np.random.default_rng(seed + 505)
    active_caps = np.clip(np.round(rng.lognormal(mean=2.65, sigma=0.65, size=batch_size)).astype(int), 6, max_steps)
    cols = np.arange(max_steps)[None, :]
    tail_pad = torch.from_numpy(cols >= active_caps[:, None])
    pr.pad_mask = pr.pad_mask | tail_pad
    return st, pr


def benchmark_packer_scales(
    sizes: tuple[int, ...] = (1000, 10000, 50000),
    bin_cap: int = 512,
    seed: int = 2026,
) -> dict[str, list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    ws = CSRPackWorkspace(initial_sequences=max(sizes), initial_tokens=max(sizes) * 128)

    bfd_rows: list[dict[str, Any]] = []
    ffd_rows: list[dict[str, Any]] = []
    ff_rows: list[dict[str, Any]] = []

    for n in sizes:
        raw_lens = rng.lognormal(mean=4.2, sigma=0.85, size=n)
        lens_np = np.clip(np.round(raw_lens).astype(np.int32), 8, bin_cap)
        lens_list = lens_np.tolist()
        total_toks = int(lens_np.sum())

        # Warmup workspace & functions on small slice
        _ = pack_bfd_segment_tree(lens_np[: min(256, n)], bin_cap=bin_cap, workspace=ws)
        _ = pack_ffd_segment_tree(lens_np[: min(256, n)], bin_cap=bin_cap, workspace=ws)
        _ = pack_ff_segment_tree(lens_np[: min(256, n)], bin_cap=bin_cap, workspace=ws)

        before_reps = 1 if n >= 50000 else (3 if n >= 10000 else 5)
        after_reps = 7 if n >= 50000 else 11

        # 1. BFD: O(N * B) linear scan + naive CSR vs O(N log B) Segment-Tree + pre-allocated CSR
        before_bfd_times: list[float] = []
        bins_bfd_ref: list[list[tuple[int, int, int]]] = []
        cu_bfd_ref = torch.empty(0, dtype=torch.int32)
        pos_bfd_ref = torch.empty(0, dtype=torch.int32)
        for _ in range(before_reps):
            t0 = time.perf_counter()
            bins_bfd_ref = pack_bfd_linear_scan(lens_list, bin_cap=bin_cap)
            cu_bfd_ref, pos_bfd_ref = _naive_materialize_csr_from_bins(bins_bfd_ref)
            before_bfd_times.append(max(time.perf_counter() - t0, 1e-9))

        after_bfd_times: list[float] = []
        csr_bfd = pack_bfd_segment_tree(lens_np, bin_cap=bin_cap, workspace=ws)
        for _ in range(after_reps):
            t0 = time.perf_counter()
            csr_bfd = pack_bfd_segment_tree(lens_np, bin_cap=bin_cap, workspace=ws)
            after_bfd_times.append(max(time.perf_counter() - t0, 1e-9))

        exact_bfd_bins = csr_bfd.to_bins_slices() == bins_bfd_ref
        exact_bfd_csr = (
            np.array_equal(csr_bfd.cu_seqlens, cu_bfd_ref.numpy())
            and np.array_equal(csr_bfd.position_ids, pos_bfd_ref.numpy())
        )
        assert exact_bfd_bins and exact_bfd_csr, f"BFD parity mismatch at N={n}"

        b_med = statistics.median(before_bfd_times)
        a_med = statistics.median(after_bfd_times)
        bfd_rows.append(
            {
                "num_protocols": n,
                "bin_cap": bin_cap,
                "total_tokens": total_toks,
                "num_bins_before": len(bins_bfd_ref),
                "num_bins_after": csr_bfd.num_bins,
                "exact_bin_parity": exact_bfd_bins,
                "exact_csr_parity": exact_bfd_csr,
                "pad_tokens": csr_bfd.pad_tokens,
                "pad_waste_pct": round(csr_bfd.pad_waste_pct, 4),
                "useful_token_pct": round(100.0 * csr_bfd.useful_token_ratio, 4),
                "before_ms": round(b_med * 1000.0, 3),
                "after_ms": round(a_med * 1000.0, 3),
                "speedup_x": round(b_med / a_med, 2),
                "before_protocols_per_sec": round(n / b_med, 1),
                "after_protocols_per_sec": round(n / a_med, 1),
                "before_tokens_per_sec": round(total_toks / b_med, 1),
                "after_tokens_per_sec": round(total_toks / a_med, 1),
            }
        )
        print(
            f"[BFD N={n:,}] {b_med * 1e3:.2f} ms -> {a_med * 1e3:.2f} ms "
            f"({b_med / a_med:.1f}x, {n / a_med:,.0f} proto/s, {total_toks / a_med:,.0f} tok/s, "
            f"waste={csr_bfd.pad_waste_pct:.4f}%)"
        )

        # 2. FFD: O(N * B) linear scan + naive CSR vs O(N log B) Segment-Tree + pre-allocated CSR
        before_ffd_times: list[float] = []
        bins_ffd_ref: list[list[tuple[int, int, int]]] = []
        for _ in range(before_reps):
            t0 = time.perf_counter()
            bins_ffd_ref = pack_ffd_linear_scan(lens_list, bin_cap=bin_cap)
            _ = _naive_materialize_csr_from_bins(bins_ffd_ref)
            before_ffd_times.append(max(time.perf_counter() - t0, 1e-9))

        after_ffd_times: list[float] = []
        csr_ffd = pack_ffd_segment_tree(lens_np, bin_cap=bin_cap, workspace=ws)
        for _ in range(after_reps):
            t0 = time.perf_counter()
            csr_ffd = pack_ffd_segment_tree(lens_np, bin_cap=bin_cap, workspace=ws)
            after_ffd_times.append(max(time.perf_counter() - t0, 1e-9))

        exact_ffd_bins = csr_ffd.to_bins_slices() == bins_ffd_ref
        assert exact_ffd_bins, f"FFD parity mismatch at N={n}"
        bf_med = statistics.median(before_ffd_times)
        af_med = statistics.median(after_ffd_times)
        ffd_rows.append(
            {
                "num_protocols": n,
                "bin_cap": bin_cap,
                "total_tokens": total_toks,
                "num_bins_before": len(bins_ffd_ref),
                "num_bins_after": csr_ffd.num_bins,
                "exact_bin_parity": exact_ffd_bins,
                "pad_waste_pct": round(csr_ffd.pad_waste_pct, 4),
                "before_ms": round(bf_med * 1000.0, 3),
                "after_ms": round(af_med * 1000.0, 3),
                "speedup_x": round(bf_med / af_med, 2),
                "before_protocols_per_sec": round(n / bf_med, 1),
                "after_protocols_per_sec": round(n / af_med, 1),
                "before_tokens_per_sec": round(total_toks / bf_med, 1),
                "after_tokens_per_sec": round(total_toks / af_med, 1),
            }
        )
        print(
            f"[FFD N={n:,}] {bf_med * 1e3:.2f} ms -> {af_med * 1e3:.2f} ms "
            f"({bf_med / af_med:.1f}x, {n / af_med:,.0f} proto/s, waste={csr_ffd.pad_waste_pct:.4f}%)"
        )

        # 3. Online First-Fit (FF): O(N * B) scan vs O(N log B) Segment-Tree + CSR
        before_ff_times: list[float] = []
        bins_ff_ref: list[list[tuple[int, int, int]]] = []
        for _ in range(before_reps):
            t0 = time.perf_counter()
            bins_ff_ref = pack_ff_linear_scan(lens_list, bin_cap=bin_cap)
            _ = _naive_materialize_csr_from_bins(bins_ff_ref)
            before_ff_times.append(max(time.perf_counter() - t0, 1e-9))

        after_ff_times: list[float] = []
        csr_ff = pack_ff_segment_tree(lens_np, bin_cap=bin_cap, workspace=ws)
        for _ in range(after_reps):
            t0 = time.perf_counter()
            csr_ff = pack_ff_segment_tree(lens_np, bin_cap=bin_cap, workspace=ws)
            after_ff_times.append(max(time.perf_counter() - t0, 1e-9))

        exact_ff_bins = csr_ff.to_bins_slices() == bins_ff_ref
        assert exact_ff_bins, f"FF parity mismatch at N={n}"
        bff_med = statistics.median(before_ff_times)
        aff_med = statistics.median(after_ff_times)
        ff_rows.append(
            {
                "num_protocols": n,
                "bin_cap": bin_cap,
                "total_tokens": total_toks,
                "num_bins_before": len(bins_ff_ref),
                "num_bins_after": csr_ff.num_bins,
                "exact_bin_parity": exact_ff_bins,
                "pad_waste_pct": round(csr_ff.pad_waste_pct, 4),
                "before_ms": round(bff_med * 1000.0, 3),
                "after_ms": round(aff_med * 1000.0, 3),
                "speedup_x": round(bff_med / aff_med, 2),
                "before_protocols_per_sec": round(n / bff_med, 1),
                "after_protocols_per_sec": round(n / aff_med, 1),
                "before_tokens_per_sec": round(total_toks / bff_med, 1),
                "after_tokens_per_sec": round(total_toks / aff_med, 1),
            }
        )
        print(
            f"[FF  N={n:,}] {bff_med * 1e3:.2f} ms -> {aff_med * 1e3:.2f} ms "
            f"({bff_med / aff_med:.1f}x, {n / aff_med:,.0f} proto/s, waste={csr_ff.pad_waste_pct:.4f}%)"
        )

    return {"bfd": bfd_rows, "ffd": ffd_rows, "ff": ff_rows}


def benchmark_checker_scales(
    sizes: tuple[int, ...] = (1000, 10000, 50000),
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for n in sizes:
        st, pr = _make_skewed_protocol_batch(batch_size=n, max_steps=64, seed=900 + n)
        csr_pr = CSRProtocolBatch.from_protocol_batch(pr)

        # Warmup & exact parity assertion
        ref_ok, ref_ec, ref_fes, ref_st = _legacy_dense_checker_u120(st, pr)
        bat_res = check_protocols_batched(st, pr)
        csr_res = check_protocols_csr(st, csr_pr)

        parity_ok = bool(
            torch.equal(ref_ok, bat_res.ok)
            and torch.equal(ref_ec, bat_res.err_code)
            and torch.equal(ref_fes, bat_res.first_err_step)
            and torch.equal(ref_ok, csr_res.ok)
            and torch.equal(ref_ec, csr_res.err_code)
            and torch.equal(ref_fes, csr_res.first_err_step)
            and all(
                torch.equal(getattr(ref_st, fn), getattr(csr_res.final_state, fn))
                for fn in ("volume", "capacity", "sealed", "frozen", "reagent_mask", "has_tip", "tip_mask")
            )
        )
        assert parity_ok, f"Checker parity failed at B={n}"

        legacy_reps = 2 if n >= 50000 else 5
        fast_reps = 5 if n >= 50000 else 7

        leg_times: list[float] = []
        for _ in range(legacy_reps):
            t0 = time.perf_counter()
            _legacy_dense_checker_u120(st, pr)
            leg_times.append(max(time.perf_counter() - t0, 1e-9))

        bat_times: list[float] = []
        for _ in range(fast_reps):
            t0 = time.perf_counter()
            check_protocols_batched(st, pr)
            bat_times.append(max(time.perf_counter() - t0, 1e-9))

        csr_times: list[float] = []
        for _ in range(fast_reps):
            t0 = time.perf_counter()
            check_protocols_csr(st, csr_pr)
            csr_times.append(max(time.perf_counter() - t0, 1e-9))

        leg_med = statistics.median(leg_times)
        bat_med = statistics.median(bat_times)
        csr_med = statistics.median(csr_times)
        active_steps = csr_pr.total_active_steps

        rows.append(
            {
                "num_protocols": n,
                "max_padded_steps": pr.max_steps,
                "total_active_steps": active_steps,
                "exact_parity": parity_ok,
                "before_dense_u120_ms": round(leg_med * 1000.0, 3),
                "after_batched_fastpath_ms": round(bat_med * 1000.0, 3),
                "after_prepacked_csr_ms": round(csr_med * 1000.0, 3),
                "batched_speedup_x": round(leg_med / bat_med, 2),
                "csr_speedup_x": round(leg_med / csr_med, 2),
                "before_protocols_per_sec": round(n / leg_med, 1),
                "after_batched_protocols_per_sec": round(n / bat_med, 1),
                "after_csr_protocols_per_sec": round(n / csr_med, 1),
                "after_csr_active_steps_per_sec": round(active_steps / csr_med, 1),
            }
        )
        print(
            f"[Checker B={n:,}] {leg_med * 1e3:.2f} ms -> batched={bat_med * 1e3:.2f} ms "
            f"({leg_med / bat_med:.2f}x) / csr={csr_med * 1e3:.2f} ms "
            f"({leg_med / csr_med:.2f}x, {n / csr_med:,.0f} proto/s)"
        )
    return rows


def benchmark_async_prefetcher() -> dict[str, Any]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items = generate_protocol_sequences(num_sequences=256, min_len=8, max_len=512, seed=12)
    batches = build_batches_from_items(items, "packed_obfd", pack_len=512, pack_rows_per_batch=4)

    torch.manual_seed(12)
    m_sync = ProtocolTransformer(d_model=128, n_heads=4, n_layers=2, d_ff=512).to(dev)
    opt_sync = torch.optim.AdamW(m_sync.parameters(), lr=3e-4)
    sync_losses: list[float] = []
    for b in batches:
        bd = b.to(dev)
        opt_sync.zero_grad(set_to_none=True)
        loss = packed_sequence_ce_loss(
            m_sync(bd.input_ids, bd.position_ids, seq_id=bd.seq_id, mode="dense"),
            bd.labels,
            seq_id=bd.seq_id,
        )
        loss.backward()
        opt_sync.step()
        sync_losses.append(float(loss.detach().cpu().item()))

    torch.manual_seed(12)
    m_pref = ProtocolTransformer(d_model=128, n_heads=4, n_layers=2, d_ff=512).to(dev)
    opt_pref = torch.optim.AdamW(m_pref.parameters(), lr=3e-4)
    prefetcher = AsyncPinnedPackPrefetcher(batches, device=dev, num_buffers=2, pin_memory=True)
    pref_losses: list[float] = []
    for bd in prefetcher:
        opt_pref.zero_grad(set_to_none=True)
        loss = packed_sequence_ce_loss(
            m_pref(bd.input_ids, bd.position_ids, seq_id=bd.seq_id, mode="dense"),
            bd.labels,
            seq_id=bd.seq_id,
        )
        loss.backward()
        opt_pref.step()
        pref_losses.append(float(loss.detach().cpu().item()))

    max_loss_diff = max(abs(a - b) for a, b in zip(sync_losses, pref_losses, strict=True))
    return {
        "device": str(dev),
        "is_cuda_async": prefetcher.is_cuda_async,
        "num_buffers": prefetcher.num_buffers,
        "batches_yielded": prefetcher.batches_yielded,
        "slot_history": prefetcher.slot_history,
        "h2d_bytes_transferred": prefetcher.h2d_bytes_transferred,
        "pinned_slot_reuses": prefetcher.pinned_slot_reuses,
        "max_step_loss_abs_diff": round(max_loss_diff, 10),
        "exact_loss_parity": max_loss_diff < 1e-6,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Round 12 labfill squeeze benchmarks.")
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "results" / "r12_packer_squeeze.json",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    packer_res = benchmark_packer_scales(sizes=(1000, 10000, 50000), bin_cap=512, seed=2026)
    checker_res = benchmark_checker_scales(sizes=(1000, 10000, 50000))
    prefetch_res = benchmark_async_prefetcher()
    wall_s = time.perf_counter() - t_start

    payload = {
        "round": "R12",
        "repo": "labfill",
        "layer": "L3",
        "date": dt.date.today().isoformat(),
        "machine": {
            "os": platform.platform(),
            "cpu_model": platform.processor() or "unknown",
            "cpu_cores": os.cpu_count() or 1,
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU host)",
        },
        "benchmark_wall_sec": round(wall_s, 2),
        "packer_squeeze": packer_res,
        "checker_csr_squeeze": checker_res,
        "async_pinned_prefetcher": prefetch_res,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved R12 benchmark receipt to {args.out} ({wall_s:.2f}s)")


if __name__ == "__main__":
    main()
