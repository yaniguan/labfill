"""Round 12 (`R12`) tests: Segment-Tree BFD/FFD/FF packers, AsyncPinnedPackPrefetcher & CSR checker."""

from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from labfill.checker import (
    CSRProtocolBatch,
    _check_protocols_csr_torch,
    check_protocols_batched,
    check_protocols_batched_dense_torch,
    check_protocols_csr,
    check_protocols_python,
)
from labfill.fast_packer import (
    CSRPackWorkspace,
    build_csr_cu_seqlens_and_position_ids,
    pack_bfd_linear_scan,
    pack_bfd_segment_tree,
    pack_ff_linear_scan,
    pack_ff_segment_tree,
    pack_ffd_linear_scan,
    pack_ffd_segment_tree,
)
from labfill.fill_gpu import (
    AsyncPinnedPackPrefetcher,
    PreparedBatch,
    ProtocolTransformer,
    build_batches_from_items,
    generate_protocol_sequences,
    pack_lengths_obfd,
    pack_sequence_pairs,
    pack_sequences_ffd,
    pack_sequences_obfd,
    packed_sequence_ce_loss,
)
from labfill.protocol import (
    ERR_CONTAMINATED,
    ERR_OK,
    MAX_CONTAINER_VOL_TENTHS_UL,
    OP_DROP_TIP,
    OP_NOOP,
    OP_PICK_TIP,
    OP_TRANSFER,
    PIP_P20,
    PIP_P1000,
    LabStateBatch,
    ProtocolBatch,
    make_random_protocols,
    ul,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_bfd_segment_tree_exact_parity_across_distributions_and_large_cap() -> None:
    rng = np.random.default_rng(1201)

    for bin_cap, lens in (
        (512, np.clip(np.round(rng.lognormal(4.1, 0.9, size=400)).astype(int), 1, 512).tolist()),
        (127, rng.integers(1, 128, size=250).tolist()),
        (512, [64] * 120 + [128] * 45 + [17] * 90),  # heavy equal-length batch-folding regime
        (1, [1] * 25),
        (500_000, rng.integers(100, 400_000, size=300).tolist()),  # > 262,144 hierarchical block tree
    ):
        csr = pack_bfd_segment_tree(lens, bin_cap=bin_cap)
        ref = pack_bfd_linear_scan(lens, bin_cap=bin_cap)
        obfd = pack_lengths_obfd(lens, bin_cap=bin_cap)
        assert csr.to_bins_slices() == ref
        assert obfd == ref
        assert csr.total_tokens == sum(lens)
        assert int(csr.cu_seqlens[-1]) == sum(lens)
        assert csr.position_ids.dtype == np.int32
        assert csr.cu_seqlens.dtype == np.int32

        # Verify reset position_ids 0..len-1 at every packed slice boundary
        expected_pos = np.concatenate([np.arange(ln, dtype=np.int32) for b in ref for (_, _, ln) in b])
        assert np.array_equal(csr.position_ids, expected_pos)

    # Custom non-monotone `ordered_indices` still performs exact Best-Fit without corrupting order
    custom_lens = [100, 250, 150, 260, 90, 160]
    non_monotone_order = [0, 1, 2, 3, 4, 5]
    csr_custom = pack_bfd_segment_tree(custom_lens, bin_cap=400, ordered_indices=non_monotone_order)
    assert csr_custom.total_tokens == sum(custom_lens)
    assert sorted(csr_custom.seq_order.tolist()) == list(range(len(custom_lens)))


def test_ffd_and_ff_segment_tree_exact_parity_with_linear_scans() -> None:
    rng = np.random.default_rng(1202)
    for bin_cap in (256, 512, 1024):
        lens = np.clip(np.round(rng.lognormal(4.0, 0.85, size=350)).astype(int), 4, bin_cap).tolist()
        # Inject equal-length plateaus to exercise batch-run folding in FFD
        lens.extend([48] * 60 + [32] * 50)

        csr_ffd = pack_ffd_segment_tree(lens, bin_cap=bin_cap)
        ref_ffd = pack_ffd_linear_scan(lens, bin_cap=bin_cap)
        assert csr_ffd.to_bins_slices() == ref_ffd
        assert csr_ffd.total_tokens == sum(lens)

        csr_ff = pack_ff_segment_tree(lens, bin_cap=bin_cap)
        ref_ff = pack_ff_linear_scan(lens, bin_cap=bin_cap)
        assert csr_ff.to_bins_slices() == ref_ff
        assert csr_ff.total_tokens == sum(lens)
        assert csr_ffd.num_bins <= csr_ff.num_bins

    # End-to-end PreparedBatch wrappers (`pack_sequences_ffd`, `pack_sequences_obfd`, `pack_sequence_pairs`)
    items = generate_protocol_sequences(num_sequences=64, min_len=8, max_len=256, seed=9)
    pairs = [
        (torch.tensor(it.tokens, dtype=torch.int64), torch.tensor(it.labels, dtype=torch.int64))
        for it in items
    ]
    for mode in ("dense", "packed_varlen"):
        b_ff = pack_sequence_pairs(pairs, pack_len=256, rows_per_batch=2, attn_mode=mode)
        b_ffd = pack_sequences_ffd(pairs, pack_len=256, rows_per_batch=2, attn_mode=mode)
        b_bfd = pack_sequences_obfd(pairs, pack_len=256, rows_per_batch=2, attn_mode=mode)
        total = sum(len(it.tokens) for it in items)
        assert sum(b.real_tokens for b in b_ff) == total
        assert sum(b.real_tokens for b in b_ffd) == total
        assert sum(b.real_tokens for b in b_bfd) == total

    assert len(build_batches_from_items(items, "packed_ffd", pack_len=256, pack_rows_per_batch=2)) >= 1
    assert len(build_batches_from_items(items, "packed_ffd_varlen", pack_len=256, pack_rows_per_batch=2)) >= 1

    # Empty & validation guards
    empty_csr = pack_bfd_segment_tree([], bin_cap=512)
    assert empty_csr.num_bins == 0 and empty_csr.cu_seqlens.tolist() == [0]
    assert pack_ffd_segment_tree([], bin_cap=512).num_bins == 0
    assert pack_ff_segment_tree([], bin_cap=512).num_bins == 0
    with pytest.raises(ValueError, match="bin_cap"):
        pack_bfd_segment_tree([10], bin_cap=0)
    with pytest.raises(ValueError, match="outside"):
        pack_ffd_segment_tree([10, 600], bin_cap=512)
    with pytest.raises(ValueError, match="length must be >= 1"):
        build_csr_cu_seqlens_and_position_ids([10, 0, 5])


def test_csr_workspace_zero_realloc_20k_waste_and_speedup() -> None:
    rng = np.random.default_rng(2026)
    lens_20k = np.clip(np.round(rng.lognormal(4.2, 0.85, size=20_000)).astype(np.int32), 8, 512)
    ws = CSRPackWorkspace(initial_sequences=20_000, initial_tokens=int(lens_20k.sum()) + 1024)
    assert ws.reallocations == 0

    for _ in range(3):
        csr_20k = pack_bfd_segment_tree(lens_20k, bin_cap=512, workspace=ws)
    assert ws.reallocations == 0
    assert csr_20k.pad_waste_pct < 0.3, f"Expected < 0.3% pad waste, got {csr_20k.pad_waste_pct:.4f}%"
    assert csr_20k.total_tokens == int(lens_20k.sum())

    torch_views = csr_20k.to_torch("cpu")
    assert torch_views["cu_seqlens"].dtype == torch.int32
    assert torch_views["position_ids"].dtype == torch.int32

    # Speedup sanity check on 10,000 sequences vs O(N * B) linear BFD scan
    lens_10k = lens_20k[:10_000]
    lens_10k_list = lens_10k.tolist()
    t0 = time.perf_counter()
    ref_10k = pack_bfd_linear_scan(lens_10k_list, bin_cap=512)
    t_before = time.perf_counter() - t0

    t1 = time.perf_counter()
    csr_10k = pack_bfd_segment_tree(lens_10k, bin_cap=512, workspace=ws)
    t_after = max(time.perf_counter() - t1, 1e-9)

    assert csr_10k.num_bins == len(ref_10k)
    assert (t_before / t_after) >= 15.0, f"Expected >= 15x speedup on 10k, got {t_before / t_after:.2f}x"


def test_async_pinned_pack_prefetcher_parity_and_double_buffered_stream_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="num_buffers"):
        AsyncPinnedPackPrefetcher([], num_buffers=1)

    # Empty loader terminates cleanly
    empty_pf = AsyncPinnedPackPrefetcher([], device="cpu", num_buffers=2)
    assert list(empty_pf) == []
    assert empty_pf.batches_yielded == 0

    # Dict / tuple / raw Tensor support on CPU fallback
    misc_pf = AsyncPinnedPackPrefetcher(
        [{"a": torch.tensor([1, 2])}, (torch.tensor([3]), "meta"), torch.tensor([4, 5])],
        device="cpu",
        num_buffers=2,
    )
    misc_out = list(misc_pf)
    assert len(misc_out) == 3
    assert misc_pf.slot_history == [0, 1, 0]

    # Exact multi-step training loss & gradient parity on ProtocolTransformer
    items = generate_protocol_sequences(num_sequences=48, min_len=8, max_len=128, seed=5)
    batches = build_batches_from_items(items, "packed_obfd_varlen", pack_len=128, pack_rows_per_batch=2)

    torch.manual_seed(77)
    m_sync = ProtocolTransformer(max_seq_len=128, d_model=64, n_heads=4, n_layers=2, d_ff=128)
    opt_sync = torch.optim.AdamW(m_sync.parameters(), lr=1e-3)
    losses_sync: list[float] = []
    for b in batches:
        opt_sync.zero_grad(set_to_none=True)
        logits = m_sync(
            b.input_ids, b.position_ids, cu_seqlens=b.cu_seqlens, mode="packed_varlen", max_seqlen=b.max_seqlen
        )
        loss = packed_sequence_ce_loss(logits, b.labels, cu_seqlens=b.cu_seqlens)
        loss.backward()
        opt_sync.step()
        losses_sync.append(float(loss.detach().item()))

    torch.manual_seed(77)
    m_pref = ProtocolTransformer(max_seq_len=128, d_model=64, n_heads=4, n_layers=2, d_ff=128)
    opt_pref = torch.optim.AdamW(m_pref.parameters(), lr=1e-3)
    pf = AsyncPinnedPackPrefetcher(batches, device="cpu", num_buffers=2)
    losses_pref: list[float] = []
    for b in pf:
        opt_pref.zero_grad(set_to_none=True)
        logits = m_pref(
            b.input_ids, b.position_ids, cu_seqlens=b.cu_seqlens, mode="packed_varlen", max_seqlen=b.max_seqlen
        )
        loss = packed_sequence_ce_loss(logits, b.labels, cu_seqlens=b.cu_seqlens)
        loss.backward()
        opt_pref.step()
        losses_pref.append(float(loss.detach().item()))

    assert pf.batches_yielded == len(batches)
    assert pf.slot_history == [idx % 2 for idx in range(len(batches))]
    assert np.allclose(losses_sync, losses_pref, atol=1e-6)
    for p1, p2 in zip(m_sync.parameters(), m_pref.parameters(), strict=True):
        assert torch.allclose(p1, p2, atol=1e-6)

    # Simulated CUDA async stream + event + double-buffer reuse test on CPU-only hosts
    events_log: list[str] = []

    class _MockEvent:
        def __init__(self, idx: int) -> None:
            self.idx = idx

        def record(self, _stream: Any) -> None:
            events_log.append(f"record_slot_{self.idx}")

        def synchronize(self) -> None:
            events_log.append(f"sync_slot_{self.idx}")

    class _MockComputeStream:
        def wait_event(self, ev: _MockEvent) -> None:
            events_log.append(f"compute_wait_slot_{ev.idx}")

    mock_copy_stream = object()
    mock_compute_stream = _MockComputeStream()

    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: mock_compute_stream)

    pf_sim = AsyncPinnedPackPrefetcher(batches[:4], device="cpu", num_buffers=2, copy_stream=mock_copy_stream)
    pf_sim.device = torch.device("meta")  # distinct from CPU so H2D staging + non_blocking transfer executes!
    pf_sim.is_cuda_async = True
    for s_i, slot in enumerate(pf_sim._slots):
        slot.h2d_done_event = _MockEvent(s_i)
        slot.is_cuda_async = False  # keep host buffer unpinned on non-CUDA builds

    yielded_sim: list[PreparedBatch] = list(pf_sim)
    assert len(yielded_sim) == 4
    assert all(b.input_ids.device.type == "meta" for b in yielded_sim)
    assert all(b.cu_seqlens is not None and b.cu_seqlens.dtype == torch.int32 for b in yielded_sim)
    assert pf_sim.slot_history == [0, 1, 0, 1]
    assert pf_sim.pinned_slot_reuses > 0
    assert pf_sim.h2d_bytes_transferred > 0
    assert "record_slot_0" in events_log
    assert "compute_wait_slot_0" in events_log
    assert "sync_slot_0" in events_log  # slot 0 synchronized before batch 2 overwrote it!


def test_csr_protocol_checker_exact_parity_across_corrupt_noop_and_10l_reservoirs() -> None:
    # 1. Skewed + random corrupted + interior NOOP/pad_mask protocols
    for seed, err_prob in ((11, 0.0), (22, 0.5), (33, 0.9)):
        st, pr = make_random_protocols(
            batch_size=1200, max_steps=32, num_containers=8, error_prob=err_prob, seed=seed, device="cpu"
        )
        assert pr.pad_mask is not None
        # Inject interior OP_NOOPs and jagged tail padding
        pr.op[::5, 4] = OP_NOOP
        pr.pad_mask[::3, 18:] = True

        csr = CSRProtocolBatch.from_protocol_batch(pr)
        res_py = check_protocols_python(st, pr)
        res_bat = check_protocols_batched(st, pr)
        res_dense_th = check_protocols_batched_dense_torch(st, pr)
        res_csr_np = check_protocols_csr(st, csr)
        res_csr_th = _check_protocols_csr_torch(st, csr)

        for candidate in (res_bat, res_dense_th, res_csr_np, res_csr_th):
            assert torch.equal(candidate.ok, res_py.ok)
            assert torch.equal(candidate.err_code, res_py.err_code)
            assert torch.equal(candidate.first_err_step, res_py.first_err_step)
            for fname in ("volume", "capacity", "sealed", "frozen", "reagent_mask", "has_tip", "tip_mask"):
                assert torch.equal(getattr(candidate.final_state, fname), getattr(res_py.final_state, fname)), fname

    # 2. Direct CSRProtocolBatch.from_steps_list construction parity
    step_lists = [
        [
            {"op": OP_PICK_TIP},
            {"op": OP_NOOP},
            {"op": OP_TRANSFER, "pipette": PIP_P20, "src": 0, "dst": 1, "vol": ul(10.0)},
            {"op": OP_DROP_TIP},
        ],
        [
            {"op": OP_TRANSFER, "pipette": PIP_P20, "src": 0, "dst": 1, "vol": ul(10.0)},  # missing tip at step 0
        ],
        [],  # empty protocol
    ]
    st_small = LabStateBatch(
        volume=torch.tensor([[500, 0], [500, 0], [500, 0]], dtype=torch.int64),
        capacity=torch.tensor([[1000, 1000]] * 3, dtype=torch.int64),
        sealed=torch.zeros((3, 2), dtype=torch.bool),
        frozen=torch.zeros((3, 2), dtype=torch.bool),
        reagent_mask=torch.tensor([[1, 0]] * 3, dtype=torch.int64),
    )
    pr_small = ProtocolBatch.from_steps_list(step_lists, device="cpu")
    csr_small = CSRProtocolBatch.from_steps_list(step_lists, device="cpu")
    r_py = check_protocols_python(st_small, pr_small)
    r_csr = check_protocols_csr(st_small, csr_small)
    assert torch.equal(r_csr.err_code, r_py.err_code)
    assert torch.equal(r_csr.first_err_step, r_py.first_err_step)

    # 3. 120-bit large-reservoir (> 85 mL up to 10,000 mL) back-transfer parity in CSR NumPy & Torch
    large_steps = [
        {"op": OP_PICK_TIP},
        {"op": OP_TRANSFER, "pipette": PIP_P1000, "src": 0, "dst": 1, "vol": ul(100.0)},
        {"op": OP_TRANSFER, "pipette": PIP_P1000, "src": 0, "dst": 1, "vol": ul(100.0)},
        {"op": OP_DROP_TIP},
    ]
    pairs_10l = [
        (ul(195_000.0), ul(150_000.0)),
        (MAX_CONTAINER_VOL_TENTHS_UL, MAX_CONTAINER_VOL_TENTHS_UL - ul(500.0)),
        (ul(250_000.0), 0),  # clean dispense into empty 300 mL reservoir -> ERR_OK
    ]
    st_10l = LabStateBatch(
        volume=torch.tensor([[a, b] for a, b in pairs_10l], dtype=torch.int64),
        capacity=torch.full((3, 2), MAX_CONTAINER_VOL_TENTHS_UL, dtype=torch.int64),
        sealed=torch.zeros((3, 2), dtype=torch.bool),
        frozen=torch.zeros((3, 2), dtype=torch.bool),
        reagent_mask=torch.tensor([[0b11, 0b01], [0b11, 0b01], [0b11, 0]], dtype=torch.int64),
        diluent_mask=1,
    )
    pr_10l = ProtocolBatch.from_steps_list([large_steps] * 3, device="cpu")
    csr_10l = CSRProtocolBatch.from_protocol_batch(pr_10l)
    res_10l_py = check_protocols_python(st_10l, pr_10l)
    res_10l_csr = check_protocols_csr(st_10l, csr_10l)
    res_10l_th = _check_protocols_csr_torch(st_10l, csr_10l)
    assert res_10l_csr.err_code.tolist() == [ERR_CONTAMINATED, ERR_CONTAMINATED, ERR_OK]
    assert torch.equal(res_10l_csr.err_code, res_10l_py.err_code)
    assert torch.equal(res_10l_th.err_code, res_10l_py.err_code)
    assert torch.equal(res_10l_csr.final_state.volume, res_10l_py.final_state.volume)


def test_r12_benchmark_receipt_invariants() -> None:
    receipt_path = REPO_ROOT / "benchmarks" / "results" / "r12_packer_squeeze.json"
    assert receipt_path.is_file(), "Missing benchmarks/results/r12_packer_squeeze.json"
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert data["round"] == "R12"
    assert data["repo"] == "labfill"

    bfd_by_n = {row["num_protocols"]: row for row in data["packer_squeeze"]["bfd"]}
    assert set(bfd_by_n) == {1000, 10000, 50000}
    for n in (1000, 10000, 50000):
        row = bfd_by_n[n]
        assert row["exact_bin_parity"] is True
        assert row["exact_csr_parity"] is True
        assert row["num_bins_before"] == row["num_bins_after"]
    assert bfd_by_n[10000]["pad_waste_pct"] < 0.3
    assert bfd_by_n[50000]["pad_waste_pct"] < 0.3
    assert bfd_by_n[50000]["speedup_x"] >= 15.0

    ffd_by_n = {row["num_protocols"]: row for row in data["packer_squeeze"]["ffd"]}
    assert set(ffd_by_n) == {1000, 10000, 50000}
    assert all(r["exact_bin_parity"] is True for r in ffd_by_n.values())

    chk_by_n = {row["num_protocols"]: row for row in data["checker_csr_squeeze"]}
    assert set(chk_by_n) == {1000, 10000, 50000}
    assert all(r["exact_parity"] is True for r in chk_by_n.values())
    assert data["async_pinned_prefetcher"]["exact_loss_parity"] is True
