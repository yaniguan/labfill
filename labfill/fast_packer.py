"""High-throughput array-backed Segment-Tree BFD/FFD/FF packers and CSR buffer materializers.

Replaces ``O(N * B)`` linear bin scans with iterative power-of-two segment trees in ``O(N log B)``
time while constructing flat Compressed Sparse Row (CSR) ``cu_seqlens`` and reset ``position_ids``
directly in pre-allocated NumPy ``int32`` buffers (zero per-sequence ``torch.arange`` allocations).
"""

from __future__ import annotations

import bisect
import heapq
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch import Tensor

_MAX_DIRECT_CAP_TREE = 262_144
_HIER_NUM_BLOCKS = 4096


class CSRPackWorkspace:
    """Reusable pre-allocated NumPy ``int32`` scratch workspace for zero-malloc repeated packing."""

    def __init__(self, initial_sequences: int = 4096, initial_tokens: int = 524_288) -> None:
        n0 = max(int(initial_sequences), 16)
        t0 = max(int(initial_tokens), 64)
        self._item_bin = np.empty(n0, dtype=np.int32)
        self._item_off = np.empty(n0, dtype=np.int32)
        self._bin_used = np.empty(n0, dtype=np.int32)
        self._cu_seqlens = np.empty(n0 + 1, dtype=np.int32)
        self._position_ids = np.empty(t0, dtype=np.int32)
        self.reallocations: int = 0

    def ensure_sequences(self, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if n > self._item_bin.shape[0]:
            new_cap = max(n, self._item_bin.shape[0] * 2)
            self._item_bin = np.empty(new_cap, dtype=np.int32)
            self._item_off = np.empty(new_cap, dtype=np.int32)
            self._bin_used = np.empty(new_cap, dtype=np.int32)
            self._cu_seqlens = np.empty(new_cap + 1, dtype=np.int32)
            self.reallocations += 1
        elif (n + 1) > self._cu_seqlens.shape[0]:
            self._cu_seqlens = np.empty(max(n + 1, self._cu_seqlens.shape[0] * 2), dtype=np.int32)
            self.reallocations += 1
        return (
            self._item_bin[:n],
            self._item_off[:n],
            self._bin_used[:n],
            self._cu_seqlens[: n + 1],
        )

    def ensure_tokens(self, total_tokens: int) -> np.ndarray:
        if total_tokens > self._position_ids.shape[0]:
            new_cap = max(total_tokens, self._position_ids.shape[0] * 2)
            self._position_ids = np.empty(new_cap, dtype=np.int32)
            self.reallocations += 1
        return self._position_ids[:total_tokens]


@dataclass
class FastPackedCSR:
    """Flat CSR representation of non-overlapping packed protocol bins in ``int32`` buffers."""

    strategy: str
    bin_cap: int
    num_bins: int
    num_sequences: int
    total_tokens: int
    pad_tokens: int
    max_seqlen: int
    bin_used: np.ndarray        # (num_bins,) int32 tokens occupied per bin
    bin_counts: np.ndarray      # (num_bins,) int32 sequences per bin
    bin_indptr: np.ndarray      # (num_bins + 1,) int32 CSR row pointer into seq_* arrays
    seq_order: np.ndarray       # (num_sequences,) int32 original sequence indices in bin-major order
    seq_bin_ids: np.ndarray     # (num_sequences,) int32 target bin index 0..num_bins-1
    seq_offsets: np.ndarray     # (num_sequences,) int32 intra-bin start offset 0..bin_cap-1
    seq_lengths: np.ndarray     # (num_sequences,) int32 sequence length in bin-major order
    cu_seqlens: np.ndarray      # (num_sequences + 1,) int32 cumulative sequence offsets
    position_ids: np.ndarray    # (total_tokens,) int32 flat reset 0..len-1 position IDs

    @property
    def total_capacity_tokens(self) -> int:
        return self.num_bins * self.bin_cap

    @property
    def useful_token_ratio(self) -> float:
        cap = self.total_capacity_tokens
        return float(self.total_tokens) / float(cap) if cap > 0 else 0.0

    @property
    def pad_waste_ratio(self) -> float:
        cap = self.total_capacity_tokens
        return float(self.pad_tokens) / float(cap) if cap > 0 else 0.0

    @property
    def pad_waste_pct(self) -> float:
        return 100.0 * self.pad_waste_ratio

    def to_bins_slices(self) -> list[list[tuple[int, int, int]]]:
        """Materialize ``[[(orig_idx, offset, length), ...], ...]`` matching ``pack_lengths_obfd``."""
        if self.num_bins == 0:
            return []
        indptr = self.bin_indptr.tolist()
        order = self.seq_order.tolist()
        offsets = self.seq_offsets.tolist()
        lengths = self.seq_lengths.tolist()
        out: list[list[tuple[int, int, int]]] = []
        for b in range(self.num_bins):
            s0 = indptr[b]
            s1 = indptr[b + 1]
            out.append([(order[k], offsets[k], lengths[k]) for k in range(s0, s1)])
        return out

    def to_torch(
        self,
        device: str | torch.device = "cpu",
        *,
        pin_memory: bool = False,
    ) -> dict[str, Tensor]:
        """Wrap CSR ``int32`` buffers as PyTorch tensors (zero-copy on unpinned CPU)."""
        dev = torch.device(device)
        cu_t = torch.from_numpy(self.cu_seqlens)
        pos_t = torch.from_numpy(self.position_ids)
        ord_t = torch.from_numpy(self.seq_order)
        ind_t = torch.from_numpy(self.bin_indptr)
        if pin_memory and dev.type == "cpu" and torch.cuda.is_available():
            cu_t = cu_t.pin_memory()
            pos_t = pos_t.pin_memory()
            ord_t = ord_t.pin_memory()
            ind_t = ind_t.pin_memory()
        elif dev.type != "cpu":
            cu_t = cu_t.to(dev, non_blocking=pin_memory)
            pos_t = pos_t.to(dev, non_blocking=pin_memory)
            ord_t = ord_t.to(dev, non_blocking=pin_memory)
            ind_t = ind_t.to(dev, non_blocking=pin_memory)
        return {
            "cu_seqlens": cu_t,
            "position_ids": pos_t,
            "seq_order": ord_t,
            "bin_indptr": ind_t,
        }


def _coerce_lengths_i32(lengths: Sequence[int] | np.ndarray | Tensor, bin_cap: int) -> np.ndarray:
    if bin_cap < 1:
        raise ValueError(f"bin_cap must be >= 1, got {bin_cap}")
    if isinstance(lengths, Tensor):
        arr64 = lengths.detach().to("cpu", dtype=torch.int64).numpy()
    elif isinstance(lengths, np.ndarray):
        arr64 = np.asarray(lengths, dtype=np.int64)
    else:
        if len(lengths) == 0:
            return np.empty(0, dtype=np.int32)
        arr64 = np.asarray(lengths, dtype=np.int64)

    if arr64.ndim != 1:
        raise ValueError(f"lengths must be 1D, got shape {arr64.shape}")
    if arr64.size == 0:
        return np.empty(0, dtype=np.int32)

    min_v = int(arr64.min())
    max_v = int(arr64.max())
    if min_v <= 0 or max_v > bin_cap:
        bad = np.flatnonzero((arr64 <= 0) | (arr64 > bin_cap))
        bad_idx = int(bad[0])
        raise ValueError(f"Sequence {bad_idx} length {int(arr64[bad_idx])} outside [1, {bin_cap}]")
    return arr64.astype(np.int32, copy=False)


def _empty_csr(strategy: str, bin_cap: int) -> FastPackedCSR:
    z0 = np.empty(0, dtype=np.int32)
    z1 = np.zeros(1, dtype=np.int32)
    return FastPackedCSR(
        strategy=strategy,
        bin_cap=bin_cap,
        num_bins=0,
        num_sequences=0,
        total_tokens=0,
        pad_tokens=0,
        max_seqlen=0,
        bin_used=z0,
        bin_counts=z0,
        bin_indptr=z1,
        seq_order=z0,
        seq_bin_ids=z0,
        seq_offsets=z0,
        seq_lengths=z0,
        cu_seqlens=z1.copy(),
        position_ids=z0,
    )


def build_csr_cu_seqlens_and_position_ids(
    lengths: Sequence[int] | np.ndarray | Tensor,
    *,
    out_cu_seqlens: np.ndarray | None = None,
    out_position_ids: np.ndarray | None = None,
    build_position_ids: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Construct ``(cu_seqlens_i32, position_ids_i32, max_seqlen)`` in vectorized NumPy ``int32``.

    Uses boundary-reset step deltas (``pos[cu_seqlens[1:-1]] = 1 - lengths[:-1]`` followed by an
    in-place ``np.cumsum``) so ``position_ids`` resets to ``0..len_k - 1`` at every sequence
    boundary without allocating per-sequence ``arange`` buffers or temporary ``repeat`` arrays.
    """
    lens_i32 = (
        lengths
        if (isinstance(lengths, np.ndarray) and lengths.dtype == np.int32 and lengths.ndim == 1)
        else np.asarray(lengths, dtype=np.int32)
    )
    n = int(lens_i32.shape[0])
    if n == 0:
        cu = out_cu_seqlens[:1] if out_cu_seqlens is not None else np.zeros(1, dtype=np.int32)
        cu[0] = 0
        pos = out_position_ids[:0] if out_position_ids is not None else np.empty(0, dtype=np.int32)
        return cu, pos, 0

    if int(lens_i32.min()) <= 0:
        bad_i = int(np.flatnonzero(lens_i32 <= 0)[0])
        raise ValueError(f"Sequence {bad_i} length must be >= 1, got {int(lens_i32[bad_i])}")

    if out_cu_seqlens is not None:
        if out_cu_seqlens.dtype != np.int32 or out_cu_seqlens.shape[0] < n + 1:
            raise ValueError(f"out_cu_seqlens must be int32 with length >= {n + 1}")
        cu = out_cu_seqlens[: n + 1]
    else:
        cu = np.empty(n + 1, dtype=np.int32)

    cu[0] = 0
    np.cumsum(lens_i32, dtype=np.int32, out=cu[1:])
    total_tokens = int(cu[-1])
    max_seqlen = int(lens_i32.max())

    if not build_position_ids:
        empty_pos = out_position_ids[:0] if out_position_ids is not None else np.empty(0, dtype=np.int32)
        return cu, empty_pos, max_seqlen

    if out_position_ids is not None:
        if out_position_ids.dtype != np.int32 or out_position_ids.shape[0] < total_tokens:
            raise ValueError(f"out_position_ids must be int32 with length >= {total_tokens}")
        pos = out_position_ids[:total_tokens]
    else:
        pos = np.empty(total_tokens, dtype=np.int32)

    if total_tokens > 0:
        pos.fill(1)
        pos[0] = 0
        if n > 1:
            pos[cu[1:-1]] = 1 - lens_i32[:-1]
        np.cumsum(pos, dtype=np.int32, out=pos)

    return cu, pos, max_seqlen


def _finalize_packed_csr(
    *,
    strategy: str,
    bin_cap: int,
    num_bins: int,
    order: np.ndarray,
    work_lens: np.ndarray,
    item_bin: np.ndarray,
    item_off: np.ndarray,
    bin_used: np.ndarray,
    cu_buf: np.ndarray | None,
    build_position_ids: bool,
    workspace: CSRPackWorkspace | None,
) -> FastPackedCSR:
    n = int(work_lens.shape[0])
    bin_perm = np.argsort(item_bin, kind="stable")
    seq_order = order[bin_perm]
    seq_bin_ids = item_bin[bin_perm]
    seq_offsets = item_off[bin_perm]
    seq_lengths = work_lens[bin_perm]

    bin_counts = np.bincount(item_bin, minlength=num_bins).astype(np.int32, copy=False)
    bin_indptr = np.empty(num_bins + 1, dtype=np.int32)
    bin_indptr[0] = 0
    np.cumsum(bin_counts, dtype=np.int32, out=bin_indptr[1:])

    cu_seqlens = cu_buf if cu_buf is not None else np.empty(n + 1, dtype=np.int32)
    cu_seqlens[0] = 0
    np.cumsum(seq_lengths, dtype=np.int32, out=cu_seqlens[1:])
    total_tokens = int(cu_seqlens[-1])
    max_seqlen = int(seq_lengths.max()) if n > 0 else 0

    if build_position_ids:
        pos_buf = workspace.ensure_tokens(total_tokens) if workspace is not None else None
        _, position_ids, _ = build_csr_cu_seqlens_and_position_ids(
            seq_lengths,
            out_cu_seqlens=cu_seqlens,
            out_position_ids=pos_buf,
            build_position_ids=True,
        )
    else:
        position_ids = np.empty(0, dtype=np.int32)

    used_out = bin_used[:num_bins].copy() if workspace is not None else bin_used[:num_bins]
    pad_tokens = num_bins * bin_cap - total_tokens

    return FastPackedCSR(
        strategy=strategy,
        bin_cap=bin_cap,
        num_bins=num_bins,
        num_sequences=n,
        total_tokens=total_tokens,
        pad_tokens=pad_tokens,
        max_seqlen=max_seqlen,
        bin_used=used_out,
        bin_counts=bin_counts,
        bin_indptr=bin_indptr,
        seq_order=seq_order,
        seq_bin_ids=seq_bin_ids,
        seq_offsets=seq_offsets,
        seq_lengths=seq_lengths,
        cu_seqlens=cu_seqlens,
        position_ids=position_ids,
    )


def _pack_bfd_hierarchical_large_cap(
    order: np.ndarray,
    work_lens: np.ndarray,
    bin_cap: int,
    item_bin: np.ndarray,
    item_off: np.ndarray,
    bin_used: np.ndarray,
) -> int:
    """Two-level 4096-block segment tree for huge ``bin_cap > 262,144`` with exact BFD parity."""
    block_w = (bin_cap + _HIER_NUM_BLOCKS - 1) // _HIER_NUM_BLOCKS
    size = _HIER_NUM_BLOCKS
    tree = [0] * (2 * size)
    block_keys: list[list[int]] = [[] for _ in range(size)]
    block_heaps: list[dict[int, list[int]]] = [{} for _ in range(size)]

    def _update_block(blk: int, new_max: int) -> None:
        p = size + blk
        tree[p] = new_max
        p >>= 1
        while p >= 1:
            lv = tree[p << 1]
            rv = tree[(p << 1) | 1]
            nv = lv if lv >= rv else rv
            if tree[p] == nv:
                break
            tree[p] = nv
            p >>= 1

    def _insert_bin(rem: int, b_idx: int) -> None:
        blk = (rem - 1) // block_w
        heaps = block_heaps[blk]
        h = heaps.get(rem)
        if h is None:
            heaps[rem] = [b_idx]
            keys = block_keys[blk]
            bisect.insort(keys, rem)
            if keys[-1] == rem:
                _update_block(blk, rem)
        else:
            heapq.heappush(h, b_idx)

    num_bins = 0
    for i, ln in enumerate(work_lens.tolist()):
        if tree[1] < ln:
            b_idx = num_bins
            num_bins += 1
            item_bin[i] = b_idx
            item_off[i] = 0
            bin_used[b_idx] = ln
            rem_after = bin_cap - ln
            if rem_after > 0:
                _insert_bin(rem_after, b_idx)
        else:
            node = 1
            while node < size:
                left = node << 1
                node = left if tree[left] >= ln else (left | 1)
            blk = node - size
            keys = block_keys[blk]
            k_pos = bisect.bisect_left(keys, ln)
            best_rem = keys[k_pos]
            heaps = block_heaps[blk]
            h = heaps[best_rem]
            if len(h) == 1:
                b_idx = h.pop()
                del heaps[best_rem]
                was_max = k_pos == len(keys) - 1
                keys.pop(k_pos)
                if was_max:
                    _update_block(blk, keys[-1] if keys else 0)
            else:
                b_idx = heapq.heappop(h)

            off = bin_cap - best_rem
            item_bin[i] = b_idx
            item_off[i] = off
            bin_used[b_idx] = off + ln
            rem_after = best_rem - ln
            if rem_after > 0:
                _insert_bin(rem_after, b_idx)

    return num_bins


def pack_bfd_segment_tree(
    lengths: Sequence[int] | np.ndarray | Tensor,
    bin_cap: int = 512,
    *,
    ordered_indices: Sequence[int] | np.ndarray | None = None,
    build_position_ids: bool = True,
    workspace: CSRPackWorkspace | None = None,
) -> FastPackedCSR:
    """Iterative power-of-two Segment-Tree Best-Fit-Decreasing (``BFD``) packer in ``O(N log B)``.

    Guarantees 100.0% bit-exact bin count, slice offsets, and bin creation tie-breaking parity
    with ``O(N * B)`` linear Best-Fit-Decreasing scans while constructing ``cu_seqlens`` and
    reset ``position_ids`` directly in pre-allocated ``int32`` NumPy buffers.
    """
    lens_i32 = _coerce_lengths_i32(lengths, bin_cap)
    n = int(lens_i32.shape[0])
    if n == 0:
        return _empty_csr("bfd", bin_cap)

    if ordered_indices is not None:
        order = np.asarray(ordered_indices, dtype=np.int32)
        if order.shape != (n,):
            raise ValueError(f"ordered_indices shape {order.shape} != expected ({n},)")
        work_lens = lens_i32[order]
        is_non_increasing = bool(n <= 1 or np.all(work_lens[:-1] >= work_lens[1:]))
    else:
        order = np.argsort(-lens_i32, kind="stable").astype(np.int32, copy=False)
        work_lens = lens_i32[order]
        is_non_increasing = True

    if workspace is not None:
        item_bin, item_off, bin_used, cu_buf = workspace.ensure_sequences(n)
    else:
        item_bin = np.empty(n, dtype=np.int32)
        item_off = np.empty(n, dtype=np.int32)
        bin_used = np.empty(n, dtype=np.int32)
        cu_buf = np.empty(n + 1, dtype=np.int32)

    if bin_cap > _MAX_DIRECT_CAP_TREE:
        num_bins = _pack_bfd_hierarchical_large_cap(
            order, work_lens, bin_cap, item_bin, item_off, bin_used
        )
        return _finalize_packed_csr(
            strategy="bfd",
            bin_cap=bin_cap,
            num_bins=num_bins,
            order=order,
            work_lens=work_lens,
            item_bin=item_bin,
            item_off=item_off,
            bin_used=bin_used,
            cu_buf=cu_buf,
            build_position_ids=build_position_ids,
            workspace=workspace,
        )

    size = 1
    while size <= bin_cap:
        size <<= 1
    tree = [0] * (2 * size)
    bins_by_rem: list[list[int]] = [[] for _ in range(bin_cap + 1)]
    lens_list = work_lens.tolist()
    num_bins = 0
    i = 0

    if is_non_increasing:
        half = bin_cap >> 1
        n_large = int(np.searchsorted(-work_lens, -half, side="left"))
        if n_large > 0:
            item_bin[:n_large] = np.arange(n_large, dtype=np.int32)
            item_off[:n_large] = 0
            bin_used[:n_large] = work_lens[:n_large]
            num_bins = n_large
            rem_large = (bin_cap - work_lens[:n_large]).tolist()
            for b_idx, rem in enumerate(rem_large):
                if rem > 0:
                    h = bins_by_rem[rem]
                    if not h:
                        p = size + rem
                        tree[p] = rem
                        p >>= 1
                        while p >= 1 and tree[p] < rem:
                            tree[p] = rem
                            p >>= 1
                    h.append(b_idx)
            i = n_large

    while i < n:
        ln = lens_list[i]
        if tree[1] >= ln:
            node = 1
            while node < size:
                left = node << 1
                node = left if tree[left] >= ln else (left | 1)
            best_rem = node - size
            heap = bins_by_rem[best_rem]
            if len(heap) == 1:
                b_idx = heap.pop()
                p = node
                tree[p] = 0
                p >>= 1
                while p >= 1:
                    lv = tree[p << 1]
                    rv = tree[(p << 1) | 1]
                    nv = lv if lv >= rv else rv
                    if tree[p] == nv:
                        break
                    tree[p] = nv
                    p >>= 1
            else:
                b_idx = heapq.heappop(heap)

            off = bin_cap - best_rem
            item_bin[i] = b_idx
            item_off[i] = off
            bin_used[b_idx] = off + ln
            rem_after = best_rem - ln
            if rem_after > 0:
                ha = bins_by_rem[rem_after]
                if not ha:
                    ha.append(b_idx)
                    p = size + rem_after
                    tree[p] = rem_after
                    p >>= 1
                    while p >= 1 and tree[p] < rem_after:
                        tree[p] = rem_after
                        p >>= 1
                else:
                    heapq.heappush(ha, b_idx)
            i += 1
        elif is_non_increasing:
            # No open bin fits `ln`: batch-fold the entire contiguous run of equal-length `ln` items
            j = i + 1
            while j < n and lens_list[j] == ln:
                j += 1
            m = j - i
            q = bin_cap // ln
            full_bins = m // q
            rem_items = m - full_bins * q
            if full_bins > 0:
                span = full_bins * q
                item_bin[i : i + span] = np.repeat(
                    np.arange(num_bins, num_bins + full_bins, dtype=np.int32), q
                )
                item_off[i : i + span] = np.tile(np.arange(q, dtype=np.int32) * ln, full_bins)
                bin_used[num_bins : num_bins + full_bins] = q * ln
                rem_full = bin_cap - q * ln
                if rem_full > 0:
                    hf = bins_by_rem[rem_full]
                    was_empty = not hf
                    hf.extend(range(num_bins, num_bins + full_bins))
                    if was_empty:
                        p = size + rem_full
                        tree[p] = rem_full
                        p >>= 1
                        while p >= 1 and tree[p] < rem_full:
                            tree[p] = rem_full
                            p >>= 1
                num_bins += full_bins
                i += span
            if rem_items > 0:
                b_idx = num_bins
                num_bins += 1
                item_bin[i : i + rem_items] = b_idx
                item_off[i : i + rem_items] = np.arange(rem_items, dtype=np.int32) * ln
                bin_used[b_idx] = rem_items * ln
                rem_part = bin_cap - rem_items * ln
                if rem_part > 0:
                    hp = bins_by_rem[rem_part]
                    was_empty = not hp
                    hp.append(b_idx)
                    if was_empty:
                        p = size + rem_part
                        tree[p] = rem_part
                        p >>= 1
                        while p >= 1 and tree[p] < rem_part:
                            tree[p] = rem_part
                            p >>= 1
                i += rem_items
        else:
            b_idx = num_bins
            num_bins += 1
            item_bin[i] = b_idx
            item_off[i] = 0
            bin_used[b_idx] = ln
            rem_after = bin_cap - ln
            if rem_after > 0:
                hn = bins_by_rem[rem_after]
                was_empty = not hn
                hn.append(b_idx)
                if was_empty:
                    p = size + rem_after
                    tree[p] = rem_after
                    p >>= 1
                    while p >= 1 and tree[p] < rem_after:
                        tree[p] = rem_after
                        p >>= 1
            i += 1

    return _finalize_packed_csr(
        strategy="bfd",
        bin_cap=bin_cap,
        num_bins=num_bins,
        order=order,
        work_lens=work_lens,
        item_bin=item_bin,
        item_off=item_off,
        bin_used=bin_used,
        cu_buf=cu_buf,
        build_position_ids=build_position_ids,
        workspace=workspace,
    )


def _bubble_segment_range(tree: list[int], size: int, start_bin: int, end_bin_excl: int) -> None:
    """Propagate leaf updates on ``[start_bin, end_bin_excl)`` up an iterative max segment tree."""
    if start_bin >= end_bin_excl:
        return
    lo = (size + start_bin) >> 1
    hi = (size + end_bin_excl - 1) >> 1
    while lo >= 1:
        for p in range(lo, hi + 1):
            lv = tree[p << 1]
            rv = tree[(p << 1) | 1]
            tree[p] = lv if lv >= rv else rv
        lo >>= 1
        hi >>= 1


def _pack_first_fit_core(
    *,
    strategy: str,
    order: np.ndarray,
    work_lens: np.ndarray,
    bin_cap: int,
    is_non_increasing: bool,
    build_position_ids: bool,
    workspace: CSRPackWorkspace | None,
) -> FastPackedCSR:
    n = int(work_lens.shape[0])
    if workspace is not None:
        item_bin, item_off, bin_used, cu_buf = workspace.ensure_sequences(n)
    else:
        item_bin = np.empty(n, dtype=np.int32)
        item_off = np.empty(n, dtype=np.int32)
        bin_used = np.empty(n, dtype=np.int32)
        cu_buf = np.empty(n + 1, dtype=np.int32)

    # By the pairwise-fullness theorem, any First-Fit / Any-Fit run uses at most
    # min(N, floor(2 * sum(lengths) / bin_cap) + 2) bins.
    total_est = int(work_lens.sum(dtype=np.int64))
    b_upper = min(n, max(2, int((2 * total_est) // bin_cap) + 2))
    size = 1
    while size < b_upper:
        size <<= 1
    tree = [bin_cap] * (2 * size)

    lens_list = work_lens.tolist()
    num_bins = 0
    i = 0

    if is_non_increasing:
        half = bin_cap >> 1
        n_large = int(np.searchsorted(-work_lens, -half, side="left"))
        if n_large > 0:
            item_bin[:n_large] = np.arange(n_large, dtype=np.int32)
            item_off[:n_large] = 0
            bin_used[:n_large] = work_lens[:n_large]
            rem_large = (bin_cap - work_lens[:n_large]).tolist()
            for b_idx, rem in enumerate(rem_large):
                tree[size + b_idx] = rem
            _bubble_segment_range(tree, size, 0, n_large)
            num_bins = n_large
            i = n_large

    while i < n:
        ln = lens_list[i]
        node = 1
        while node < size:
            left = node << 1
            node = left if tree[left] >= ln else (left | 1)
        b_idx = node - size

        if is_non_increasing and b_idx >= num_bins:
            # No open bin 0..num_bins-1 fits `ln`: batch-fold equal-length run!
            j = i + 1
            while j < n and lens_list[j] == ln:
                j += 1
            m = j - i
            q = bin_cap // ln
            full_bins = m // q
            rem_items = m - full_bins * q
            start_b = num_bins
            if full_bins > 0:
                span = full_bins * q
                item_bin[i : i + span] = np.repeat(
                    np.arange(num_bins, num_bins + full_bins, dtype=np.int32), q
                )
                item_off[i : i + span] = np.tile(np.arange(q, dtype=np.int32) * ln, full_bins)
                bin_used[num_bins : num_bins + full_bins] = q * ln
                rem_full = bin_cap - q * ln
                for b_k in range(num_bins, num_bins + full_bins):
                    tree[size + b_k] = rem_full
                num_bins += full_bins
                i += span
            if rem_items > 0:
                b_last = num_bins
                num_bins += 1
                item_bin[i : i + rem_items] = b_last
                item_off[i : i + rem_items] = np.arange(rem_items, dtype=np.int32) * ln
                bin_used[b_last] = rem_items * ln
                tree[size + b_last] = bin_cap - rem_items * ln
                i += rem_items
            _bubble_segment_range(tree, size, start_b, num_bins)
        else:
            if b_idx >= num_bins:
                num_bins = b_idx + 1
            rem_before = tree[node]
            off = bin_cap - rem_before
            item_bin[i] = b_idx
            item_off[i] = off
            bin_used[b_idx] = off + ln
            tree[node] = rem_before - ln
            p = node >> 1
            while p >= 1:
                lv = tree[p << 1]
                rv = tree[(p << 1) | 1]
                nv = lv if lv >= rv else rv
                if tree[p] == nv:
                    break
                tree[p] = nv
                p >>= 1
            i += 1

    return _finalize_packed_csr(
        strategy=strategy,
        bin_cap=bin_cap,
        num_bins=num_bins,
        order=order,
        work_lens=work_lens,
        item_bin=item_bin,
        item_off=item_off,
        bin_used=bin_used,
        cu_buf=cu_buf,
        build_position_ids=build_position_ids,
        workspace=workspace,
    )


def pack_ffd_segment_tree(
    lengths: Sequence[int] | np.ndarray | Tensor,
    bin_cap: int = 512,
    *,
    ordered_indices: Sequence[int] | np.ndarray | None = None,
    build_position_ids: bool = True,
    workspace: CSRPackWorkspace | None = None,
) -> FastPackedCSR:
    """Iterative power-of-two Segment-Tree First-Fit-Decreasing (``FFD``) packer in ``O(N log B)``.

    Indexes the segment tree directly over open bins ``0 .. B_max - 1`` (storing max remaining
    capacity per subtree) so finding the lowest-index bin with ``remaining >= length`` takes
    exact ``log2(B_max)`` array comparisons with 100.0% parity vs ``O(N * B)`` linear FFD scan.
    """
    lens_i32 = _coerce_lengths_i32(lengths, bin_cap)
    n = int(lens_i32.shape[0])
    if n == 0:
        return _empty_csr("ffd", bin_cap)

    if ordered_indices is not None:
        order = np.asarray(ordered_indices, dtype=np.int32)
        if order.shape != (n,):
            raise ValueError(f"ordered_indices shape {order.shape} != expected ({n},)")
        work_lens = lens_i32[order]
        is_non_increasing = bool(n <= 1 or np.all(work_lens[:-1] >= work_lens[1:]))
    else:
        order = np.argsort(-lens_i32, kind="stable").astype(np.int32, copy=False)
        work_lens = lens_i32[order]
        is_non_increasing = True

    return _pack_first_fit_core(
        strategy="ffd",
        order=order,
        work_lens=work_lens,
        bin_cap=bin_cap,
        is_non_increasing=is_non_increasing,
        build_position_ids=build_position_ids,
        workspace=workspace,
    )


def pack_ff_segment_tree(
    lengths: Sequence[int] | np.ndarray | Tensor,
    bin_cap: int = 512,
    *,
    build_position_ids: bool = True,
    workspace: CSRPackWorkspace | None = None,
) -> FastPackedCSR:
    """Iterative power-of-two Segment-Tree online First-Fit (``FF``) packer in ``O(N log B)``.

    Preserves input sequence arrival order ``0 .. N - 1`` while finding the first bin with
    ``remaining >= length`` in ``O(log B)`` instead of ``O(B)`` linear scanning.
    """
    lens_i32 = _coerce_lengths_i32(lengths, bin_cap)
    n = int(lens_i32.shape[0])
    if n == 0:
        return _empty_csr("ff", bin_cap)

    order = np.arange(n, dtype=np.int32)
    return _pack_first_fit_core(
        strategy="ff",
        order=order,
        work_lens=lens_i32,
        bin_cap=bin_cap,
        is_non_increasing=False,
        build_position_ids=build_position_ids,
        workspace=workspace,
    )


# ---------------------------------------------------------------------------
# Reference O(N * B) linear-scan baselines (for differential testing & timing)
# ---------------------------------------------------------------------------


def pack_bfd_linear_scan(
    lengths: Sequence[int],
    bin_cap: int = 512,
) -> list[list[tuple[int, int, int]]]:
    """Reference ``O(N * B)`` linear-scan Best-Fit-Decreasing baseline."""
    lens_i32 = _coerce_lengths_i32(lengths, bin_cap)
    if lens_i32.size == 0:
        return []
    lens_list = lens_i32.tolist()
    order = sorted(range(len(lens_list)), key=lambda idx: (-lens_list[idx], idx))
    used: list[int] = []
    bins: list[list[tuple[int, int, int]]] = []
    for idx in order:
        ln = lens_list[idx]
        best_b = -1
        best_rem = bin_cap + 1
        for b_i, u in enumerate(used):
            rem = bin_cap - u
            if ln <= rem and (rem - ln) < best_rem:
                best_rem = rem - ln
                best_b = b_i
        if best_b < 0:
            used.append(ln)
            bins.append([(idx, 0, ln)])
        else:
            off = used[best_b]
            bins[best_b].append((idx, off, ln))
            used[best_b] = off + ln
    return bins


def pack_ffd_linear_scan(
    lengths: Sequence[int],
    bin_cap: int = 512,
) -> list[list[tuple[int, int, int]]]:
    """Reference ``O(N * B)`` linear-scan First-Fit-Decreasing baseline."""
    lens_i32 = _coerce_lengths_i32(lengths, bin_cap)
    if lens_i32.size == 0:
        return []
    lens_list = lens_i32.tolist()
    order = sorted(range(len(lens_list)), key=lambda idx: (-lens_list[idx], idx))
    used: list[int] = []
    bins: list[list[tuple[int, int, int]]] = []
    for idx in order:
        ln = lens_list[idx]
        placed = -1
        for b_i, u in enumerate(used):
            if u + ln <= bin_cap:
                placed = b_i
                break
        if placed < 0:
            used.append(ln)
            bins.append([(idx, 0, ln)])
        else:
            off = used[placed]
            bins[placed].append((idx, off, ln))
            used[placed] = off + ln
    return bins


def pack_ff_linear_scan(
    lengths: Sequence[int],
    bin_cap: int = 512,
) -> list[list[tuple[int, int, int]]]:
    """Reference ``O(N * B)`` linear-scan online First-Fit baseline."""
    lens_i32 = _coerce_lengths_i32(lengths, bin_cap)
    if lens_i32.size == 0:
        return []
    lens_list = lens_i32.tolist()
    used: list[int] = []
    bins: list[list[tuple[int, int, int]]] = []
    for idx, ln in enumerate(lens_list):
        placed = -1
        for b_i, u in enumerate(used):
            if u + ln <= bin_cap:
                placed = b_i
                break
        if placed < 0:
            used.append(ln)
            bins.append([(idx, 0, ln)])
        else:
            off = used[placed]
            bins[placed].append((idx, off, ln))
            used[placed] = off + ln
    return bins
