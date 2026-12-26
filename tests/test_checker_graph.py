"""Static-shape checker runners (#46): exact parity with the eager dense checker and the Python reference."""

from __future__ import annotations

import pytest
import torch

from labfill.checker import (
    _pipette_bounds_tensors,
    check_protocols_batched_dense_torch,
    check_protocols_python_lists,
    export_python_inputs,
)
from labfill.checker_graph import CheckerGraphPool, CheckerGraphRunner, pad_batch
from labfill.protocol import make_random_protocols


def _assert_same(a, b):
    assert torch.equal(a.ok, b.ok)
    assert torch.equal(a.err_code, b.err_code)
    assert torch.equal(a.first_err_step, b.first_err_step)
    assert torch.equal(a.final_state.volume, b.final_state.volume)
    assert torch.equal(a.final_state.reagent_mask, b.final_state.reagent_mask)


def _python_ref(st, pr):
    return check_protocols_python_lists(export_python_inputs(st, pr))


def test_pad_batch_rows_are_inert():
    st, pr = make_random_protocols(5, max_steps=24, error_prob=0.5, seed=1)
    pst, ppr = pad_batch(st, pr, 8)
    assert pst.volume.shape[0] == 8 and bool(ppr.pad_mask[5:].all())
    res = check_protocols_batched_dense_torch(pst, ppr)
    assert bool(res.ok[5:].all())
    _assert_same(
        type(res)(res.ok[:5], res.err_code[:5], res.first_err_step[:5], type(st)(
            volume=res.final_state.volume[:5], capacity=res.final_state.capacity[:5],
            sealed=res.final_state.sealed[:5], frozen=res.final_state.frozen[:5],
            reagent_mask=res.final_state.reagent_mask[:5], has_tip=res.final_state.has_tip[:5],
            tip_mask=res.final_state.tip_mask[:5], diluent_mask=st.diluent_mask)),
        check_protocols_batched_dense_torch(st, pr),
    )
    with pytest.raises(ValueError):
        pad_batch(st, pr, 3)


def test_pool_matches_eager_and_python_across_buckets():
    pool = CheckerGraphPool(buckets=(1, 64, 1024), mode="eager")
    for b, seed in ((1, 10), (17, 11), (64, 12), (300, 13), (2000, 14)):
        st, pr = make_random_protocols(b, max_steps=24, error_prob=0.5, seed=seed)
        got = pool.run(st, pr)
        _assert_same(got, check_protocols_batched_dense_torch(st, pr))
        oks, errs, steps, _ = _python_ref(st, pr)
        assert got.ok.tolist() == list(oks)
        assert got.err_code.tolist() == list(errs)
        assert got.first_err_step.tolist() == list(steps)
    assert pool.bucket_for(65) == 1024 and pool.bucket_for(5000) is None


def test_runner_rejects_wrong_bucket_and_bad_modes():
    st, pr = make_random_protocols(4, max_steps=24, error_prob=0.5, seed=2)
    r = CheckerGraphRunner(st, pr, mode="eager")
    st2, pr2 = make_random_protocols(5, max_steps=24, error_prob=0.5, seed=3)
    with pytest.raises(ValueError):
        r.run(st2, pr2)
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            CheckerGraphRunner(st, pr, mode="graph")
    with pytest.raises(ValueError):
        CheckerGraphRunner(st, pr, mode="warp")  # type: ignore[arg-type]


def test_compile_mode_with_eager_backend_matches():
    st, pr = make_random_protocols(16, max_steps=24, error_prob=0.5, seed=4)
    r = CheckerGraphRunner(st, pr, mode="compile", compile_backend="eager", warmup_iters=1)
    for seed in (5, 6):
        st2, pr2 = make_random_protocols(16, max_steps=24, error_prob=0.5, seed=seed)
        _assert_same(r.run(st2, pr2), check_protocols_batched_dense_torch(st2, pr2))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph capture needs a GPU")
def test_cuda_graph_replay_exact_parity():
    dev = torch.device("cuda")
    st, pr = make_random_protocols(64, max_steps=24, error_prob=0.5, seed=7, device=dev)
    r = CheckerGraphRunner(st, pr, mode="graph")
    for seed in (8, 9, 10):
        st2, pr2 = make_random_protocols(64, max_steps=24, error_prob=0.5, seed=seed, device=dev)
        _assert_same(r.run(st2, pr2), check_protocols_batched_dense_torch(st2, pr2))
    assert r.replays == 3


_SYNC_EVENTS = ("aten::item", "aten::_local_scalar_dense")


def _count_host_syncs(fn) -> int:
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU]) as prof:
        fn()
    return int(sum(e.count for e in prof.key_averages() if e.key in _SYNC_EVENTS))


@pytest.mark.parametrize("b", [1, 64])
def test_sync_free_dense_call_has_no_host_syncs(b):
    """The path CUDA graph capture runs must not sync; checked on CPU so CI catches regressions (#51)."""
    st, pr = make_random_protocols(b, max_steps=24, error_prob=0.5, seed=20 + b)
    check_protocols_batched_dense_torch(st, pr, sync_free=True)
    assert _count_host_syncs(lambda: check_protocols_batched_dense_torch(st, pr)) > 0
    assert _count_host_syncs(lambda: check_protocols_batched_dense_torch(st, pr, sync_free=True)) == 0
    got = check_protocols_batched_dense_torch(st, pr, sync_free=True)
    _assert_same(got, check_protocols_batched_dense_torch(st, pr))
    oks, errs, steps, _ = _python_ref(st, pr)
    assert got.ok.tolist() == list(oks)
    assert got.err_code.tolist() == list(errs)
    assert got.first_err_step.tolist() == list(steps)


def test_sync_free_does_not_mutate_input_state():
    st, pr = make_random_protocols(32, max_steps=24, error_prob=0.0, seed=31)
    before = st.clone()
    check_protocols_batched_dense_torch(st, pr, sync_free=True)
    for name in ("volume", "capacity", "sealed", "frozen", "reagent_mask", "has_tip", "tip_mask"):
        assert torch.equal(getattr(st, name), getattr(before, name))
    unchecked = st.clone(validate=False)
    assert type(unchecked) is type(st) and unchecked.volume.data_ptr() != st.volume.data_ptr()
    assert torch.equal(unchecked.volume, st.volume) and unchecked.diluent_mask == st.diluent_mask


def test_pipette_bounds_are_cached_per_device():
    # A fresh host-to-device copy inside CUDA graph capture is illegal; warmup must populate the cache
    a = _pipette_bounds_tensors(torch.device("cpu"))
    b = _pipette_bounds_tensors(torch.device("cpu"))
    assert a[0] is b[0] and a[1] is b[1]
    assert a[0].tolist() == [1, 2, 20, 200, 1000, 1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sync debug mode needs a GPU")
def test_cuda_sync_free_call_raises_no_sync_errors():
    dev = torch.device("cuda")
    st, pr = make_random_protocols(64, max_steps=24, error_prob=0.5, seed=12, device=dev)
    check_protocols_batched_dense_torch(st, pr, sync_free=True)
    torch.cuda.synchronize(dev)
    torch.cuda.set_sync_debug_mode("error")
    try:
        res = check_protocols_batched_dense_torch(st, pr, sync_free=True)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    _assert_same(res, check_protocols_batched_dense_torch(st, pr))
