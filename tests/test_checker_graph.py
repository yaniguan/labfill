"""Static-shape checker runners (#46): exact parity with the eager dense checker and the Python reference."""

from __future__ import annotations

import pytest
import torch

from labfill.checker import (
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
