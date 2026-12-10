"""Length-power loss weighting between tok_norm and seq_norm (#47)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from labfill.fill_gpu import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    IGNORE_LABEL,
    length_power_token_weights,
    packed_sequence_ce_loss,
)
from labfill.protocol_packing_study import (
    ALL_STUDY_ARMS,
    LOSS_SWEEP_ARMS,
    STEP_SEP_ID,
    STUDY_ARMS,
    STUDY_VOCAB_SIZE,
    StudySequenceItem,
    arm_loss_config,
    build_arm_epoch_steps,
    build_synthetic_error_twins_suite,
    compute_dual_head_loss,
    materialize_obfd_bin_group,
    run_corpus_packing_study,
)


def _items():
    short_toks = [BOS_TOKEN_ID, 10, 11, 12, 13, 14, 15, 16, STEP_SEP_ID, EOS_TOKEN_ID]
    long_toks = [BOS_TOKEN_ID] + ([20, 21, 22, 23, 24, 25, STEP_SEP_ID] * 9) + [26, 27, 28, 29, STEP_SEP_ID, EOS_TOKEN_ID]
    mk = lambda name, toks, corpus: StudySequenceItem(  # noqa: E731
        doc_id=name,
        fingerprint="fp" + name,
        corpus=corpus,
        tokens=toks,
        lm_labels=toks[1:] + [IGNORE_LABEL],
        err_labels=[0] * len(toks),
        is_corrupted=False,
        err_class=0,
        orig_doc_tokens=len(toks),
    )
    return mk("short", short_toks, "smolinstruct"), mk("long", long_toks, "opentrons_shared_data")


def test_arm_names_and_configs():
    assert LOSS_SWEEP_ARMS == (
        "protocol_pack_alpha_0",
        "protocol_pack_alpha_0p25",
        "protocol_pack_alpha_0p5",
        "protocol_pack_alpha_0p75",
        "protocol_pack_alpha_1",
        "protocol_pack_const_norm",
    )
    assert set(STUDY_ARMS) < set(ALL_STUDY_ARMS)
    assert arm_loss_config("protocol_pack_alpha_0p5", pack_seq_len=128, target_rows_per_step=2) == ("length_power", 0.5, None)
    assert arm_loss_config("protocol_pack_const_norm", pack_seq_len=128, target_rows_per_step=2) == ("fixed_horizon", 1.0, 256.0)
    assert arm_loss_config("protocol_pack_tok_norm", pack_seq_len=128, target_rows_per_step=2)[0] == "token_mean"
    with pytest.raises(ValueError):
        arm_loss_config("protocol_pack_alpha_0p3", pack_seq_len=128, target_rows_per_step=2)


@pytest.mark.parametrize("use_vl", [True, False])
def test_endpoints_reproduce_tok_norm_and_seq_norm(use_vl):
    torch.manual_seed(3)
    short_it, long_it = _items()
    batch = materialize_obfd_bin_group([[short_it, long_it]], pack_seq_len=128, use_varlen=use_vl)
    lm = torch.randn(*batch.input_ids.shape, STUDY_VOCAB_SIZE)
    err = torch.randn(*batch.input_ids.shape, 8)
    tok, _, _ = compute_dual_head_loss(lm, err, batch, loss_reduction="token_mean")
    seq, _, _ = compute_dual_head_loss(lm, err, batch, loss_reduction="sequence_mean")
    a1, _, _ = compute_dual_head_loss(lm, err, batch, loss_reduction="length_power", length_alpha=1.0)
    a0, _, _ = compute_dual_head_loss(lm, err, batch, loss_reduction="length_power", length_alpha=0.0)
    ah, _, _ = compute_dual_head_loss(lm, err, batch, loss_reduction="length_power", length_alpha=0.5)
    assert torch.allclose(a1, tok, atol=1e-5)
    assert torch.allclose(a0, seq, atol=1e-5)
    assert not torch.allclose(ah, tok, atol=1e-4) and not torch.allclose(ah, seq, atol=1e-4)


def test_length_power_matches_manual_formula():
    torch.manual_seed(5)
    lens = [3, 12]
    labels = torch.randint(0, 50, (1, sum(lens)))
    logits = torch.randn(1, sum(lens), 50)
    cu = torch.tensor([0, 3, 15])
    ell = F.cross_entropy(logits.reshape(-1, 50), labels.reshape(-1), reduction="none")
    for a in (0.0, 0.25, 0.5, 0.75, 1.0):
        got = packed_sequence_ce_loss(logits, labels, "length_power", cu_seqlens=cu, length_alpha=a)
        w = [n ** (a - 1.0) for n in lens]
        num = w[0] * ell[:3].sum() + w[1] * ell[3:].sum()
        den = sum(n**a for n in lens)
        assert got.item() == pytest.approx((num / den).item(), rel=1e-5)


def test_weights_ignore_inactive_tokens_and_rows():
    labels = torch.tensor([[1, 2, IGNORE_LABEL, IGNORE_LABEL], [3, 4, 5, 6]])
    active = labels != IGNORE_LABEL
    w = length_power_token_weights(labels, active, 0.0)
    assert torch.allclose(w, torch.tensor([[0.5, 0.5, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25]]))
    with pytest.raises(ValueError):
        length_power_token_weights(labels, active, float("nan"))


def test_constant_normalizer_divides_by_budget():
    torch.manual_seed(7)
    short_it, long_it = _items()
    batch = materialize_obfd_bin_group([[short_it, long_it]], pack_seq_len=128, use_varlen=True)
    lm = torch.randn(*batch.input_ids.shape, STUDY_VOCAB_SIZE)
    err = torch.randn(*batch.input_ids.shape, 8)
    tok, n_lm, n_err = compute_dual_head_loss(lm, err, batch, loss_reduction="token_mean", aux_err_weight=0.0)
    const, _, _ = compute_dual_head_loss(
        lm, err, batch, loss_reduction="fixed_horizon", fixed_denom=1000.0, aux_err_weight=0.0
    )
    assert const.item() == pytest.approx(tok.item() * n_lm / 1000.0, rel=1e-5)
    with pytest.raises(ValueError):
        compute_dual_head_loss(lm, err, batch, loss_reduction="fixed_horizon", fixed_denom=None)


def test_sweep_arms_pack_like_tok_norm_and_train_on_cpu():
    suite = build_synthetic_error_twins_suite(num_templates=24, min_steps=2, max_steps=12, pack_seq_len=128)
    ref = build_arm_epoch_steps(suite.train, "protocol_pack_tok_norm", pack_seq_len=128, target_rows_per_step=2,
                                max_padded_microbatch=4, seed=0, epoch=0)
    for arm in LOSS_SWEEP_ARMS:
        st = build_arm_epoch_steps(suite.train, arm, pack_seq_len=128, target_rows_per_step=2,
                                   max_padded_microbatch=4, seed=0, epoch=0)
        assert len(st) == len(ref)
        assert sum(mb.real_tokens for s in st for mb in s) == sum(mb.real_tokens for s in ref for mb in s)
    rep = run_corpus_packing_study(
        suite, seeds=(0,), arms=("protocol_pack_tok_norm",) + LOSS_SWEEP_ARMS, epochs=1, pack_seq_len=128,
        d_model=32, n_heads=2, n_layers=1, d_ff=64, target_rows_per_step=2, max_padded_microbatch=4,
        device="cpu", verbose=False,
    )
    rows = {r["arm"]: r for r in rep["arms"]}
    assert set(rows) == {"protocol_pack_tok_norm", *LOSS_SWEEP_ARMS}
    for r in rows.values():
        assert r["iso_epoch_test_ppl"]["mean"] > 1.0
