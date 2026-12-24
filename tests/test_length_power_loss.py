"""Length-power loss weighting between tok_norm and seq_norm (#47)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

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
    SplitEvalMetrics,
    StudySequenceItem,
    arm_loss_config,
    build_arm_epoch_steps,
    build_synthetic_error_twins_suite,
    compute_dual_head_loss,
    materialize_obfd_bin_group,
    run_corpus_packing_study,
    val_selection_score,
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


# --- #50: alpha=0 anchors to seq_norm, and the study CLI can select the sweep arms ---------------------

_TINY = dict(pack_seq_len=128, d_model=32, n_heads=2, n_layers=1, d_ff=64, target_rows_per_step=2,
             max_padded_microbatch=4)


def _metrics(terms, *, f1=0.5):
    tok = sum(n * c for n, c in terms) / sum(c for _, c in terms)
    seq = sum(n for n, _ in terms) / len(terms)
    return SplitEvalMetrics(
        lm_nll=tok, lm_seq_nll=seq, lm_ppl=0.0, lm_seq_ppl=0.0, next_token_acc=0.0, step_macro_f1=f1,
        binary_corrupt_f1=0.0, short_protocol_nll=None, long_protocol_nll=None, seq_nll_terms=tuple(terms),
    )


def test_length_power_val_nll_interpolates_between_seq_and_token_nll():
    v = _metrics([(1.0, 10), (3.0, 90)])
    assert v.length_power_nll(0.0) == v.lm_seq_nll == pytest.approx(2.0)
    assert v.length_power_nll(1.0) == v.lm_nll == pytest.approx(2.8)
    mid = v.length_power_nll(0.5)
    assert mid == pytest.approx((10 ** 0.5 * 1.0 + 90 ** 0.5 * 3.0) / (10 ** 0.5 + 90 ** 0.5))
    assert v.lm_seq_nll < mid < v.lm_nll


def test_alpha_0_selects_checkpoints_like_seq_norm():
    cfg = dict(pack_seq_len=128, target_rows_per_step=2)
    seq_red, seq_a, _ = arm_loss_config("protocol_pack_seq_norm", **cfg)
    a0_red, a0_a, _ = arm_loss_config("protocol_pack_alpha_0", **cfg)
    tok_red, tok_a, _ = arm_loss_config("protocol_pack_tok_norm", **cfg)
    a1_red, a1_a, _ = arm_loss_config("protocol_pack_alpha_1", **cfg)
    # Two candidate checkpoints whose ranking flips between protocol-mean and token-mean NLL
    early, late = _metrics([(1.0, 10), (3.0, 90)]), _metrics([(2.5, 10), (2.0, 90)])
    for v in (early, late):
        assert val_selection_score(v, a0_red, a0_a) == val_selection_score(v, seq_red, seq_a)
        assert val_selection_score(v, a1_red, a1_a) == val_selection_score(v, tok_red, tok_a)
    assert val_selection_score(early, seq_red, seq_a) < val_selection_score(late, seq_red, seq_a)
    assert val_selection_score(early, tok_red, tok_a) > val_selection_score(late, tok_red, tok_a)


def test_alpha_0_loss_is_bit_identical_to_sequence_mean():
    torch.manual_seed(3)
    short_it, long_it = _items()
    batch = materialize_obfd_bin_group([[short_it, long_it]], pack_seq_len=128, use_varlen=True)
    lm = torch.randn(*batch.input_ids.shape, STUDY_VOCAB_SIZE)
    err = torch.randn(*batch.input_ids.shape, 8)
    seq, _, _ = compute_dual_head_loss(lm, err, batch, loss_reduction="sequence_mean")
    a0, _, _ = compute_dual_head_loss(lm, err, batch, loss_reduction="length_power", length_alpha=0.0)
    assert torch.equal(seq, a0)
    kw = dict(seq_id=batch.seq_id, cu_seqlens=batch.cu_seqlens)
    assert torch.equal(
        packed_sequence_ce_loss(lm, batch.lm_labels, "sequence_mean", **kw),
        packed_sequence_ce_loss(lm, batch.lm_labels, "length_power", length_alpha=0.0, **kw),
    )


def test_seq_norm_and_alpha_0_give_identical_selected_epoch_metrics():
    suite = build_synthetic_error_twins_suite(num_templates=24, min_steps=2, max_steps=12, pack_seq_len=128)
    rep = run_corpus_packing_study(
        suite, seeds=(0,), arms=("protocol_pack_seq_norm", "protocol_pack_alpha_0"), epochs=3,
        device="cpu", verbose=False, **_TINY,
    )
    rows = {r["arm"]: r["per_seed"][0] for r in rep["arms"]}
    keys = [k for k in rows["protocol_pack_seq_norm"] if k.startswith("iso_epoch_")]
    assert keys
    for k in keys:
        assert rows["protocol_pack_alpha_0"][k] == rows["protocol_pack_seq_norm"][k], k


def _load_runner():
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "run_protocol_packing_vs_padding.py"
    spec = importlib.util.spec_from_file_location("run_protocol_packing_vs_padding", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_runner_parse_arms_validates_and_adds_iso_time_reference():
    runner = _load_runner()
    assert runner.parse_arms(None) == STUDY_ARMS
    assert runner.parse_arms("protocol_pack_tok_norm, protocol_pack_alpha_0p5,protocol_pack_tok_norm") == (
        "protocol_pack_tok_norm", "protocol_pack_alpha_0p5", "protocol_pack_seq_norm",
    )
    assert set(runner.parse_arms(",".join(ALL_STUDY_ARMS))) == set(ALL_STUDY_ARMS)
    with pytest.raises(ValueError, match="Unknown arm"):
        runner.parse_arms("protocol_pack_alpha_0p3")


def test_runner_cached_part_reused_only_for_matching_arms(tmp_path):
    runner = _load_runner()
    part = tmp_path / "wlp.json"
    assert runner.load_cached_part(part, STUDY_ARMS) is None
    # Legacy parts carry no `study_arms`; their arm rows are used instead
    part.write_text(json.dumps({"arms": [{"arm": a} for a in STUDY_ARMS]}), encoding="utf-8")
    assert runner.load_cached_part(part, STUDY_ARMS) is not None
    assert runner.load_cached_part(part, ("protocol_pack_tok_norm", "protocol_pack_seq_norm")) is None
    sweep = ("protocol_pack_alpha_0p5", "protocol_pack_seq_norm")
    part.write_text(json.dumps({"study_arms": list(sweep), "arms": []}), encoding="utf-8")
    assert runner.load_cached_part(part, tuple(reversed(sweep))) is not None
    assert runner.load_cached_part(part, STUDY_ARMS) is None


def _run_runner_main(runner, monkeypatch, tmp_path, *extra):
    suite = build_synthetic_error_twins_suite(num_templates=24, min_steps=2, max_steps=12, pack_seq_len=128)
    monkeypatch.setattr(runner, "load_all_study_suites", lambda *a, **k: {"synthetic_error_twins": suite})
    monkeypatch.setattr(
        "sys.argv",
        ["run", "--device", "cpu", "--threads", "1", "--corpora", "synthetic_error_twins", "--seeds", "0",
         "--pack-seq-len", "128", "--n-layers", "1", "--d-model", "32", "--n-heads", "2", "--d-ff", "64",
         "--out-json", str(tmp_path / "out.json"), "--out-md", str(tmp_path / "out.md"),
         "--part-dir", str(tmp_path / "parts"), *extra],
    )
    runner.main()
    return json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))


def test_runner_smoke_with_arms_reports_only_requested_arms(monkeypatch, tmp_path):
    runner = _load_runner()
    want = ["protocol_pack_alpha_0p5", "protocol_pack_seq_norm"]
    out = _run_runner_main(runner, monkeypatch, tmp_path, "--smoke", "--arms", "protocol_pack_alpha_0p5")
    assert out["study_config"]["arms"] == want
    assert [r["arm"] for r in out["cross_corpus_macro_summary"]] == want
    assert [r["arm"] for r in out["corpora"][0]["arms"]] == want
    md = (tmp_path / "out.md").read_text(encoding="utf-8")
    assert "protocol_pack_alpha_0p5" in md and "naive_global_pad" not in md


def test_runner_recomputes_stale_part_with_other_arms(monkeypatch, tmp_path):
    runner = _load_runner()
    parts = tmp_path / "parts"
    parts.mkdir()
    stale = {"corpus": "synthetic_error_twins", "arms": [{"arm": a} for a in STUDY_ARMS]}
    (parts / "synthetic_error_twins.json").write_text(json.dumps(stale), encoding="utf-8")
    out = _run_runner_main(runner, monkeypatch, tmp_path, "--epochs", "1", "--arms", "protocol_pack_alpha_0p25")
    assert [r["arm"] for r in out["corpora"][0]["arms"]] == ["protocol_pack_alpha_0p25", "protocol_pack_seq_norm"]
    saved = json.loads((parts / "synthetic_error_twins.json").read_text(encoding="utf-8"))
    assert saved["study_arms"] == ["protocol_pack_alpha_0p25", "protocol_pack_seq_norm"]
    # A second run with the same arms reuses the part it just wrote
    again = _run_runner_main(runner, monkeypatch, tmp_path, "--epochs", "1", "--arms", "protocol_pack_alpha_0p25")
    assert again["corpora"][0] == saved
