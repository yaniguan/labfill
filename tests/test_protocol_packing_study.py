"""Unit tests for `labfill.protocol_packing_study` across all 6 batching/packing arms."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from labfill.fill_gpu import BOS_TOKEN_ID, EOS_TOKEN_ID, IGNORE_LABEL
from labfill.protocol_packing_study import (
    STEP_SEP_ID,
    STUDY_ARMS,
    STUDY_CORPORA,
    STUDY_VOCAB_SIZE,
    DualHeadProtocolTransformer,
    StudySequenceItem,
    build_all_open_protocols_mix_suite,
    build_arm_epoch_steps,
    build_cross_corpus_macro_summary,
    build_real_corpus_suite,
    build_synthetic_error_twins_suite,
    canonical_document_fingerprint,
    collate_naive_concat_unmasked_rows,
    collate_study_padded,
    compute_dual_head_loss,
    format_packing_study_markdown,
    load_all_study_suites,
    materialize_obfd_bin_group,
    run_corpus_packing_study,
    split_protocol_into_steps,
    tokenize_step_clause,
    verify_zero_split_overlap,
    window_steps_to_sequences,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_mock_open_records(prefix: str, n: int = 16, long_steps: int = 3) -> list[dict]:
    records = []
    for i in range(n):
        steps = [
            f"Protocol {prefix}_{i}: thaw enzyme buffer tube {i} for {(i % 5) + 2} min",
            f"pickUpTip pipette P200 aspirate {20 + i * 5} uL from A1 dispense B{(i % 6) + 1} dropTip",
        ]
        for k in range(long_steps):
            steps.append(
                f"Mix {15 + k * 5} uL in well B{(i % 6) + 1}; incubate at {30 + (i + k) % 40} degC for {45 + k * 15} sec"
            )
        records.append(
            {
                "id": f"{prefix}_{i:03d}",
                "source": f"mock-{prefix}",
                "text": "\n".join(steps),
            }
        )
    return records


def test_step_tokenization_and_step_boundary_windowing() -> None:
    clause_toks = tokenize_step_clause("Transfer 25.5 uL buffer to well A1")
    assert clause_toks[-1] == STEP_SEP_ID
    assert all(4 <= t < STUDY_VOCAB_SIZE or t == STEP_SEP_ID for t in clause_toks)

    steps = [
        "Thaw frozen PCR master mix on ice for 5 min",
        "Transfer 20 uL master mix to well A1 and mix gently",
        "Incubate sealed plate at 95 degC for 120 sec",
        "Centrifuge balanced plate at 3000 rpm for 60 sec",
    ]
    # Small pack_seq_len=36 forces multi-window splitting ONLY at step boundaries (never mid-step)
    seqs = window_steps_to_sequences(
        doc_id="proto_1",
        fingerprint="fp_1",
        corpus="wlp",
        steps=steps,
        corrupted_step_idx=2,
        err_class=6,
        orig_doc_tokens=80,
        pack_seq_len=36,
    )
    assert len(seqs) >= 2
    for sq in seqs:
        assert len(sq.tokens) <= 36
        assert sq.tokens[0] == BOS_TOKEN_ID
        assert sq.tokens[-1] == EOS_TOKEN_ID
        # Second-to-last token before EOS must be a clean step delimiter `STEP_SEP_ID`
        assert sq.tokens[-2] == STEP_SEP_ID
        assert sq.lm_labels[-1] == IGNORE_LABEL

    # Total body tokens across windows equal exact sum of individual step tokenizations
    expected_body = [t for s in steps for t in tokenize_step_clause(s)]
    actual_body = [t for sq in seqs for t in sq.tokens[1:-1]]
    assert actual_body == expected_body


def test_canonical_dedup_and_zero_split_overlap_across_pooled_mix() -> None:
    # Duplicate Opentrons command streams across v6 and v7 headers must collapse to 1 canonical fingerprint
    cmds = [
        {"commandType": "pickUpTip", "params": {"wellName": "A1", "pipetteId": "p1"}},
        {"commandType": "aspirate", "params": {"wellName": "A2", "volume": 50}},
        {"commandType": "dispense", "params": {"wellName": "B1", "volume": 50}},
        {"commandType": "dropTip", "params": {"wellName": "A1"}},
    ]
    r_v6 = {"id": "ot_v6_dup", "text": "Opentrons v6 Simple\npickUpTip()", "commands": cmds}
    r_v7 = {"id": "ot_v7_dup", "text": "Opentrons v7 Renamed Header\npickUpTip()", "commands": cmds}
    assert canonical_document_fingerprint("opentrons_shared_data", r_v6) == canonical_document_fingerprint(
        "opentrons_shared_data", r_v7
    )

    real_suites = {
        "wlp": build_real_corpus_suite("wlp", "mock", _make_mock_open_records("wlp", 16, 6), pack_seq_len=128),
        "opentrons_shared_data": build_real_corpus_suite(
            "opentrons_shared_data", "mock", _make_mock_open_records("ot", 14, 12) + [r_v6, r_v7], pack_seq_len=128
        ),
        "bioplanner": build_real_corpus_suite(
            "bioplanner", "mock", _make_mock_open_records("bp", 16, 5), pack_seq_len=128
        ),
        "ord": build_real_corpus_suite("ord", "mock", _make_mock_open_records("ord", 16, 4), pack_seq_len=128),
        "smolinstruct": build_real_corpus_suite(
            "smolinstruct", "mock", _make_mock_open_records("smol", 20, 0), pack_seq_len=128
        ),
    }
    # r_v6 and r_v7 share a body, so 14 + 2 = 15 unique docs (not 16)
    assert real_suites["opentrons_shared_data"].num_unique_docs == 15

    mix = build_all_open_protocols_mix_suite(real_suites)
    verify_zero_split_overlap(mix)
    synth = build_synthetic_error_twins_suite(num_templates=30, pack_seq_len=128)
    verify_zero_split_overlap(synth)

    # Also verify cached real `data/open_corpora` if staged locally
    cached_dir = REPO_ROOT / "data" / "open_corpora"
    if cached_dir.is_dir() and all((cached_dir / f"{c}.jsonl").is_file() for c in ("wlp", "ord", "smolinstruct")):
        live_suites = load_all_study_suites(cached_dir, pack_seq_len=1024, synthetic_templates=40)
        assert set(live_suites) == set(STUDY_CORPORA)
        for s in live_suites.values():
            verify_zero_split_overlap(s)


def test_zero_cross_protocol_leakage_vs_naive_concat_leakage() -> None:
    torch.manual_seed(7)
    model = DualHeadProtocolTransformer(
        vocab_size=STUDY_VOCAB_SIZE, max_seq_len=128, d_model=64, n_heads=4, n_layers=2, d_ff=128
    )
    model.eval()

    steps_a1 = split_protocol_into_steps("Thaw buffer A1\nTransfer 25 uL buffer to B1")
    steps_a2 = split_protocol_into_steps("Incubate sealed plate at 195 degC spin 85000 rpm THERMAL_RPM_ERR")
    steps_b = split_protocol_into_steps("Task: forward_synthesis\nProcedure: stir solution at 25 C for 10 min")

    item_a1 = window_steps_to_sequences(
        doc_id="a1", fingerprint="fpa1", corpus="wlp", steps=steps_a1, corrupted_step_idx=-1, err_class=0, orig_doc_tokens=20, pack_seq_len=128
    )[0]
    item_a2 = window_steps_to_sequences(
        doc_id="a2", fingerprint="fpa2", corpus="wlp", steps=steps_a2, corrupted_step_idx=0, err_class=6, orig_doc_tokens=20, pack_seq_len=128
    )[0]
    item_b = window_steps_to_sequences(
        doc_id="b", fingerprint="fpb", corpus="smolinstruct", steps=steps_b, corrupted_step_idx=-1, err_class=0, orig_doc_tokens=20, pack_seq_len=128
    )[0]

    len_a1 = len(item_a1.tokens)
    len_a2 = len(item_a2.tokens)
    len_b = len(item_b.tokens)

    # 1. Standalone right-padded, OBFD packed_dense, and OBFD packed_varlen MUST agree on item_b
    b_standalone = collate_study_padded([item_b], fixed_seq_len=128)
    b_dense_1 = materialize_obfd_bin_group([[item_a1, item_b]], pack_seq_len=128, use_varlen=False)
    b_dense_2 = materialize_obfd_bin_group([[item_a2, item_b]], pack_seq_len=128, use_varlen=False)
    b_varlen_1 = materialize_obfd_bin_group([[item_a1, item_b]], pack_seq_len=128, use_varlen=True)
    b_varlen_2 = materialize_obfd_bin_group([[item_a2, item_b]], pack_seq_len=128, use_varlen=True)

    with torch.no_grad():
        lm_solo, err_solo = model(b_standalone)
        lm_d1, err_d1 = model(b_dense_1)
        lm_d2, err_d2 = model(b_dense_2)
        lm_v1, err_v1 = model(b_varlen_1)
        lm_v2, err_v2 = model(b_varlen_2)

    assert torch.allclose(lm_solo[0, :len_b], lm_d1[0, len_a1 : len_a1 + len_b], atol=1e-5)
    assert torch.allclose(lm_d1[0, len_a1 : len_a1 + len_b], lm_d2[0, len_a2 : len_a2 + len_b], atol=1e-5)
    assert torch.allclose(lm_solo[0, :len_b], lm_v1[len_a1 : len_a1 + len_b], atol=1e-5)
    assert torch.allclose(lm_v1[len_a1 : len_a1 + len_b], lm_v2[len_a2 : len_a2 + len_b], atol=1e-5)
    assert torch.allclose(err_v1[len_a1 : len_a1 + len_b], err_v2[len_a2 : len_a2 + len_b], atol=1e-5)

    # 2. Explicit leakage control (`naive_concat_unmasked`): preceding protocol DOES leak into item_b!
    r_cat1 = collate_naive_concat_unmasked_rows([item_a1, item_b], pack_seq_len=128)[0]
    r_cat2 = collate_naive_concat_unmasked_rows([item_a2, item_b], pack_seq_len=128)[0]
    from labfill.protocol_packing_study import StudyPreparedBatch

    pos_row = torch.arange(128, dtype=torch.int64).unsqueeze(0)
    mb_cat1 = StudyPreparedBatch(
        mode="concat_unmasked",
        input_ids=r_cat1[0].unsqueeze(0),
        position_ids=pos_row,
        lm_labels=r_cat1[1].unsqueeze(0),
        err_labels=r_cat1[2].unsqueeze(0),
        max_seqlen=128,
        seq_lens=r_cat1[3],
        real_tokens=r_cat1[4],
        allocated_tokens=128,
        bin_capacity_tokens=128,
    )
    mb_cat2 = StudyPreparedBatch(
        mode="concat_unmasked",
        input_ids=r_cat2[0].unsqueeze(0),
        position_ids=pos_row,
        lm_labels=r_cat2[1].unsqueeze(0),
        err_labels=r_cat2[2].unsqueeze(0),
        max_seqlen=128,
        seq_lens=r_cat2[3],
        real_tokens=r_cat2[4],
        allocated_tokens=128,
        bin_capacity_tokens=128,
    )
    with torch.no_grad():
        lm_c1, _ = model(mb_cat1)
        lm_c2, _ = model(mb_cat2)
    diff = (lm_c1[0, len_a1 : len_a1 + len_b] - lm_c2[0, len_a2 : len_a2 + len_b]).abs().max().item()
    assert diff > 1e-2, f"Expected cross-protocol leakage in naive_concat_unmasked, got max diff={diff}"


def test_per_protocol_equal_weight_loss_normalization_exact_formula() -> None:
    torch.manual_seed(11)
    # Co-pack a short 10-token protocol and a long 70-token protocol (7x length skew)
    short_it = StudySequenceItem(
        doc_id="short",
        fingerprint="fps",
        corpus="smolinstruct",
        tokens=[BOS_TOKEN_ID] + [10, 11, 12, 13, 14, 15, 16, STEP_SEP_ID] + [EOS_TOKEN_ID],
        lm_labels=[10, 11, 12, 13, 14, 15, 16, STEP_SEP_ID, EOS_TOKEN_ID, IGNORE_LABEL],
        err_labels=[0] * 10,
        is_corrupted=False,
        err_class=0,
        orig_doc_tokens=10,
    )
    long_toks = [BOS_TOKEN_ID] + ([20, 21, 22, 23, 24, 25, STEP_SEP_ID] * 9) + [26, 27, 28, 29, STEP_SEP_ID, EOS_TOKEN_ID]
    n_long = len(long_toks)
    long_it = StudySequenceItem(
        doc_id="long",
        fingerprint="fpl",
        corpus="opentrons_shared_data",
        tokens=long_toks,
        lm_labels=long_toks[1:] + [IGNORE_LABEL],
        err_labels=[0] * n_long,
        is_corrupted=False,
        err_class=0,
        orig_doc_tokens=n_long,
    )

    for use_vl in (True, False):
        batch = materialize_obfd_bin_group([[short_it, long_it]], pack_seq_len=128, use_varlen=use_vl)
        lm_logits = torch.randn(*batch.input_ids.shape, STUDY_VOCAB_SIZE)
        err_logits = torch.randn(*batch.input_ids.shape, 8)
        loss_seq, _, _ = compute_dual_head_loss(
            lm_logits, err_logits, batch, loss_reduction="sequence_mean", aux_err_weight=0.5
        )
        loss_tok, _, _ = compute_dual_head_loss(
            lm_logits, err_logits, batch, loss_reduction="token_mean", aux_err_weight=0.5
        )

        # Manual formula: L = (1/2) * (mean_t_in_short(ell) + mean_t_in_long(ell))
        flat_lm = lm_logits[0, : 10 + n_long] if not use_vl else lm_logits
        flat_err = err_logits[0, : 10 + n_long] if not use_vl else err_logits
        s_lm = F.cross_entropy(flat_lm[:9], torch.tensor(short_it.lm_labels[:9]), reduction="mean")
        l_lm = F.cross_entropy(flat_lm[10 : 10 + n_long - 1], torch.tensor(long_it.lm_labels[:-1]), reduction="mean")
        s_er = F.cross_entropy(flat_err[:10], torch.zeros(10, dtype=torch.int64), reduction="mean")
        l_er = F.cross_entropy(flat_err[10 : 10 + n_long], torch.zeros(n_long, dtype=torch.int64), reduction="mean")
        expected_seq = 0.5 * (s_lm + l_lm) + 0.5 * 0.5 * (s_er + l_er)

        assert torch.allclose(loss_seq, expected_seq, atol=1e-5)
        assert not torch.allclose(loss_seq, loss_tok, atol=1e-4)


def test_all_six_arms_matched_tokens_steps_and_end_to_end_cpu_smoke() -> None:
    suite = build_synthetic_error_twins_suite(num_templates=32, min_steps=2, max_steps=16, pack_seq_len=128)
    expected_real = sum(len(it.tokens) for it in suite.train)

    step_counts = set()
    wastes: dict[str, float] = {}
    for arm in STUDY_ARMS:
        steps = build_arm_epoch_steps(
            suite.train, arm, pack_seq_len=128, target_rows_per_step=2, max_padded_microbatch=4, seed=0, epoch=0
        )
        step_counts.add(len(steps))
        real_sum = sum(mb.real_tokens for st in steps for mb in st)
        alloc_sum = sum(mb.allocated_tokens for st in steps for mb in st)
        assert real_sum == expected_real, arm
        wastes[arm] = 100.0 * (alloc_sum - real_sum) / alloc_sum

    assert len(step_counts) == 1, f"All 6 arms must share matched optimizer step count, got {step_counts}"
    assert wastes["naive_global_pad"] >= wastes["naive_dynamic_pad"] >= wastes["length_bucketed_pad"]
    assert wastes["protocol_pack_tok_norm"] == pytest.approx(0.0)
    assert wastes["protocol_pack_seq_norm"] == pytest.approx(0.0)

    c_rep = run_corpus_packing_study(
        suite,
        seeds=(0, 1),
        arms=STUDY_ARMS,
        epochs=2,
        pack_seq_len=128,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        target_rows_per_step=2,
        max_padded_microbatch=4,
        device="cpu",
        verbose=False,
    )
    assert c_rep["zero_train_val_test_overlap"] is True
    assert len(c_rep["arms"]) == 6
    for row in c_rep["arms"]:
        assert row["real_tokens_seen"] == expected_real * 2
        assert row["iso_epoch_test_ppl"]["mean"] > 1.0
        assert 0.0 <= row["iso_epoch_test_macro_f1"]["mean"] <= 1.0
        assert row["iso_time_test_ppl"]["mean"] > 1.0

    report = {
        "machine": {"gpu_name": "CPU", "python_version": "3.11", "torch_version": torch.__version__, "cuda_version": None},
        "study_config": {
            "n_layers": 2,
            "d_model": 64,
            "n_heads": 4,
            "d_ff": 128,
            "vocab_size": STUDY_VOCAB_SIZE,
            "pack_seq_len": 128,
            "epochs": 2,
            "seeds": [0, 1],
        },
        "cross_corpus_macro_summary": build_cross_corpus_macro_summary([c_rep]),
        "corpora": [c_rep],
    }
    md = format_packing_study_markdown(report)
    for arm in STUDY_ARMS:
        assert f"`{arm}`" in md
