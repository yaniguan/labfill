"""Tests for `labfill.world_model_jepa` (`CorpusPlateJEPA` & Serial-Dilution Latent CEM Planner)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest
import torch

from labfill.world_model_jepa import (
    D_CORPUS_ACTION,
    D_CORPUS_STATE,
    FIVE_CORPORA_ORDER,
    CorpusPlateJEPASpec,
    SerialDilutionIntentPlanner,
    TrainOnlyCorpusScaler,
    evaluate_five_corpora_jepa,
    fit_corpus_plate_jepa,
    load_five_corpora_trajectories,
    make_target_concentration_grids,
    verify_zero_corpus_group_overlap,
)


def test_frozen_spec_and_five_corpora_loao_zero_leakage(tmp_path: Path) -> None:
    spec = CorpusPlateJEPASpec()
    with pytest.raises(FrozenInstanceError):
        spec.d_model = 128  # type: ignore[misc]

    # Verify both live `data/open_corpora/` (if present) and CI fallback directory
    bundle_live = load_five_corpora_trajectories(max_docs_per_corpus=36)
    bundle_fb = load_five_corpora_trajectories(corpora_dir=tmp_path / "absent_ci_dir")

    for bundle in (bundle_live, bundle_fb):
        assert bundle["corpora_names"] == FIVE_CORPORA_ORDER
        assert set(bundle["corpus_ids"].tolist()) == {0, 1, 2, 3, 4}
        verify_zero_corpus_group_overlap(bundle["group_ids"].tolist(), bundle["split_ids"])

    # Artificial group overlap across train and test must raise ValueError
    gids = ["g_a", "g_b", "g_a"]
    sids = np.asarray([0, 1, 2], dtype=np.int64)
    with pytest.raises(ValueError, match="LOAO corpus group leakage"):
        verify_zero_corpus_group_overlap(gids, sids)

    # Normalizer must refuse non-train rows
    scaler = TrainOnlyCorpusScaler()
    s_dummy = np.ones((8, D_CORPUS_STATE), dtype=np.float32)
    a_dummy = np.ones((8, D_CORPUS_ACTION), dtype=np.float32)
    with pytest.raises(ValueError, match="refuses non-train"):
        scaler.fit(s_dummy, a_dummy, np.asarray([0, 0, 0, 0, 0, 0, 1, 2], dtype=np.int64))


def test_corpus_batch_metatoken_zeroed_at_inference_and_five_corpora_eval() -> None:
    bundle = load_five_corpora_trajectories(max_docs_per_corpus=20)
    spec = CorpusPlateJEPASpec(
        d_model=32,
        n_heads=4,
        n_layers=1,
        epochs=10,
        batch_size=128,
        sigreg_slices=24,
        cem_candidates=24,
    )
    model = fit_corpus_plate_jepa(bundle, spec=spec, seed=3, device="cpu")

    # Verify Corpus Batch Metatoken active during training mode vs strictly zeroed at inference
    x_sample = torch.tensor(model.scaler.transform_states(bundle["raw_states"][:12]))
    c_ot = torch.zeros(12, dtype=torch.long)
    c_ord = torch.ones(12, dtype=torch.long)
    c_smol = torch.full((12,), 4, dtype=torch.long)

    with torch.no_grad():
        z_tr_ot, _, _ = model.encoder(x_sample, c_ot, inference_zero_metatoken=False)
        z_tr_smol, _, _ = model.encoder(x_sample, c_smol, inference_zero_metatoken=False)
        assert float((z_tr_ot - z_tr_smol).abs().max().item()) > 1e-4

        z_inf_ot, _, _ = model.encoder(x_sample, c_ot, inference_zero_metatoken=True)
        z_inf_ord, _, _ = model.encoder(x_sample, c_ord, inference_zero_metatoken=True)
        z_inf_smol, _, _ = model.encoder(x_sample, c_smol, inference_zero_metatoken=True)
        torch.testing.assert_close(z_inf_ot, z_inf_ord, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(z_inf_ot, z_inf_smol, atol=1e-6, rtol=1e-6)

    report = evaluate_five_corpora_jepa(bundle, spec=spec, seed=3, device="cpu")
    assert report["zero_group_overlap"] is True
    dumb = report["arms"]["dumb_persistence"]
    jepa = report["arms"]["corpus_plate_jepa_sigreg"]

    assert jepa["erank"] > 4.0
    assert jepa["probe_global_mae"] < dumb["probe_global_mae"]
    assert jepa["probe_global_r2"] > 0.15
    assert jepa["rollout_1step_cosine"] > 0.55
    assert jepa["counterfactual_w2_active"] > 2.5 * jepa["counterfactual_w2_inert_null"]
    assert jepa["counterfactual_w2_active"] > 2.0 * jepa["counterfactual_w2_random_null"]
    assert jepa["counterfactual_snr"] > 2.5


def test_concentration_grid_intent_to_multichannel_serial_dilution_cem() -> None:
    bundle = load_five_corpora_trajectories(max_docs_per_corpus=25)
    spec = CorpusPlateJEPASpec(
        d_model=32,
        n_heads=4,
        n_layers=1,
        epochs=10,
        cem_candidates=32,
        cem_iters=3,
    )
    jepa = fit_corpus_plate_jepa(bundle, spec=spec, seed=4, device="cpu")
    planner = SerialDilutionIntentPlanner(jepa)
    planner.fit_on_rehearsed_plates(n_train_plates=96, epochs=16, seed=4, device="cpu")

    # 1. Nominal 96-well concentration-grid serial-dilution intents
    target_conc, target_vol = make_target_concentration_grids(
        batch_size=16, num_rows_active=4, stress_volume_scale=1.0, seed=9, device="cpu"
    )
    res_nom = planner.plan_concentration_grid_cem(
        target_conc, target_vol, num_rows_active=4, use_shield=True, seed=9
    )
    assert res_nom.checker_valid_rate == 1.0
    assert res_nom.volume_conserved_rate == 1.0
    assert res_nom.overflow_violation_rate == 0.0
    assert res_nom.concentration_rmse < 0.04
    assert res_nom.predicted_latent_goal_cosine > 0.80

    # 2. Boundary-stress intents (2.8x target well volume > 300 uL well capacity!)
    stress_conc, stress_vol = make_target_concentration_grids(
        batch_size=16, num_rows_active=4, stress_volume_scale=2.8, seed=12, device="cpu"
    )
    res_unshielded = planner.plan_concentration_grid_cem(
        stress_conc, stress_vol, num_rows_active=4, use_shield=False, seed=12
    )
    res_shielded = planner.plan_concentration_grid_cem(
        stress_conc, stress_vol, num_rows_active=4, use_shield=True, seed=12
    )
    # Unshielded overflows 300 uL plate capacity; shielded CEM maintains 100% checker validity & mass conservation!
    assert res_unshielded.overflow_violation_rate > 0.0
    assert res_shielded.overflow_violation_rate == 0.0
    assert res_shielded.checker_valid_rate == 1.0
    assert res_shielded.volume_conserved_rate == 1.0
