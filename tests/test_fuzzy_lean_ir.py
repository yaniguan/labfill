"""Tests for Lean 4 FuzzyDilutionIR compounding serial-dilution bounds and .lean emitter."""

from __future__ import annotations

import os
import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from labfill import (
    FuzzyDilutionProgram,
    FuzzyDilutionStage,
    FuzzyDilutionWellSpec,
    FuzzyVal,
    build_fuzzy_serial_dilution_program,
    compile_fuzzy_dilution_ir,
    emit_labfill_lean_module,
    index_of_well,
    make_serial_dilution_plate_batch,
    protocol_batch_lane_to_fuzzy_dilution_ir,
    run_fuzzy_dilution_at_alpha,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = REPO_ROOT / "lean"
CJK_RE = re.compile(r"[\u2e80-\u2eff\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]")


def _find_lean_exe() -> str | None:
    elan_lean = Path.home() / ".elan" / "bin" / ("lean.exe" if os.name == "nt" else "lean")
    if elan_lean.is_file():
        return str(elan_lean)
    return shutil.which("lean")


def test_alpha_cut_antitone_and_compounding_serial_dilution_enclosure() -> None:
    prog = build_fuzzy_serial_dilution_program(
        name="EightCol_TwoFold_Dilution",
        row="A",
        num_cols=8,
        prefill_ul=100.0,
        transfer_ul=100.0,
        stock_conc_um=16.0,
        rel_pipette_tol=0.015,
    )
    res = compile_fuzzy_dilution_ir(prog)
    assert res.status == "necessarily_safe"
    assert res.final_state is not None

    # Verify nominal 2-fold geometric decay (8.0, 4.0, 2.0, ..., 0.0625 uM) lies inside [lo, hi]
    rel_spreads: list[float] = []
    for col_idx in range(8):
        wid = index_of_well(f"A{col_idx + 1}")
        ws = res.final_state[wid]
        conc_lo, conc_hi = ws.concentration_um_bounds()
        nominal_um = 16.0 / (2.0 ** (col_idx + 1))
        assert conc_lo <= nominal_um <= conc_hi
        rel_spreads.append((conc_hi - conc_lo) / nominal_um)

    # Compounding pipette error grows strictly across retained dilution wells A1..A7
    for idx in range(len(rel_spreads) - 2):
        assert rel_spreads[idx] < rel_spreads[idx + 1]
    assert rel_spreads[-1] > 0.15

    # Monte Carlo check of `fuzzy_dilution_step_encloses_concrete` across 100 concrete trajectories
    rng = random.Random(42)
    for alpha in (0, 500, 1000):
        abs_end, err = run_fuzzy_dilution_at_alpha(alpha, prog)
        assert err is None and abs_end is not None
        for _ in range(100):
            c_vol = {w.well_id: w.init_vol_nl for w in prog.wells}
            c_mass = {w.well_id: w.init_solute_fmol for w in prog.wells}
            for stg in prog.stages:
                v_iv = stg.vol_nl.alpha_cut(alpha)
                targets = stg.dsts if stg.kind in ("diluent_prefill", "multichannel_fill") else (stg.dst,)
                for dst in targets:
                    v_act = rng.randint(v_iv.lo, v_iv.hi) + rng.randint(-stg.pip_tol_nl, stg.pip_tol_nl)
                    s_vol = c_vol[stg.src]
                    s_mass = c_mass[stg.src]
                    moved = (s_mass * v_act) // s_vol
                    c_vol[stg.src] -= v_act
                    c_vol[dst] += v_act
                    c_mass[stg.src] -= moved
                    c_mass[dst] += moved
            for wid, ws in abs_end.items():
                assert ws.vol_nl.contains(c_vol[wid])
                assert ws.solute_fmol.contains(c_mass[wid])


def test_tail_dead_volume_drift_auto_narrows_to_core() -> None:
    prog = FuzzyDilutionProgram(
        name="Sloppy_Prefill_Tail_DeadVol_Drift",
        wells=(
            FuzzyDilutionWellSpec(96, "diluent_trough", 2_000_000, 0, 50_000, 5_000_000),
            FuzzyDilutionWellSpec(0, "A1", 0, 0, 15_000, 300_000),
            FuzzyDilutionWellSpec(1, "A2", 0, 0, 15_000, 300_000),
        ),
        stages=(
            FuzzyDilutionStage.diluent_prefill(
                96,
                (0, 1),
                FuzzyVal(82_000, 100_000, 100_000, 105_000, label="sloppy_prefill"),
                pip_tol_nl=1_000,
            ),
            FuzzyDilutionStage.serial_transfer(
                0, 1, FuzzyVal.crisp(70_000), pip_tol_nl=1_000, mix_cycles=5
            ),
        ),
    )
    res = compile_fuzzy_dilution_ir(prog)
    assert res.status == "core_safe_needs_narrowing"
    assert "dead-volume underflow" in res.diagnostic
    assert res.narrowed_program is not None
    assert res.final_state is not None
    assert res.final_state[0].vol_nl.lo >= 15_000


def test_multichannel_column_fill_and_protocol_batch_lane_bridge(tmp_path: Path) -> None:
    st_batch, pr_batch = make_serial_dilution_plate_batch(
        batch_size=2, num_rows_active=2, seed=0, device="cpu"
    )
    lifted = protocol_batch_lane_to_fuzzy_dilution_ir(
        st_batch, pr_batch, lane=0, rel_pipette_tol=0.005, plate_dead_vol_nl=2_000
    )
    verdict = compile_fuzzy_dilution_ir(lifted)
    assert verdict.status == "necessarily_safe"
    assert verdict.final_state is not None
    # Every active dilution row contains plate wells (< 96) with diluted solute > 0
    diluted_plate_wells = [
        wid for wid, ws in verdict.final_state.items() if wid < 96 and ws.solute_fmol.hi > 0
    ]
    assert len(diluted_plate_wells) >= 10

    # Also test multichannel_fill DSL emission & live Lean 4.36.0 kernel verification
    col1_wells = [index_of_well(f"{r}1") for r in "ABCDEFGH"]
    mc_prog = FuzzyDilutionProgram(
        name="EightChannel_Col1_Fill",
        wells=(
            FuzzyDilutionWellSpec(96, "reagent_trough", 5_000_000, 50_000_000, 100_000, 15_000_000),
            *(FuzzyDilutionWellSpec(w, f"well_{w}", 0, 0, 5_000, 300_000) for w in col1_wells),
        ),
        stages=(
            FuzzyDilutionStage.multichannel_fill(
                96, col1_wells, FuzzyVal.with_tol(100_000, 2_000), pip_tol_nl=1_000
            ),
        ),
    )
    lean_code = emit_labfill_lean_module(mc_prog, def_name="col1MultichannelFill")
    assert 'plate_protocol "EightChannel_Col1_Fill"' in lean_code
    assert "multichannel_fill 96 col [" in lean_code
    assert "#guard match compileFuzzyDilutionIR col1MultichannelFill with | .necessarilySafe" in lean_code

    lean_exe = _find_lean_exe()
    if lean_exe is not None:
        olean_path = tmp_path / "LabFillLean.olean"
        build_lib = subprocess.run(
            [lean_exe, str(LEAN_DIR / "LabFillLean.lean"), "-o", str(olean_path)],
            text=True,
            capture_output=True,
            check=False,
        )
        assert build_lib.returncode == 0, f"LabFillLean build failed:\n{build_lib.stderr}"
        mod_path = tmp_path / "Col1MultichannelFill.lean"
        mod_path.write_text(lean_code, encoding="utf-8")
        env = dict(os.environ)
        env["LEAN_PATH"] = str(tmp_path)
        proc = subprocess.run(
            [lean_exe, str(mod_path)],
            text=True,
            capture_output=True,
            env=env,
            check=False,
        )
        assert proc.returncode == 0, f"Emitted Lean check failed:\n{proc.stdout}\n{proc.stderr}"


def test_zero_cjk_in_fuzzy_dilution_ir_files() -> None:
    for rel in (
        "lean/LabFillLean.lean",
        "lean/README.md",
        "labfill/fuzzy_lean_ir.py",
        "docs/LEAN_FUZZY_DILUTION_IR.md",
        "tests/test_fuzzy_lean_ir.py",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert CJK_RE.search(text) is None, f"Unexpected CJK character in {rel}"


def test_insufficient_mix_cycles_rejected() -> None:
    bad_mix = FuzzyDilutionProgram(
        name="Under_Mixed_Serial_Dilution",
        wells=(
            FuzzyDilutionWellSpec(0, "A1", 200_000, 1_000_000, 10_000, 300_000),
            FuzzyDilutionWellSpec(1, "A2", 100_000, 0, 10_000, 300_000),
        ),
        stages=(
            FuzzyDilutionStage.serial_transfer(0, 1, FuzzyVal.crisp(100_000), mix_cycles=1),
        ),
    )
    res = compile_fuzzy_dilution_ir(bad_mix)
    assert res.status == "necessarily_unsafe"
    assert "mix cycles" in res.diagnostic
    with pytest.raises(ValueError, match="num_cols"):
        build_fuzzy_serial_dilution_program(num_cols=1)
