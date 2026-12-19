"""Issue #49: ``compile_shorthand`` must check the plan against the prompt, not only itself.

Expected results (per-well final volume/concentration, series wells/order/fold, quantity
sets) are derived by the environment's deterministic parser from the prompt text; the
candidate plan never supplies them.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any, Callable

import pytest

from labfill.protocol_dag import (
    DEFAULT_DEMO_SHORTHAND,
    INTENT_UNVERIFIED,
    INTENT_VERIFIED,
    PROTOCOL_DAG_SCHEMA_VERSION,
    CallableLLMBackend,
    FormalPlateDAGVerifier,
    LLMPlateDilutionCompiler,
    PlateDAGVerificationError,
    PromptExpectedState,
    ProtocolDAG,
    ShorthandPlateDilutionBackend,
    build_plate_dilution_dag,
    extract_prompt_quantities,
)

ISSUE_PROMPT = (
    "Pre-fill A1:A6 with 50 uL PBS (except A1 gets 100 uL of 10 mM stock), "
    "then run a 2-fold 50 uL serial dilution from A1 through A6 with 3x mix at each step; "
    "discard 50 uL from A6"
)


def _honest() -> dict[str, Any]:
    return ShorthandPlateDilutionBackend().generate_plan_json(ISSUE_PROMPT)


def _three_fold() -> dict[str, Any]:
    plan = _honest()
    s = plan["series"][0]
    s.update(fold_factor=3.0, transfer_volume_nl=25_000, mix_volume_nl=25_000)
    return plan


def _truncated_a1_a3() -> dict[str, Any]:
    plan = _honest()
    plan["series"][0]["wells"] = plan["series"][0]["wells"][:3]
    plan["fills"] = [{**f, "wells": [w for w in f["wells"] if w in ("A1", "A2", "A3")]} for f in plan["fills"]]
    return plan


def _one_mM_stock() -> dict[str, Any]:
    plan = _honest()
    for f in plan["fills"]:
        if f["conc_mM"] > 0:
            f["conc_mM"] = 1.0
    plan["series"][0]["starting_conc_mM"] = 1.0
    return plan


def _no_series() -> dict[str, Any]:
    plan = _honest()
    plan["series"] = []
    return plan


def _empty_plan() -> dict[str, Any]:
    plan = _honest()
    plan["fills"] = []
    plan["series"] = []
    return plan


def _raw_dag_specs_dropped() -> dict[str, Any]:
    dag = build_plate_dilution_dag(_honest()).to_dict()
    dag["dilution_series_specs"] = []
    return dag


# The six tampered rows of the issue #49 table, with codes that must name the defect.
ISSUE_49_TAMPERED: list[tuple[str, Callable[[], dict[str, Any]], set[str]]] = [
    ("three_fold_25uL", _three_fold, {"SPEC_MISMATCH_FOLD", "SPEC_MISMATCH_WELL_CONC"}),
    ("series_truncated_A1_A3", _truncated_a1_a3, {"SPEC_MISMATCH_WELLS", "SPEC_MISMATCH_WELL_VOLUME"}),
    ("stock_1mM_not_10mM", _one_mM_stock, {"SPEC_MISMATCH_STOCK_CONC", "SPEC_UNSOURCED_QUANTITY"}),
    ("no_series", _no_series, {"SPEC_MISSING_SERIES", "SPEC_MISSING_SERIES_SPEC"}),
    ("empty_plan", _empty_plan, {"SPEC_EMPTY_PLAN", "SPEC_MISSING_QUANTITY"}),
    ("raw_dag_series_specs_dropped", _raw_dag_specs_dropped, {"SERIES_SPEC_MISSING", "SPEC_MISSING_SERIES_SPEC"}),
]


def _compiler_for(payload: dict[str, Any]) -> LLMPlateDilutionCompiler:
    return LLMPlateDilutionCompiler(backend=CallableLLMBackend(lambda _p, _f: copy.deepcopy(payload)))


def test_issue_49_lists_six_tampered_outputs() -> None:
    assert len(ISSUE_49_TAMPERED) == 6


@pytest.mark.parametrize("max_repairs", [0, 3])
@pytest.mark.parametrize(
    ("name", "payload_fn", "required_codes"),
    ISSUE_49_TAMPERED,
    ids=[t[0] for t in ISSUE_49_TAMPERED],
)
def test_tampered_backend_output_is_rejected(
    name: str,
    payload_fn: Callable[[], dict[str, Any]],
    required_codes: set[str],
    max_repairs: int,
) -> None:
    with pytest.raises(PlateDAGVerificationError) as exc_info:
        _compiler_for(payload_fn()).compile_shorthand(ISSUE_PROMPT, max_repairs=max_repairs)
    rep = exc_info.value.report
    assert rep.ok is False
    assert rep.intent_fidelity_ok is False
    codes = {v.code for v in rep.violations}
    assert required_codes <= codes, (name, sorted(codes))


def test_honest_backend_output_is_certified() -> None:
    res = _compiler_for(_honest()).compile_shorthand(ISSUE_PROMPT, max_repairs=0)
    assert res.report.ok is True
    assert res.report.intent_fidelity_ok is True
    assert res.intent_status == INTENT_VERIFIED
    assert res.certified is True
    assert res.report.final_well_conc_mM[0][:6] == pytest.approx([10.0, 5.0, 2.5, 1.25, 0.625, 0.3125])


def test_expected_state_is_derived_from_prompt_only() -> None:
    exp = PromptExpectedState.from_prompt(ISSUE_PROMPT)
    assert list(exp.final_well_volumes_nl[0][:6]) == [50_000] * 6
    assert exp.final_well_conc_mM[0][:6] == pytest.approx([10.0, 5.0, 2.5, 1.25, 0.625, 0.3125])
    assert sum(sum(r) for r in exp.final_well_volumes_nl) == 6 * 50_000
    assert exp.series == ((("A1", "A2", "A3", "A4", "A5", "A6"), 2.0, 10.0),)
    assert exp.transfer_edges == (("A1", "A2"), ("A2", "A3"), ("A3", "A4"), ("A4", "A5"), ("A5", "A6"))


def test_prompt_quantity_extraction_does_not_read_mix_count_as_stock() -> None:
    q = extract_prompt_quantities(ISSUE_PROMPT)
    assert q == {
        ("volume_nl", "50000"),
        ("volume_nl", "100000"),
        ("conc_mM", "10"),
        ("fold", "2"),
        ("mix_cycles", "3"),
    }
    q2 = extract_prompt_quantities(
        "Pre-fill A2:B6 with 90 uL buffer and load 100 uL of 100 uM ligand into A1:B1, "
        "then run a 1:10 dilution across A1:B6 with 4x mix; incubate at 37 C for 30 min"
    )
    assert ("conc_mM", "0.1") in q2 and ("fold", "10") in q2 and ("mix_cycles", "4") in q2
    assert ("temp_c", "37") in q2 and ("duration_s", "1800") in q2


def test_reversed_series_order_is_rejected() -> None:
    plan = _honest()
    plan["series"][0]["wells"] = list(reversed(plan["series"][0]["wells"]))
    with pytest.raises(PlateDAGVerificationError) as exc_info:
        _compiler_for(plan).compile_shorthand(ISSUE_PROMPT, max_repairs=0)
    assert "SPEC_MISMATCH_WELLS" in {v.code for v in exc_info.value.report.violations}


def test_preloaded_initial_plate_state_is_rejected() -> None:
    # Empty DAG whose initial state already holds the expected final plate: no operations at all.
    honest = build_plate_dilution_dag(_honest())
    rep = FormalPlateDAGVerifier().verify(honest)
    init_v = dict(honest.initial_volumes_nl)
    init_p = dict(honest.initial_solute_pmol)
    for c in range(6):
        w = f"A{c + 1}"
        init_v[w] = rep.final_well_volumes_nl[0][c]
        init_p[w] = rep.final_well_solute_nmol[0][c] * 1000.0
    cheat = dataclasses.replace(
        honest,
        nodes=(),
        edges=(),
        initial_volumes_nl=init_v,
        initial_solute_pmol=init_p,
        dilution_series_specs=(),
        topological_order=(),
        depth_layers=(),
    ).to_dict()
    with pytest.raises(PlateDAGVerificationError) as exc_info:
        _compiler_for(cheat).compile_shorthand(ISSUE_PROMPT, max_repairs=0)
    codes = {v.code for v in exc_info.value.report.violations}
    assert {"SPEC_EMPTY_PLAN", "SPEC_INITIAL_STATE_MISMATCH"} <= codes


def test_unsourced_extra_fill_is_rejected() -> None:
    plan = _honest()
    plan["fills"].append(
        {"wells": ["H12"], "volume_nl": 7_000, "source_id": "reservoir:PBS", "conc_mM": 0.0, "is_diluent": True}
    )
    with pytest.raises(PlateDAGVerificationError) as exc_info:
        _compiler_for(plan).compile_shorthand(ISSUE_PROMPT, max_repairs=0)
    codes = {v.code for v in exc_info.value.report.violations}
    assert {"SPEC_UNSOURCED_QUANTITY", "SPEC_MISMATCH_WELL_VOLUME"} <= codes


def test_cegar_feedback_names_spec_mismatch_and_recovers() -> None:
    seen: list[str] = []

    def _backend(_p: str, feedback: str | None) -> dict[str, Any]:
        if feedback is None:
            return _three_fold()
        seen.append(feedback)
        return _honest()

    res = LLMPlateDilutionCompiler(
        backend=CallableLLMBackend(_backend), enable_symbolic_cegar_fallback=False
    ).compile_shorthand(ISSUE_PROMPT, max_repairs=2)
    assert res.attempts == 2
    assert res.certified is True
    assert "SPEC_MISMATCH_FOLD" in seen[0]


def test_empty_raw_dag_returns_report_instead_of_raising() -> None:
    dag = ProtocolDAG.from_dict({"schema_version": PROTOCOL_DAG_SCHEMA_VERSION, "nodes": [], "edges": []})
    rep = FormalPlateDAGVerifier().verify(dag)  # previously KeyError: 'waste'
    assert rep.intent_fidelity_ok is None
    with pytest.raises(PlateDAGVerificationError) as exc_info:
        _compiler_for(
            {"schema_version": PROTOCOL_DAG_SCHEMA_VERSION, "nodes": [], "edges": []}
        ).compile_shorthand(ISSUE_PROMPT, max_repairs=0)
    assert "SPEC_EMPTY_PLAN" in {v.code for v in exc_info.value.report.violations}


def test_verifier_alone_rederives_series_from_transfer_chain() -> None:
    dag = build_plate_dilution_dag(_honest())
    verifier = FormalPlateDAGVerifier()
    assert verifier.verify(dag).ok is True
    dropped = verifier.verify(dataclasses.replace(dag, dilution_series_specs=()))
    assert dropped.ok is False
    assert "SERIES_SPEC_MISSING" in {v.code for v in dropped.violations}
    spec = dict(dag.dilution_series_specs[0])
    spec["wells"] = spec["wells"][:3]
    edited = verifier.verify(dataclasses.replace(dag, dilution_series_specs=(spec,)))
    assert "SERIES_SPEC_MISMATCH" in {v.code for v in edited.violations}


def test_unparseable_prompt_is_flagged_intent_unverified() -> None:
    res = _compiler_for(_honest()).compile_shorthand("stub", max_repairs=0)
    assert res.report.ok is True  # DAG-internal checks only
    assert res.report.intent_fidelity_ok is None
    assert res.intent_status == INTENT_UNVERIFIED
    assert res.intent_unverified_reason
    assert res.certified is False


CLEAN_PROMPTS = [
    ISSUE_PROMPT,
    DEFAULT_DEMO_SHORTHAND,
    "Pre-fill rows A-C columns 2-6 with 100 uL PBS and load 150 uL of 10 mM compound into A1:C1, "
    "then run a 1:3 dilution across rows A-C columns 1-6 with 3x mix; discard 50 uL from A6:C6",
    "Pre-fill A2:B6 with 90 uL buffer and load 100 uL of 100 uM ligand into A1:B1, "
    "then run a 10-fold serial dilution across A1:B6 with 4x mix; discard 10 uL from A6:B6",
    "After pre-filling A2:A6 with 50 uL buffer and loading 100 uL of 10 mM stock into A1, "
    "run a 2-fold 50 uL serial dilution across A1:A6 on ice; "
    "discard 50 uL from A6; incubate on ice for 15 min",
    "Run a 10-fold 90 uL serial dilution across A1:B5 from 10 mM stock with 3x mix",
]


@pytest.mark.parametrize("prompt", CLEAN_PROMPTS)
def test_clean_offline_compilation_is_certified(prompt: str) -> None:
    res = LLMPlateDilutionCompiler().compile_shorthand(prompt)
    assert res.certified is True
    assert res.report.intent_fidelity_ok is True
