from __future__ import annotations

import dataclasses
import io
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from labfill.checker import check_protocols_batched, check_protocols_csr
from labfill.planner import batched_beam_plan_dag, validate_dag_problem
from labfill.plate import index_of_well, rehearse_96well_protocols
from labfill.protocol import PIP_P2
from labfill.protocol_dag import (
    NL_PER_TENTH_UL,
    PROTOCOL_DAG_SCHEMA_VERSION,
    AmbiguousDilutionSpecError,
    CallableLLMBackend,
    DependencyEdge,
    FormalPlateDAGVerifier,
    HTTPJSONLLMBackend,
    LLMPlateDilutionCompiler,
    PlateDAGVerificationError,
    PlateDilutionPlan,
    PlateFillSpec,
    ProtocolDAG,
    SerialDilutionSeries,
    ShorthandPlateDilutionBackend,
    build_plate_dilution_dag,
    expand_well_range,
    main,
    pack_protocol_dags_csr,
    simulate_tensor_wavefronts,
    ul_to_nl,
)


def test_expand_well_range_and_schema_roundtrip() -> None:
    assert expand_well_range("A1:A6") == ["A1", "A2", "A3", "A4", "A5", "A6"]
    assert len(expand_well_range("A1:H6")) == 48
    assert len(expand_well_range("rows A-D columns 1-8")) == 32
    assert expand_well_range("col 1 rows A-C") == ["A1", "B1", "C1"]

    compiler = LLMPlateDilutionCompiler()
    res = compiler.compile_shorthand(
        "Pre-fill A1:A6 with 50 uL PBS (except A1 gets 100 uL of 10 mM stock), "
        "then run a 2-fold 50 uL serial dilution from A1 through A6 with 3x mix at each step; "
        "discard 50 uL from A6"
    )
    dag = res.dag
    assert dag.schema_version == PROTOCOL_DAG_SCHEMA_VERSION
    assert dag.source_repo == "labfill"
    assert len(dag.dag_sha256) == 64

    reloaded = ProtocolDAG.from_json(dag.to_json())
    assert reloaded.dag_sha256 == dag.dag_sha256
    assert reloaded.to_dict() == dag.to_dict()

    mermaid = dag.to_mermaid()
    assert mermaid.startswith("flowchart TD")
    assert "load_stock" in mermaid and "prefill_diluent" in mermaid


def test_multirow_8channel_parallel_wavefronts_and_speedup() -> None:
    compiler = LLMPlateDilutionCompiler()
    res = compiler.compile_shorthand(
        "Pre-fill A1:H6 with 50 uL PBS (except A1:H1 gets 100 uL of 10 mM stock), "
        "then run a 2-fold 50 uL serial dilution across A1:H6 with 3x mix at each step; "
        "discard 50 uL from A6:H6"
    )
    dag = res.dag
    assert res.report.ok is True

    # Wavefront 0: 8*5=40 diluent pre-fills + 8 stock dispenses = 48 concurrent operations
    assert len(dag.depth_layers[0]) == 48
    # Wavefronts 1..11: 5*(transfer + mix) + 1*discard = 11 wavefronts, each width 8 (rows A..H)
    assert len(dag.depth_layers) == 12
    for d in range(1, 12):
        assert len(dag.depth_layers[d]) == 8

    assert dag.parallelism_speedup > 8.0
    wf = dag.to_tensor_wavefronts(device="cpu")
    assert wf.num_wavefronts == 12
    assert wf.max_width == 48
    assert int(wf.active_mask[1].sum().item()) == 8
    assert sorted(wf.channel_lane[1].tolist()[:8]) == list(range(8))


@pytest.mark.parametrize(
    ("shorthand", "rows", "cols", "c0_mM", "fold", "final_vol_nl"),
    [
        (
            "Pre-fill A1:A8 with 50 uL PBS (except A1 gets 100 uL of 10 mM stock), "
            "then run a 2-fold 50 uL serial dilution from A1 through A8 with 3x mix at each step; "
            "discard 50 uL from A8",
            1,
            8,
            10.0,
            2.0,
            50_000,
        ),
        (
            "Pre-fill rows A-C columns 2-6 with 100 uL PBS and load 150 uL of 10 mM compound into A1:C1, "
            "then run a 1:3 dilution across rows A-C columns 1-6 with 3x mix; discard 50 uL from A6:C6",
            3,
            6,
            10.0,
            3.0,
            100_000,
        ),
        (
            "Pre-fill A2:B6 with 90 uL buffer and load 100 uL of 100 uM ligand into A1:B1, "
            "then run a 10-fold serial dilution across A1:B6 with 4x mix; discard 10 uL from A6:B6",
            2,
            6,
            0.1,
            10.0,
            90_000,
        ),
    ],
)
def test_exact_nanomole_conservation_and_geometric_series(
    shorthand: str,
    rows: int,
    cols: int,
    c0_mM: float,
    fold: float,
    final_vol_nl: int,
) -> None:
    res = LLMPlateDilutionCompiler().compile_shorthand(shorthand)
    rep = res.report
    assert rep.ok is True
    assert rep.conservation_ok is True
    assert len(rep.wavefront_cuts) == len(res.dag.depth_layers)

    for cut in rep.wavefront_cuts:
        assert cut.exact_volume_conserved is True
        assert cut.exact_solute_conserved is True
        assert cut.volume_in_nl == cut.well_volume_nl + cut.waste_volume_nl
        assert pytest.approx(cut.solute_in_nmol, rel=1e-12, abs=1e-12) == (
            cut.well_solute_nmol + cut.waste_solute_nmol
        )

    for r in range(rows):
        for k in range(cols):
            expected_c = c0_mM * (fold ** (-k))
            expected_nmol = (final_vol_nl * expected_c) / 1000.0
            assert rep.final_well_volumes_nl[r][k] == final_vol_nl
            assert rep.final_well_conc_mM[r][k] == pytest.approx(expected_c, rel=1e-9, abs=1e-12)
            assert rep.final_well_solute_nmol[r][k] == pytest.approx(expected_nmol, rel=1e-9, abs=1e-12)


def test_retroactive_clauses_and_shorthand_temperatures() -> None:
    compiler = LLMPlateDilutionCompiler()

    r1 = compiler.compile_shorthand(
        "Before running a 2-fold 50 uL serial dilution across A1:A6, "
        "pre-fill A2:A6 with 50 uL buffer and load 100 uL of 10 mM stock into A1; "
        "discard 50 uL from A6"
    )
    r2 = compiler.compile_shorthand(
        "After pre-filling A2:A6 with 50 uL buffer and loading 100 uL of 10 mM stock into A1, "
        "run a 2-fold 50 uL serial dilution across A1:A6 on ice; "
        "discard 50 uL from A6; incubate on ice for 15 min"
    )
    assert r1.report.ok is True
    assert r2.report.ok is True
    assert r1.report.final_well_volumes_nl == r2.report.final_well_volumes_nl
    assert r1.report.final_well_conc_mM == r2.report.final_well_conc_mM
    inc_nodes = [n for n in r2.dag.nodes if n.op == "incubate"]
    assert len(inc_nodes) == 1
    assert inc_nodes[0].temp_c == 4.0
    assert inc_nodes[0].duration_s == 900.0


@pytest.mark.parametrize(
    "ambiguous_text",
    [
        "add a splash of DMSO to A1",
        "dilute A1:A6 somehow",
        "pre-fill A1:A6 with PBS",
        "load 100 uL of stock into A1, then run a 2-fold 50 uL serial dilution across A1:A6",
        "Pre-fill A2:A6 with 50 uL PBS, load 100 uL of 10 mM stock into A1, then serial dilution across A1:A6",
        "incubate briefly at RT",
    ],
)
def test_vague_or_underspecified_shorthand_fails_closed(ambiguous_text: str) -> None:
    compiler = LLMPlateDilutionCompiler()
    with pytest.raises(AmbiguousDilutionSpecError):
        compiler.compile_shorthand(ambiguous_text)


def test_cegar_self_repair_loop_with_faulty_llm_backend() -> None:
    clean_backend = ShorthandPlateDilutionBackend()
    prompt = (
        "Pre-fill A1:A4 with 50 uL PBS (except A1 gets 100 uL of 10 mM stock), "
        "then run a 2-fold 50 uL serial dilution from A1 through A4 with 3x mix; "
        "discard 50 uL from A4"
    )
    clean_plan_dict = clean_backend.generate_plan_json(prompt)
    clean_dag = build_plate_dilution_dag(clean_plan_dict)

    # Corrupt candidate 0: drop all mix steps and assign wrong pipette PIP_P2 to 50 uL transfers
    bad_nodes = []
    kept_ids = set()
    for nd in clean_dag.nodes:
        if nd.op == "mix":
            continue
        kept_ids.add(nd.node_id)
        bad_nodes.append(dataclasses.replace(nd, step_index=len(bad_nodes), pipette_id=PIP_P2))
    bad_edges = [e for e in clean_dag.edges if e.src in kept_ids and e.dst in kept_ids]
    # Note: dropping mix also leaves missing causal edges A1->A2 to A2->A3!
    flawed_dag_dict = dataclasses.replace(
        clean_dag,
        nodes=tuple(bad_nodes),
        edges=tuple(bad_edges),
    ).to_dict()

    seen_feedbacks: list[str] = []

    def _mock_llm(p: str, feedback: str | None) -> dict[str, Any]:
        if feedback is None:
            return flawed_dag_dict
        seen_feedbacks.append(feedback)
        return clean_plan_dict

    compiler = LLMPlateDilutionCompiler(
        backend=CallableLLMBackend(_mock_llm),
        enable_symbolic_cegar_fallback=False,
    )
    res = compiler.compile_shorthand(prompt, max_repairs=3)
    assert res.attempts == 2
    assert res.report.ok is True
    assert len(seen_feedbacks) == 1
    assert "BAD_PIPETTE_RANGE" in seen_feedbacks[0]
    assert "MIX_HYGIENE_VIOLATION" in seen_feedbacks[0]


def test_symbolic_cegar_repairs_structural_defects_offline() -> None:
    # Build a plan with mix_cycles=0 and an undersized reservoir -> verifier flags MIX_HYGIENE + DEAD_VOLUME
    plan = PlateDilutionPlan(
        protocol_id="broken_hygiene_and_reservoir",
        fills=(
            PlateFillSpec(wells=("A2", "A3", "A4"), volume_nl=ul_to_nl(50), source_id="reservoir:PBS"),
            PlateFillSpec(
                wells=("A1",),
                volume_nl=ul_to_nl(100),
                source_id="stock:cmpd",
                conc_mM=10.0,
                is_diluent=False,
            ),
        ),
        series=(
            SerialDilutionSeries(
                series_id="row_A",
                wells=("A1", "A2", "A3", "A4"),
                fold_factor=2.0,
                transfer_volume_nl=ul_to_nl(50),
                mix_cycles=0,  # violates mix-before-next-serial-transfer rule
                discard_final_volume_nl=ul_to_nl(50),
            ),
        ),
        reservoir_volumes_nl={"reservoir:PBS": ul_to_nl(180)},  # 180 - 150 = 30 uL < 100 uL dead vol!
    )
    verifier = FormalPlateDAGVerifier()
    raw_dag = build_plate_dilution_dag(plan)
    init_rep = verifier.verify(raw_dag)
    assert init_rep.ok is False
    codes = {v.code for v in init_rep.violations}
    assert "MIX_HYGIENE_VIOLATION" in codes
    assert "DEAD_VOLUME_VIOLATION" in codes

    # Stub backend always returning raw_dag -> symbolic CEGAR repairs both structural counterexamples
    compiler = LLMPlateDilutionCompiler(
        backend=CallableLLMBackend(lambda _p, _f: raw_dag.to_dict()),
        verifier=verifier,
        enable_symbolic_cegar_fallback=True,
    )
    repaired = compiler.compile_shorthand("stub", max_repairs=1)
    assert repaired.report.ok is True
    assert repaired.report.final_well_conc_mM[0][:4] == pytest.approx([10.0, 5.0, 2.5, 1.25])

    # With max_repairs=0, fails closed with PlateDAGVerificationError
    with pytest.raises(PlateDAGVerificationError):
        compiler.compile_shorthand("stub", max_repairs=0)


def test_formal_verifier_rejects_dead_volume_overflow_cycle_race_and_solute_leak() -> None:
    base = LLMPlateDilutionCompiler().compile_shorthand(
        "Pre-fill A1:B4 with 50 uL PBS (except A1:B1 gets 100 uL of 10 mM stock), "
        "then run a 2-fold 50 uL serial dilution across A1:B4 with 3x mix; "
        "discard 50 uL from A4:B4"
    ).dag
    verifier = FormalPlateDAGVerifier()
    assert verifier.verify(base).ok is True

    # 1. Dead-volume air aspiration in source well A1 (dead_volume_nl = 60 uL > remaining 50 uL)
    dead_map = dict(base.dead_volumes_nl)
    dead_map["A1"] = ul_to_nl(60)
    rep_dead = verifier.verify(dataclasses.replace(base, dead_volumes_nl=dead_map))
    assert rep_dead.ok is False
    assert rep_dead.volume_bounds_ok is False
    assert any(v.code == "DEAD_VOLUME_VIOLATION" and v.resource == "A1" for v in rep_dead.violations)

    # 2. Well overflow (well A2 capacity = 80 uL < 100 uL transient post-transfer volume)
    cap_map = dict(base.well_capacities_nl)
    cap_map["A2"] = ul_to_nl(80)
    rep_over = verifier.verify(dataclasses.replace(base, well_capacities_nl=cap_map))
    assert rep_over.ok is False
    assert rep_over.volume_bounds_ok is False
    assert any(v.code == "WELL_OVERFLOW" and v.resource == "A2" for v in rep_over.violations)

    # 3. Cycle injection -> topological rank certificate rejects & extracts cycle witness
    cyc_edge = DependencyEdge(
        src="discard_row_A_A4",
        dst="xfer_row_A_A1_to_A2",
        kind="RAW",
        resource="A2",
    )
    rep_cyc = verifier.verify(dataclasses.replace(base, edges=(*base.edges, cyc_edge)))
    assert rep_cyc.ok is False
    assert rep_cyc.topological_rank_ok is False
    assert len(rep_cyc.cycle_witness) >= 3
    assert any(v.code == "CYCLE_DETECTED" for v in rep_cyc.violations)

    # 4. Missing causal hazard edge -> Bernstein hazard failure AND non-confluent schedules!
    # Remove causal links between xfer(A1->A2)/mix(A2) and xfer(A2->A3) so A2->A3 can run before A1->A2
    racy_edges = tuple(
        e
        for e in base.edges
        if not (e.dst == "xfer_row_A_A2_to_A3" and e.src in ("mix_row_A_A2", "xfer_row_A_A1_to_A2"))
    )
    rep_race = verifier.verify(dataclasses.replace(base, edges=racy_edges))
    assert rep_race.ok is False
    assert rep_race.bernstein_hazards_ok is False
    assert rep_race.confluence_ok is False
    race_codes = {v.code for v in rep_race.violations}
    assert "MISSING_BERNSTEIN_HAZARD" in race_codes
    assert "NON_CONFLUENT_SCHEDULES" in race_codes

    # 5. Solute leak / conservation tampering & wrong geometric dilution transfer volume
    leaked_node = dataclasses.replace(
        base.nodes[0],
        declared_solute_deltas_pmol={"reservoir:PBS": -500.0, "A2": 250.0},
    )
    rep_leak = verifier.verify(dataclasses.replace(base, nodes=(leaked_node, *base.nodes[1:])))
    assert rep_leak.ok is False
    assert rep_leak.conservation_ok is False
    assert any(v.code == "SOLUTE_CONSERVATION_VIOLATION" for v in rep_leak.violations)

    # Corrupt volume_deltas_nl to create liquid out of nowhere
    bad_vol_node = dataclasses.replace(
        base.nodes[0],
        volume_deltas_nl={"reservoir:PBS": -40_000, "A2": 50_000},
    )
    rep_vleak = verifier.verify(dataclasses.replace(base, nodes=(bad_vol_node, *base.nodes[1:])))
    assert rep_vleak.ok is False
    assert any(v.code == "VOLUME_CONSERVATION_VIOLATION" for v in rep_vleak.violations)

    # 6. Tip back-contamination hygiene rejection (reusing diluted row_A tip on concentrated row_B stock A1/B1)
    contam_nodes = tuple(
        dataclasses.replace(nd, tip_group="shared_dirty_tip") if nd.op in ("transfer", "mix") else nd
        for nd in base.nodes
    )
    rep_tip = verifier.verify(dataclasses.replace(base, nodes=contam_nodes))
    assert rep_tip.ok is False
    assert any(v.code == "TIP_HYGIENE_VIOLATION" for v in rep_tip.violations)


def test_tensor_wavefronts_rehearse_96well_csr_planner_and_fast_packer_parity() -> None:
    dag = LLMPlateDilutionCompiler().compile_shorthand(
        "Pre-fill A1:D8 with 50 uL PBS (except A1:D1 gets 100 uL of 10 mM stock), "
        "then run a 2-fold 50 uL serial dilution across A1:D8 with 3x mix at each step; "
        "discard 50 uL from A8:D8"
    ).dag

    init_state, init_conc, _ = dag.build_lab_state_batch(device="cpu")
    wf = dag.to_tensor_wavefronts(device="cpu")
    wf_vol_nl, wf_nmol, wf_conc = simulate_tensor_wavefronts(init_state, wf, init_conc)

    # Compare against rehearse_96well_protocols under both wavefront-interleaved and row-major schedules
    wavefront_sched = [nid for layer in dag.depth_layers for nid in layer]
    row_major_sched = sorted(
        dag.topological_order,
        key=lambda nid: (
            next(n for n in dag.nodes if n.node_id == nid).channel_lane or 0,
            next(n for n in dag.nodes if n.node_id == nid).topological_rank,
        ),
    )

    for sched in (wavefront_sched, row_major_sched):
        st_b, pr_b = dag.to_protocol_batch(schedule=sched, device="cpu")
        _, csr_b = dag.to_csr_protocol_batch(schedule=sched, device="cpu")

        chk_dense = check_protocols_batched(st_b, pr_b)
        chk_csr = check_protocols_csr(st_b, csr_b)
        assert bool(chk_dense.ok.all().item()) is True
        assert bool(chk_csr.ok.all().item()) is True
        assert torch.equal(chk_dense.final_state.volume, chk_csr.final_state.volume)

        reh = rehearse_96well_protocols(st_b, pr_b, initial_solute_conc=init_conc)
        assert bool(reh.check.ok.all().item()) is True
        assert bool(reh.volume_conserved.all().item()) is True
        assert torch.equal(reh.well_volumes_tenths_ul[0] * NL_PER_TENTH_UL, wf_vol_nl)
        assert torch.allclose(reh.solute_conc[0], wf_conc.to(torch.float32), atol=1e-4)

    # Verify inactive rows E..H (4..7) remain completely untouched
    assert int(wf_vol_nl[4:, :].sum().item()) == 0
    assert float(wf_nmol[4:, :].sum().item()) == 0.0

    # Bridge compact 2-row x 3-col DAG into StepDAGProblem + batched_beam_plan_dag
    small_dag = LLMPlateDilutionCompiler().compile_shorthand(
        "Pre-fill A1:B3 with 50 uL PBS (except A1:B1 gets 100 uL of 10 mM stock), "
        "then run a 2-fold 50 uL serial dilution across A1:B3 with 2x mix; "
        "discard 50 uL from A3:B3"
    ).dag
    problem = small_dag.to_step_dag_problem(device="cpu", group_tip_chains=True)
    validate_dag_problem(problem)
    assert problem.steps.max_steps <= 62
    beam = batched_beam_plan_dag(problem, beam_width=16, require_tip_dropped=True)
    assert beam.found is True
    assert beam.best_protocol is not None
    chk_beam = check_protocols_batched(problem.init_state, beam.best_protocol)
    assert bool(chk_beam.ok.item()) is True
    assert int(chk_beam.final_state.volume[0, index_of_well("A3")].item()) == 500
    assert int(chk_beam.final_state.volume[0, index_of_well("B3")].item()) == 500

    # Segment-tree CSR token packing across variable-length ProtocolDAGs
    for strat in ("bfd", "ffd", "ff"):
        packed, flat_toks = pack_protocol_dags_csr([dag, small_dag], bin_cap=1024, strategy=strat)
        assert packed.num_sequences == 2
        assert packed.total_tokens == int(flat_toks.shape[0])
        assert int(packed.cu_seqlens[-1]) == packed.total_tokens
        # Verify position_ids reset cleanly at sequence boundary
        boundary = int(packed.cu_seqlens[1])
        assert int(packed.position_ids[0]) == 0
        assert int(packed.position_ids[boundary]) == 0


def test_http_json_llm_backend_providers_offline_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    plan_json = json.dumps(
        ShorthandPlateDilutionBackend().generate_plan_json(
            "Pre-fill A1:A3 with 50 uL PBS (except A1 gets 100 uL of 10 mM stock), "
            "then run a 2-fold 50 uL serial dilution across A1:A3 with 3x mix; discard 50 uL from A3"
        )
    )

    provider_payloads = {
        "openai": {"choices": [{"message": {"content": plan_json}}]},
        "gemini": {"candidates": [{"content": {"parts": [{"text": plan_json}]}}]},
        "anthropic": {"content": [{"text": plan_json}]},
    }

    for provider, mock_resp in provider_payloads.items():
        captured_urls: list[str] = []

        class _FakeResp(io.BytesIO):
            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *args: object) -> None:
                self.close()

        def _fake_urlopen(
            req: Any,
            timeout: float = 30.0,
            payload: dict[str, Any] = mock_resp,
            urls: list[str] = captured_urls,
        ) -> _FakeResp:
            urls.append(req.full_url)
            return _FakeResp(json.dumps(payload).encode("utf-8"))

        monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
        backend = HTTPJSONLLMBackend(provider=provider, api_key="test-key-123")
        res = LLMPlateDilutionCompiler(backend=backend).compile_shorthand("mock prompt")
        assert res.report.ok is True
        assert len(captured_urls) == 1


def test_cli_smoke_demo_json_mermaid_and_verify_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 1. Default demo smoke run
    rc_demo = main([])
    assert rc_demo == 0
    out_demo = capsys.readouterr().out
    assert "autolab-protocol-dag/v1" in out_demo
    assert "ok=True" in out_demo

    # 2. Custom shorthand -> JSON output file + verify-json pass (exit 0)
    json_out = tmp_path / "compiled.json"
    rc_json = main(
        [
            "--shorthand",
            "Pre-fill A1:B4 with 50 uL PBS (except A1:B1 gets 100 uL of 10 mM stock), "
            "then run a 2-fold 50 uL serial dilution across A1:B4 with 3x mix; discard 50 uL from A4:B4",
            "--json",
            "--output",
            str(json_out),
        ]
    )
    assert rc_json == 0
    capsys.readouterr()
    saved = json.loads(json_out.read_text(encoding="utf-8"))
    dag_file = tmp_path / "only_dag.json"
    dag_file.write_text(json.dumps(saved["dag"]), encoding="utf-8")

    rc_ver_ok = main(["--verify-json", str(dag_file)])
    assert rc_ver_ok == 0
    ver_out = json.loads(capsys.readouterr().out)
    assert ver_out["verification"]["ok"] is True

    # 3. Corrupted cyclic DAG JSON -> verify-json returns non-zero exit code 1
    bad_dag = dict(saved["dag"])
    bad_dag["edges"] = [*bad_dag["edges"], {"src": "A", "dst": "A", "kind": "RAW", "resource": "A1"}]
    bad_file = tmp_path / "bad_dag.json"
    bad_file.write_text(json.dumps(bad_dag), encoding="utf-8")
    rc_ver_bad = main(["--verify-json", str(bad_file)])
    assert rc_ver_bad == 1
    capsys.readouterr()

    # 4. Mermaid output mode
    rc_mmd = main(["--mermaid"])
    assert rc_mmd == 0
    assert "flowchart TD" in capsys.readouterr().out


def test_multistock_parallel_rows_and_rehearsal_parity() -> None:
    plan = PlateDilutionPlan(
        protocol_id="three_compound_dose_response",
        fills=(
            PlateFillSpec(wells=tuple(expand_well_range("A2:C6")), volume_nl=ul_to_nl(50), source_id="reservoir:PBS"),
            PlateFillSpec(
                wells=("A1",), volume_nl=ul_to_nl(100), source_id="stock:drug_A", conc_mM=20.0, is_diluent=False
            ),
            PlateFillSpec(
                wells=("B1",), volume_nl=ul_to_nl(100), source_id="stock:drug_B", conc_mM=8.0, is_diluent=False
            ),
            PlateFillSpec(
                wells=("C1",), volume_nl=ul_to_nl(100), source_id="stock:drug_C", conc_mM=4.0, is_diluent=False
            ),
        ),
        series=(
            SerialDilutionSeries("row_A", tuple(expand_well_range("A1:A6")), 2.0, ul_to_nl(50), 3, discard_final_volume_nl=ul_to_nl(50)),
            SerialDilutionSeries("row_B", tuple(expand_well_range("B1:B6")), 2.0, ul_to_nl(50), 3, discard_final_volume_nl=ul_to_nl(50)),
            SerialDilutionSeries("row_C", tuple(expand_well_range("C1:C6")), 2.0, ul_to_nl(50), 3, discard_final_volume_nl=ul_to_nl(50)),
        ),
    )
    dag = build_plate_dilution_dag(plan)
    rep = FormalPlateDAGVerifier().verify(dag)
    assert rep.ok is True
    assert rep.final_well_conc_mM[0][:6] == pytest.approx([20.0 * (2.0**-k) for k in range(6)])
    assert rep.final_well_conc_mM[1][:6] == pytest.approx([8.0 * (2.0**-k) for k in range(6)])
    assert rep.final_well_conc_mM[2][:6] == pytest.approx([4.0 * (2.0**-k) for k in range(6)])

    init_st, init_conc, _ = dag.build_lab_state_batch(device="cpu")
    st_b, pr_b = dag.to_protocol_batch(device="cpu")
    reh = rehearse_96well_protocols(st_b, pr_b, initial_solute_conc=init_conc)
    assert bool(reh.check.ok.all().item()) is True
    assert torch.allclose(
        reh.solute_conc[0, 0, :6],
        torch.tensor([20.0 * (2.0**-k) for k in range(6)], dtype=torch.float32),
        atol=1e-4,
    )
    assert torch.allclose(
        reh.solute_conc[0, 1, :6],
        torch.tensor([8.0 * (2.0**-k) for k in range(6)], dtype=torch.float32),
        atol=1e-4,
    )
    assert torch.allclose(
        reh.solute_conc[0, 2, :6],
        torch.tensor([4.0 * (2.0**-k) for k in range(6)], dtype=torch.float32),
        atol=1e-4,
    )


def test_verifier_catches_invalid_rank_certificate_shared_trough_race_and_mix_air_aspiration() -> None:
    dag = LLMPlateDilutionCompiler().compile_shorthand(
        "Run a 10-fold 90 uL serial dilution across A1:B5 from 10 mM stock with 3x mix"
    ).dag
    verifier = FormalPlateDAGVerifier()
    rep_clean = verifier.verify(dag)
    assert rep_clean.ok is True
    assert rep_clean.final_well_conc_mM[0][:5] == pytest.approx([10.0, 1.0, 0.1, 0.01, 0.001])

    # 1. Corrupt topological_rank on acyclic DAG so tau(u) == tau(v)
    bad_rank_nodes = tuple(dataclasses.replace(n, topological_rank=0) for n in dag.nodes)
    rep_rank = verifier.verify(dataclasses.replace(dag, nodes=bad_rank_nodes))
    assert rep_rank.ok is False
    assert rep_rank.topological_rank_ok is False
    assert any(v.code == "INVALID_TOPOLOGICAL_RANK" for v in rep_rank.violations)

    # 2. Mix stroke exceeding well_volume - dead_volume_nl -> air aspiration during mix
    over_mix_nodes = tuple(
        dataclasses.replace(n, mix_volume_nl=ul_to_nl(98), volume_nl=ul_to_nl(98))
        if n.node_id == "mix_row_A_A2"
        else n
        for n in dag.nodes
    )
    rep_mix_air = verifier.verify(dataclasses.replace(dag, nodes=over_mix_nodes))
    assert rep_mix_air.ok is False
    assert rep_mix_air.volume_bounds_ok is False
    assert any(v.code == "DEAD_VOLUME_VIOLATION" and v.resource == "A2" for v in rep_mix_air.violations)

    # 3. Shared-trough RAW/WAR hazard: unsequenced dispense into reservoir:diluent concurrent with prefill
    from labfill.protocol_dag import ProtocolStepNode, pick_pipette_for_nl

    trough_mut = ProtocolStepNode(
        node_id="spike_trough",
        step_index=len(dag.nodes),
        op="dispense_reagent",
        src="stock:compound",
        dst="reservoir:diluent",
        volume_nl=ul_to_nl(50),
        pipette_id=pick_pipette_for_nl(ul_to_nl(50)),
        tip_group="spike_tip",
        reads_resources=("stock:compound",),
        writes_resources=("reservoir:diluent",),
        volume_deltas_nl={"stock:compound": -ul_to_nl(50), "reservoir:diluent": ul_to_nl(50)},
    )
    rep_trough = verifier.verify(dataclasses.replace(dag, nodes=(*dag.nodes, trough_mut)))
    assert rep_trough.ok is False
    assert rep_trough.bernstein_hazards_ok is False
    assert any(
        v.code == "MISSING_BERNSTEIN_HAZARD" and v.resource == "reservoir:diluent"
        for v in rep_trough.violations
    )


def test_expanded_vague_patterns_aligned_with_lexicon_v1() -> None:
    from labfill.protocol_dag import _VAGUE_PATTERNS

    def _matches_any(text: str) -> bool:
        return any(p.search(text) is not None for p in _VAGUE_PATTERNS)

    for phrase in (
        "Add a scoop of salt",
        "Add a spatula tip of catalyst",
        "Add a dash of HCl",
        "Add a dab of glycerol",
        "Add a few drops of dye",
        "Add a minimal amount of DMSO",
        "Add enough to cover the beads",
        "Top up q.s. to 10 mL",
        "Add buffer as required",
        "Add unmeasured PBS",
    ):
        assert _matches_any(phrase), f"Missed vague phrase: {phrase}"

