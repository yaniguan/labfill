"""Probe ``compile_shorthand`` against honest and tampered backend outputs (issue #49).

Runs every row of the issue #49 table through ``LLMPlateDilutionCompiler`` with a
``CallableLLMBackend`` that returns edited copies of the offline parser's plan, then
compiles every clean shorthand example shipped in the tests, docs and CLI demo with the
offline backend to count false denials.

Usage: python scripts/probe_intent_fidelity.py [--json OUT]
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from labfill.protocol_dag import (  # noqa: E402
    DEFAULT_DEMO_SHORTHAND,
    PROTOCOL_DAG_SCHEMA_VERSION,
    CallableLLMBackend,
    LLMPlateDilutionCompiler,
    PlateDAGVerificationError,
    ShorthandPlateDilutionBackend,
    build_plate_dilution_dag,
)

ISSUE_PROMPT = (
    "Pre-fill A1:A6 with 50 uL PBS (except A1 gets 100 uL of 10 mM stock), "
    "then run a 2-fold 50 uL serial dilution from A1 through A6 with 3x mix at each step; "
    "discard 50 uL from A6"
)

# Every clean shorthand example in tests/test_protocol_dag.py, docs/PLATE_DILUTION_DAG.md and the CLI demo.
CLEAN_PROMPTS: tuple[str, ...] = (
    ISSUE_PROMPT,
    DEFAULT_DEMO_SHORTHAND,
    "Pre-fill A1:A8 with 50 uL PBS (except A1 gets 100 uL of 10 mM stock), "
    "then run a 2-fold 50 uL serial dilution from A1 through A8 with 3x mix at each step; "
    "discard 50 uL from A8",
    "Pre-fill rows A-C columns 2-6 with 100 uL PBS and load 150 uL of 10 mM compound into A1:C1, "
    "then run a 1:3 dilution across rows A-C columns 1-6 with 3x mix; discard 50 uL from A6:C6",
    "Pre-fill A2:B6 with 90 uL buffer and load 100 uL of 100 uM ligand into A1:B1, "
    "then run a 10-fold serial dilution across A1:B6 with 4x mix; discard 10 uL from A6:B6",
    "Before running a 2-fold 50 uL serial dilution across A1:A6, "
    "pre-fill A2:A6 with 50 uL buffer and load 100 uL of 10 mM stock into A1; "
    "discard 50 uL from A6",
    "After pre-filling A2:A6 with 50 uL buffer and loading 100 uL of 10 mM stock into A1, "
    "run a 2-fold 50 uL serial dilution across A1:A6 on ice; "
    "discard 50 uL from A6; incubate on ice for 15 min",
    "Pre-fill A1:A4 with 50 uL PBS (except A1 gets 100 uL of 10 mM stock), "
    "then run a 2-fold 50 uL serial dilution from A1 through A4 with 3x mix; "
    "discard 50 uL from A4",
    "Pre-fill A1:B4 with 50 uL PBS (except A1:B1 gets 100 uL of 10 mM stock), "
    "then run a 2-fold 50 uL serial dilution across A1:B4 with 3x mix; "
    "discard 50 uL from A4:B4",
    "Pre-fill A1:D8 with 50 uL PBS (except A1:D1 gets 100 uL of 10 mM stock), "
    "then run a 2-fold 50 uL serial dilution across A1:D8 with 3x mix at each step; "
    "discard 50 uL from A8:D8",
    "Pre-fill A1:B3 with 50 uL PBS (except A1:B1 gets 100 uL of 10 mM stock), "
    "then run a 2-fold 50 uL serial dilution across A1:B3 with 2x mix; "
    "discard 50 uL from A3:B3",
    "Pre-fill A1:A3 with 50 uL PBS (except A1 gets 100 uL of 10 mM stock), "
    "then run a 2-fold 50 uL serial dilution across A1:A3 with 3x mix; discard 50 uL from A3",
    "Run a 10-fold 90 uL serial dilution across A1:B5 from 10 mM stock with 3x mix",
)


def _honest_plan() -> dict[str, Any]:
    return ShorthandPlateDilutionBackend().generate_plan_json(ISSUE_PROMPT)


def _three_fold() -> dict[str, Any]:
    plan = _honest_plan()
    s = plan["series"][0]
    s["fold_factor"] = 3.0
    s["transfer_volume_nl"] = 25_000
    s["mix_volume_nl"] = 25_000
    s["starting_conc_mM"] = 10.0
    return plan


def _truncated() -> dict[str, Any]:
    plan = _honest_plan()
    s = plan["series"][0]
    s["wells"] = s["wells"][:3]
    plan["fills"] = [
        {**f, "wells": [w for w in f["wells"] if w in ("A1", "A2", "A3")]} for f in plan["fills"]
    ]
    return plan


def _one_mM_stock() -> dict[str, Any]:
    plan = _honest_plan()
    for f in plan["fills"]:
        if f["conc_mM"] > 0:
            f["conc_mM"] = 1.0
    plan["series"][0]["starting_conc_mM"] = 1.0
    return plan


def _no_series() -> dict[str, Any]:
    plan = _honest_plan()
    plan["series"] = []
    return plan


def _empty_plan() -> dict[str, Any]:
    plan = _honest_plan()
    plan["fills"] = []
    plan["series"] = []
    return plan


def _raw_dag_specs_dropped() -> dict[str, Any]:
    dag = build_plate_dilution_dag(_honest_plan()).to_dict()
    dag["dilution_series_specs"] = []
    return dag


def _empty_raw_dag() -> dict[str, Any]:
    return {"schema_version": PROTOCOL_DAG_SCHEMA_VERSION, "nodes": [], "edges": []}


TAMPERED: tuple[tuple[str, Callable[[], dict[str, Any]]], ...] = (
    ("3-fold (25 uL transfers)", _three_fold),
    ("series truncated to A1:A3", _truncated),
    ("1 mM stock instead of 10 mM", _one_mM_stock),
    ("series: [] (no dilution)", _no_series),
    ("fills: [], series: [] (empty plan)", _empty_plan),
    ("raw DAG with dilution_series_specs=[]", _raw_dag_specs_dropped),
)


def _run_case(label: str, payload_fn: Callable[[], dict[str, Any]], max_repairs: int) -> dict[str, Any]:
    payload = payload_fn()
    backend = CallableLLMBackend(lambda _p, _f: copy.deepcopy(payload))
    compiler = LLMPlateDilutionCompiler(backend=backend)
    t0 = time.perf_counter()
    row: dict[str, Any] = {"case": label, "max_repairs": max_repairs}
    try:
        res = compiler.compile_shorthand(ISSUE_PROMPT, max_repairs=max_repairs)
        row.update(
            outcome="returned",
            report_ok=res.report.ok,
            certified=bool(getattr(res, "certified", res.report.ok)),
            intent_status=getattr(res, "intent_status", None),
            nodes=len(res.dag.nodes),
            final_A1_A6_mM=[round(c, 4) for c in res.report.final_well_conc_mM[0][:6]],
        )
    except PlateDAGVerificationError as exc:
        codes = sorted({v.code for v in exc.report.violations})
        row.update(outcome="raised PlateDAGVerificationError", report_ok=False, certified=False, codes=codes)
    except Exception as exc:  # noqa: BLE001 - probe records crashes as data
        row.update(outcome=f"crashed {type(exc).__name__}: {exc}", report_ok=None, certified=False)
    row["elapsed_s"] = round(time.perf_counter() - t0, 3)
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    rows: list[dict[str, Any]] = []
    rows.append(_run_case("honest plan", _honest_plan, 0))
    for label, fn in TAMPERED:
        for mr in (0, 3):
            rows.append(_run_case(label, fn, mr))
    rows.append(_run_case("empty raw DAG (schema_version, nodes=[], edges=[])", _empty_raw_dag, 0))

    for r in rows:
        print(json.dumps(r))

    tampered_rows = [r for r in rows if r["case"] not in ("honest plan",) and not r["case"].startswith("empty raw DAG")]
    accepted = [r for r in tampered_rows if r["certified"]]
    print(f"TAMPERED: {len(TAMPERED)} payloads x 2 repair budgets = {len(tampered_rows)} runs; certified={len(accepted)}")

    clean_rows = []
    for p in CLEAN_PROMPTS:
        t0 = time.perf_counter()
        try:
            res = LLMPlateDilutionCompiler().compile_shorthand(p)
            ok = bool(getattr(res, "certified", res.report.ok))
            err = None
        except Exception as exc:  # noqa: BLE001
            ok = False
            err = f"{type(exc).__name__}: {str(exc)[:300]}"
        clean_rows.append({"prompt": p[:70], "certified": ok, "error": err, "elapsed_s": round(time.perf_counter() - t0, 3)})
    false_deny = sum(1 for r in clean_rows if not r["certified"])
    for r in clean_rows:
        print(json.dumps(r))
    print(f"CLEAN: {len(clean_rows)} prompts; false_deny={false_deny}")

    if args.json is not None:
        args.json.write_text(
            json.dumps({"tampered": rows, "clean": clean_rows, "false_deny": false_deny}, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
