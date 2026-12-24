#!/usr/bin/env python3
"""Run 3-seed All-Protocols Naive Padding vs Protocol-Boundary Sequence Packing GPU Training Study.

Evaluates 6 batching/packing arms across all 7 protocol suites in `labfill`:
  - `wlp`, `opentrons_shared_data`, `bioplanner`, `ord`, `smolinstruct`,
    `synthetic_error_twins`, and `all_open_protocols_mix`

Usage on Hoffman2 GPU node:
    python benchmarks/run_protocol_packing_vs_padding.py --device cuda --fresh

Length-power loss sweep (#50), written to its own outputs and part directory:
    python benchmarks/run_protocol_packing_vs_padding.py --device cuda \
        --arms protocol_pack_tok_norm,protocol_pack_seq_norm,protocol_pack_alpha_0p25,\
protocol_pack_alpha_0p5,protocol_pack_alpha_0p75,protocol_pack_const_norm \
        --out-json benchmarks/results/length_power_sweep_gpu.json \
        --out-md benchmarks/results/length_power_sweep_gpu.md \
        --part-dir benchmarks/results/parts_length_power_sweep_gpu
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from benchmarks.run_all import _query_nvidia_smi, read_cpu_info
from labfill.protocol_packing_study import (
    ALL_STUDY_ARMS,
    STUDY_ARMS,
    STUDY_CORPORA,
    STUDY_VOCAB_SIZE,
    build_cross_corpus_macro_summary,
    format_packing_study_markdown,
    load_all_study_suites,
    run_corpus_packing_study,
)

# Iso-time budget reference arm; always run so every arm set shares the published table's time budget
ISO_TIME_REF_ARM = "protocol_pack_seq_norm"


def parse_arms(spec: str | None) -> tuple[str, ...]:
    """Parse a comma-separated `--arms` value, validated against `ALL_STUDY_ARMS` (default `STUDY_ARMS`).

    `protocol_pack_seq_norm` is added when missing so the iso-time budget matches the published study.
    """
    if spec is None or not spec.strip():
        return tuple(STUDY_ARMS)
    arms: list[str] = []
    for a in (x.strip() for x in spec.split(",")):
        if not a:
            continue
        if a not in ALL_STUDY_ARMS:
            raise ValueError(f"Unknown arm {a!r}; expected a subset of {ALL_STUDY_ARMS}")
        if a not in arms:
            arms.append(a)
    if ISO_TIME_REF_ARM not in arms:
        arms.append(ISO_TIME_REF_ARM)
    return tuple(arms)


def load_cached_part(part_path: Path, arms: tuple[str, ...]) -> dict[str, Any] | None:
    """Return a cached per-corpus part only if it was produced for exactly `arms`, else `None`."""
    if not part_path.exists():
        return None
    rep = json.loads(part_path.read_text(encoding="utf-8"))
    cached = rep.get("study_arms")
    if cached is None:
        cached = [r.get("arm") for r in rep.get("arms", [])]
    if sorted(cached) != sorted(arms):
        return None
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run 3-seed Naive Padding vs Protocol-Boundary Sequence Packing training comparison."
    )
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available else cpu)")
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "open_corpora"))
    ap.add_argument(
        "--out-json",
        default=str(REPO_ROOT / "benchmarks" / "results" / "protocol_packing_vs_padding_gpu.json"),
    )
    ap.add_argument(
        "--out-md",
        default=str(REPO_ROOT / "benchmarks" / "results" / "protocol_packing_vs_padding_gpu.md"),
    )
    ap.add_argument(
        "--part-dir",
        default=str(REPO_ROOT / "benchmarks" / "results" / "parts_protocol_packing_gpu"),
        help="directory for incremental per-corpus JSON checkpoints",
    )
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seeds", default="0,1,2", help="comma-separated seed list (default: 0,1,2)")
    ap.add_argument("--pack-seq-len", type=int, default=1024)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--d-ff", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--corpora", default="all", help="comma-separated subset of STUDY_CORPORA or 'all'")
    ap.add_argument("--peak-tflops", type=float, default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument(
        "--arms",
        default=None,
        help=(
            "comma-separated arms from ALL_STUDY_ARMS (default: the 6 STUDY_ARMS); "
            "protocol_pack_seq_norm is always added as the iso-time reference"
        ),
    )
    ap.add_argument("--fresh", action="store_true", help="recompute even if per-corpus checkpoint exists")
    ap.add_argument("--smoke", action="store_true", help="fast 2-epoch 2-seed smoke run")
    args = ap.parse_args()
    try:
        arms = parse_arms(args.arms)
    except ValueError as exc:
        ap.error(str(exc))

    if args.threads and args.threads > 0:
        torch.set_num_threads(args.threads)

    dev = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    epochs = 2 if args.smoke else args.epochs
    if args.smoke and args.seeds == "0,1,2":
        seeds = [0, 1]

    selected_corpora = (
        list(STUDY_CORPORA)
        if args.corpora.strip().lower() == "all"
        else [c.strip() for c in args.corpora.split(",") if c.strip()]
    )
    for c in selected_corpora:
        if c not in STUDY_CORPORA:
            raise ValueError(f"Unknown corpus {c!r}; expected subset of {STUDY_CORPORA}")

    suites = load_all_study_suites(
        args.data_dir,
        pack_seq_len=args.pack_seq_len,
        synthetic_templates=64 if args.smoke else 240,
    )

    machine = read_cpu_info(dev)
    smi = _query_nvidia_smi() if dev.type == "cuda" else None
    if smi is not None:
        machine["nvidia_smi_telemetry"] = smi

    print(
        f"Running Protocol Packing vs Padding Study on {dev} "
        f"(GPU: {machine.get('gpu_name')}, epochs={epochs}, seeds={seeds}, pack_seq_len={args.pack_seq_len})",
        flush=True,
    )

    part_dir = Path(args.part_dir)
    part_dir.mkdir(parents=True, exist_ok=True)

    corpora_reports: list[dict[str, Any]] = []
    t_all = time.perf_counter()
    for idx, cname in enumerate(selected_corpora, start=1):
        part_path = part_dir / f"{cname}.json"
        if not args.fresh and not args.smoke:
            c_rep = load_cached_part(part_path, arms)
            if c_rep is not None:
                print(f"[{idx}/{len(selected_corpora)}] Loading cached part {part_path}...", flush=True)
                corpora_reports.append(c_rep)
                continue
            if part_path.exists():
                print(
                    f"[{idx}/{len(selected_corpora)}] Cached part {part_path} has a different arm set; recomputing",
                    flush=True,
                )

        print(f"\n[{idx}/{len(selected_corpora)}] Suite `{cname}`...", flush=True)
        t_c = time.perf_counter()
        c_rep = run_corpus_packing_study(
            suites[cname],
            seeds=seeds,
            arms=arms,
            epochs=epochs,
            pack_seq_len=args.pack_seq_len,
            lr=args.lr,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            d_ff=args.d_ff,
            device=dev,
            peak_tflops_override=args.peak_tflops,
            verbose=True,
        )
        c_rep["suite_wall_sec"] = round(time.perf_counter() - t_c, 2)
        c_rep["study_arms"] = list(arms)
        if dev.type == "cuda":
            live_smi = _query_nvidia_smi()
            if live_smi is not None:
                machine["nvidia_smi_telemetry"] = live_smi
        if not args.smoke:
            part_path.write_text(json.dumps(c_rep, indent=2) + "\n", encoding="utf-8")
        corpora_reports.append(c_rep)

    payload: dict[str, Any] = {
        "machine": machine,
        "study_config": {
            "pack_seq_len": args.pack_seq_len,
            "vocab_size": STUDY_VOCAB_SIZE,
            "n_layers": args.n_layers,
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "d_ff": args.d_ff,
            "lr": args.lr,
            "epochs": epochs,
            "seeds": seeds,
            "arms": list(arms),
            "corpora": selected_corpora,
            "split_ratios": "70/15/15_canonical_disjoint",
            "total_wall_sec": round(time.perf_counter() - t_all, 2),
        },
        "cross_corpus_macro_summary": build_cross_corpus_macro_summary(corpora_reports, arms=arms),
        "corpora": corpora_reports,
    }

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(format_packing_study_markdown(payload), encoding="utf-8")
    print(f"\nSaved JSON -> {out_json}\nSaved Markdown -> {out_md}", flush=True)


if __name__ == "__main__":
    main()
