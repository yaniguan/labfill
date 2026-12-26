"""Eager vs CUDA Graph vs compiled dense checker, plus the CPU CSR path (#46).

For each batch size B in {1, 64, 1024, 16384} at T=24 this reports milliseconds per call for:
- ``python_ms``: plain-Python reference loop (``check_protocols_python_lists``);
- ``cpu_csr_ms``: CPU active-cohort CSR path (``check_protocols_batched`` on CPU, NumPy);
- ``dense_eager_ms``: ``check_protocols_batched_dense_torch`` on the benchmark device;
- ``dense_graph_ms``: CUDA Graph replay through ``CheckerGraphRunner`` (CUDA only, else null);
- ``dense_compiled_ms``: ``torch.compile`` variant (CUDA only unless ``--compile-cpu``, else null).

It also profiles one dense-checker call at B=1 and B=1024 and records the number of aten operator
calls (on CUDA each one is roughly one kernel launch) and host-device syncs (``aten::item`` /
``aten::_local_scalar_dense``), both for the default call and the ``sync_free=True`` call that graph
capture uses (``<B>_sync_free``). On CUDA, ``<B>_graph_replay`` records the kernel and graph launches
of one ``CheckerGraphRunner.run`` call. Every timed variant is checked for exact ``err_code`` and
``first_err_step`` parity against the Python reference before timing.

Usage:
    python benchmarks/run_checker_graph.py                     # writes benchmarks/results/checker_graph_<device>.json
    python benchmarks/run_checker_graph.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from labfill.checker import (  # noqa: E402
    check_protocols_batched,
    check_protocols_batched_dense_torch,
    check_protocols_python_lists,
    export_python_inputs,
)
from labfill.checker_graph import CheckerGraphRunner  # noqa: E402
from labfill.protocol import make_random_protocols  # noqa: E402

BATCH_SIZES = (1, 64, 1024, 16384)


def _time_ms(fn: Callable[[], Any], dev: torch.device, repeats: int) -> float:
    fn()
    times = []
    for _ in range(repeats):
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        fn()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(statistics.median(times), 3)


def _profile_ops(st, pr, *, sync_free: bool = False) -> dict[str, int]:
    from torch.profiler import ProfilerActivity, profile

    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if st.volume.device.type == "cuda" else [])
    check_protocols_batched_dense_torch(st, pr, sync_free=sync_free)
    with profile(activities=acts) as prof:
        check_protocols_batched_dense_torch(st, pr, sync_free=sync_free)
    ev = prof.key_averages()
    aten = sum(e.count for e in ev if e.key.startswith("aten::"))
    syncs = sum(e.count for e in ev if e.key in ("aten::item", "aten::_local_scalar_dense"))
    out = {"aten_op_calls": int(aten), "host_syncs": int(syncs)}
    if st.volume.device.type == "cuda":
        out["cuda_kernel_launches"] = int(sum(e.count for e in ev if e.key.startswith("cudaLaunchKernel")))
    return out


def _profile_graph_replay(runner: CheckerGraphRunner, st, pr) -> dict[str, int]:
    """Kernel launches and graph launches issued by one ``CheckerGraphRunner.run`` call."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        runner.run(st, pr)
        torch.cuda.synchronize(st.volume.device)
    ev = prof.key_averages()
    return {
        "cuda_kernel_launches": int(sum(e.count for e in ev if e.key.startswith("cudaLaunchKernel"))),
        "cuda_graph_launches": int(sum(e.count for e in ev if e.key == "cudaGraphLaunch")),
    }


def _parity(res, ref) -> bool:
    oks, errs, steps, _ = ref
    return res.err_code.tolist() == list(errs) and res.first_err_step.tolist() == list(steps)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--max-dense-cpu-b", type=int, default=16384)
    ap.add_argument("--compile-cpu", action="store_true", help="also time torch.compile (inductor) on CPU")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    dev = torch.device(args.device)
    out_path = args.out or REPO_ROOT / "benchmarks" / "results" / f"checker_graph_{dev.type}.json"

    rows = []
    profiles = {}
    for b in BATCH_SIZES:
        st_cpu, pr_cpu = make_random_protocols(b, max_steps=24, error_prob=0.5, seed=100 + b)
        py_in = export_python_inputs(st_cpu, pr_cpu)
        ref = check_protocols_python_lists(py_in)
        st, pr = make_random_protocols(b, max_steps=24, error_prob=0.5, seed=100 + b, device=dev)
        row: dict[str, Any] = {"batch_size": b, "max_steps": 24}
        reps = min(3, args.repeats) if b == 16384 else args.repeats
        row["python_ms"] = _time_ms(lambda py_in=py_in: check_protocols_python_lists(py_in), torch.device("cpu"), reps)
        csr = check_protocols_batched(st_cpu, pr_cpu)
        row["cpu_csr_parity"] = _parity(csr, ref)
        row["cpu_csr_ms"] = _time_ms(lambda s=st_cpu, p=pr_cpu: check_protocols_batched(s, p), torch.device("cpu"), reps)
        if dev.type == "cuda" or b <= args.max_dense_cpu_b:
            dense = check_protocols_batched_dense_torch(st, pr)
            row["dense_eager_parity"] = _parity(dense, ref)
            row["dense_eager_ms"] = _time_ms(lambda s=st, p=pr: check_protocols_batched_dense_torch(s, p), dev, reps)
        row["dense_graph_ms"] = None
        row["dense_compiled_ms"] = None
        if dev.type == "cuda":
            g = CheckerGraphRunner(st, pr, mode="graph")
            row["dense_graph_parity"] = _parity(g.run(st, pr), ref)
            row["dense_graph_ms"] = _time_ms(lambda g=g, s=st, p=pr: g.run(s, p), dev, reps)
        if dev.type == "cuda" or args.compile_cpu:
            c = CheckerGraphRunner(st, pr, mode="compile")
            row["dense_compiled_parity"] = _parity(c.run(st, pr), ref)
            row["dense_compiled_ms"] = _time_ms(lambda c=c, s=st, p=pr: c.run(s, p), dev, reps)
        if b in (1, 1024):
            profiles[str(b)] = _profile_ops(st, pr)
            profiles[f"{b}_sync_free"] = _profile_ops(st, pr, sync_free=True)
            if dev.type == "cuda":
                profiles[f"{b}_graph_replay"] = _profile_graph_replay(g, st, pr)
        rows.append(row)
        print(json.dumps(row))

    report = {
        "benchmark": "dense_checker_graph_replay",
        "device": str(dev),
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
        },
        "rows": rows,
        "dense_call_profile": profiles,
        "baseline_gpu_eager_ms": {"1": 112.974, "1024": 114.663, "source": "benchmarks/results/parts_gpu/recipe1_validation.json"},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(profiles))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
