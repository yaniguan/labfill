"""Static-shape replay of the dense batched checker (CUDA Graphs, optional ``torch.compile``).

``check_protocols_batched_dense_torch`` issues many small kernels per protocol step, so on a GPU its
time per call is dominated by launch overhead at small batch sizes. ``CheckerGraphRunner`` captures
the dense checker once for a fixed ``(B, T, C, diluent_mask)`` shape bucket into static input buffers
and replays the graph on later calls. ``CheckerGraphPool`` keeps one runner per batch-size bucket and
pads smaller batches with inert all-padding protocols.

Modes:
- ``"graph"``: CUDA Graph capture and replay (CUDA only).
- ``"compile"``: ``torch.compile`` of the dense checker (inductor with ``mode="reduce-overhead"`` on
  CUDA; ``compile_backend`` selects another backend, e.g. ``"eager"`` where no C++ compiler exists).
- ``"eager"``: the dense checker called directly; always available and used as the fallback.
- ``"auto"``: ``"graph"`` on CUDA, ``"eager"`` otherwise.

Warmup and capture call the dense checker with ``sync_free=True`` (also implied while
``torch.cuda.is_current_stream_capturing()`` is true): it skips the state re-validation and the int64
fast-path probe, the only host-device syncs in a call, and runs the exact 120-bit arithmetic; graph
replay therefore matches the eager exact path and the Python reference bit for bit.
``tests/test_checker_graph.py`` asserts on CPU that a ``sync_free`` call records no ``aten::item`` /
``aten::_local_scalar_dense`` events.
"""

from __future__ import annotations

from dataclasses import fields
from typing import Callable, Literal, Sequence

import torch
from torch import Tensor

from labfill.checker import CheckResult, check_protocols_batched_dense_torch
from labfill.protocol import LabStateBatch, ProtocolBatch

RunnerMode = Literal["auto", "graph", "compile", "eager"]

_STATE_TENSORS = ("volume", "capacity", "sealed", "frozen", "reagent_mask", "has_tip", "tip_mask")
_PROTO_TENSORS = ("op", "src", "dst", "vol", "temp", "duration", "pipette", "rpm", "pad_mask")


def _state_key(state: LabStateBatch) -> tuple[int, int, int]:
    b, c = state.volume.shape
    return int(b), int(c), int(state.diluent_mask)


def _clone_state(state: LabStateBatch) -> LabStateBatch:
    kw = {f.name: getattr(state, f.name) for f in fields(state)}
    for name in _STATE_TENSORS:
        kw[name] = kw[name].clone()
    return LabStateBatch(**kw)


def _clone_protocols(protocols: ProtocolBatch) -> ProtocolBatch:
    return ProtocolBatch(**{name: getattr(protocols, name).clone() for name in _PROTO_TENSORS})


def _clone_result(res: CheckResult) -> CheckResult:
    return CheckResult(
        ok=res.ok.clone(),
        err_code=res.err_code.clone(),
        first_err_step=res.first_err_step.clone(),
        final_state=_clone_state(res.final_state),
    )


class CheckerGraphRunner:
    """Run the dense checker for one fixed ``(B, T, C, diluent_mask)`` bucket.

    ``template_state`` / ``template_protocols`` fix the bucket shape and device; their values are
    only used to warm up and capture. Every ``run`` call copies its inputs into the static buffers.
    """

    def __init__(
        self,
        template_state: LabStateBatch,
        template_protocols: ProtocolBatch,
        *,
        mode: RunnerMode = "auto",
        warmup_iters: int = 2,
        compile_backend: str | None = None,
    ) -> None:
        dev = template_state.volume.device
        if template_protocols.op.device != dev:
            raise ValueError("state and protocols must be on the same device")
        if template_state.volume.shape[0] != template_protocols.op.shape[0]:
            raise ValueError("state and protocols batch sizes differ")
        if mode == "auto":
            mode = "graph" if dev.type == "cuda" else "eager"
        if mode == "graph" and dev.type != "cuda":
            raise RuntimeError("mode='graph' requires a CUDA device")
        if mode not in ("graph", "compile", "eager"):
            raise ValueError(f"unknown mode {mode!r}")
        self.mode: str = mode
        self.device = dev
        self.key = (*_state_key(template_state), int(template_protocols.op.shape[1]))
        self.static_state = _clone_state(template_state)
        self.static_protocols = _clone_protocols(template_protocols)
        self._fn: Callable[[LabStateBatch, ProtocolBatch], CheckResult] = check_protocols_batched_dense_torch
        self._graph: torch.cuda.CUDAGraph | None = None
        self._static_out: CheckResult | None = None
        self.replays = 0

        if mode == "compile":
            backend = compile_backend or "inductor"
            self._fn = torch.compile(
                check_protocols_batched_dense_torch,
                backend=backend,
                mode="reduce-overhead" if (dev.type == "cuda" and backend == "inductor") else None,
                dynamic=False,
            )
            for _ in range(max(1, warmup_iters)):
                self._fn(self.static_state, self.static_protocols)
        elif mode == "graph":
            side = torch.cuda.Stream(device=dev)
            side.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(side):
                # Warm up the same sync-free path that is captured (also creates cached device constants)
                for _ in range(max(1, warmup_iters)):
                    check_protocols_batched_dense_torch(self.static_state, self.static_protocols, sync_free=True)
            torch.cuda.current_stream(dev).wait_stream(side)
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._static_out = check_protocols_batched_dense_torch(
                    self.static_state, self.static_protocols, sync_free=True
                )

    def matches(self, state: LabStateBatch, protocols: ProtocolBatch) -> bool:
        return (*_state_key(state), int(protocols.op.shape[1])) == self.key and state.volume.device == self.device

    def _copy_inputs(self, state: LabStateBatch, protocols: ProtocolBatch) -> None:
        for name in _STATE_TENSORS:
            getattr(self.static_state, name).copy_(getattr(state, name))
        for name in _PROTO_TENSORS:
            getattr(self.static_protocols, name).copy_(getattr(protocols, name))

    def run(self, state: LabStateBatch, protocols: ProtocolBatch) -> CheckResult:
        """Check ``protocols`` from ``state``; results are fresh tensors safe to keep across calls."""
        if not self.matches(state, protocols):
            raise ValueError(
                f"input bucket {(*_state_key(state), int(protocols.op.shape[1]))} != runner bucket {self.key}"
            )
        if self.mode == "eager":
            return check_protocols_batched_dense_torch(state, protocols)
        self._copy_inputs(state, protocols)
        if self.mode == "compile":
            return _clone_result(self._fn(self.static_state, self.static_protocols))
        assert self._graph is not None and self._static_out is not None
        self._graph.replay()
        self.replays += 1
        return _clone_result(self._static_out)


def pad_batch(
    state: LabStateBatch, protocols: ProtocolBatch, target_b: int
) -> tuple[LabStateBatch, ProtocolBatch]:
    """Pad ``B`` rows up to ``target_b`` with zero-capacity containers and all-padding protocols."""
    b, c = state.volume.shape
    t = protocols.op.shape[1]
    if target_b < b:
        raise ValueError(f"target_b={target_b} < batch size {b}")
    if target_b == b:
        return state, protocols
    extra = target_b - b
    dev = state.volume.device

    def _cat(x: Tensor, shape: Sequence[int]) -> Tensor:
        return torch.cat([x, torch.zeros(tuple(shape), dtype=x.dtype, device=dev)], dim=0)

    st = LabStateBatch(
        volume=_cat(state.volume, (extra, c)),
        capacity=_cat(state.capacity, (extra, c)),
        sealed=_cat(state.sealed, (extra, c)),
        frozen=_cat(state.frozen, (extra, c)),
        reagent_mask=_cat(state.reagent_mask, (extra, c)),
        has_tip=_cat(state.has_tip, (extra,)),
        tip_mask=_cat(state.tip_mask, (extra,)),
        diluent_mask=state.diluent_mask,
    )
    kw = {name: _cat(getattr(protocols, name), (extra, t)) for name in _PROTO_TENSORS if name != "pad_mask"}
    kw["pad_mask"] = torch.cat(
        [protocols.pad_mask, torch.ones((extra, t), dtype=torch.bool, device=dev)], dim=0
    )
    return st, ProtocolBatch(**kw)


def _slice_result(res: CheckResult, b: int) -> CheckResult:
    fs = res.final_state
    kw = {f.name: getattr(fs, f.name) for f in fields(fs)}
    for name in _STATE_TENSORS:
        kw[name] = kw[name][:b]
    return CheckResult(
        ok=res.ok[:b], err_code=res.err_code[:b], first_err_step=res.first_err_step[:b], final_state=LabStateBatch(**kw)
    )


class CheckerGraphPool:
    """One ``CheckerGraphRunner`` per batch-size bucket; smaller batches are padded up.

    Runners are built lazily on first use of a ``(bucket, T, C, diluent_mask)`` key. Batches larger
    than the largest bucket fall back to the eager dense checker.
    """

    def __init__(self, buckets: Sequence[int] = (1, 64, 1024), *, mode: RunnerMode = "auto") -> None:
        if not buckets or any(int(x) <= 0 for x in buckets):
            raise ValueError("buckets must be positive")
        self.buckets = tuple(sorted(int(x) for x in buckets))
        self.mode = mode
        self.runners: dict[tuple[int, int, int, int], CheckerGraphRunner] = {}

    def bucket_for(self, b: int) -> int | None:
        return next((x for x in self.buckets if x >= b), None)

    def run(self, state: LabStateBatch, protocols: ProtocolBatch) -> CheckResult:
        b = int(state.volume.shape[0])
        bucket = self.bucket_for(b)
        if bucket is None or b == 0:
            return check_protocols_batched_dense_torch(state, protocols)
        st, pr = pad_batch(state, protocols, bucket)
        key = (*_state_key(st), int(pr.op.shape[1]))
        runner = self.runners.get(key)
        if runner is None:
            runner = CheckerGraphRunner(st, pr, mode=self.mode)
            self.runners[key] = runner
        return _slice_result(runner.run(st, pr), b)


__all__ = ["CheckerGraphPool", "CheckerGraphRunner", "RunnerMode", "pad_batch"]
