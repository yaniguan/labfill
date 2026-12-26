"""Plate-fill and serial-dilution DAG compiler, shorthand LLM parser, and formal verifier.

Compiles 96-well plate pre-fills, reagent stock dispenses, and multi-row serial dilutions
into the canonical ``autolab-protocol-dag/v1`` DAG representation, verifies topological rank
certificates, exact integer-nanoliter volume and rational picomole/nanomole solute conservation,
well ``[dead_volume_nl, max_volume_nl]`` bounds, and Bernstein confluence across parallelizable
rows, and lowers verified DAGs into batched 8-channel PyTorch tensor wavefronts, ``ProtocolBatch``,
``CSRProtocolBatch``, ``StepDAGProblem``, and segment-tree packed ``FastPackedCSR`` buffers.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import heapq
import json
import math
import os
import random
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from torch import Tensor

from labfill.checker import CSRProtocolBatch, check_protocols_batched
from labfill.fast_packer import (
    CSRPackWorkspace,
    FastPackedCSR,
    pack_bfd_segment_tree,
    pack_ff_segment_tree,
    pack_ffd_segment_tree,
)
from labfill.planner import StepDAGProblem
from labfill.plate import (
    NUM_WELLS_96,
    PLATE_COLS,
    PLATE_ROWS,
    index_of_well,
    well_of_index,
)
from labfill.protocol import (
    OP_DROP_TIP,
    OP_INCUBATE,
    OP_MIX,
    OP_NOOP,
    OP_PICK_TIP,
    OP_TRANSFER,
    PIP_NONE,
    PIP_P2,
    PIP_P20,
    PIP_P200,
    PIP_P1000,
    PIPETTE_RANGES_TENTHS_UL,
    LabStateBatch,
    ProtocolBatch,
    default_device,
    pick_pipette_for_vol,
)


def _resolve_llm_model(model: "str | None") -> str:
    """Return the explicit model name, else ``$LLM_MODEL``; no vendor model is assumed."""
    resolved = model or os.environ.get("LLM_MODEL")
    if not resolved:
        raise ValueError(
            "No LLM model configured: pass model=... or set the LLM_MODEL environment variable."
        )
    return resolved


PROTOCOL_DAG_SCHEMA_VERSION = "autolab-protocol-dag/v1"
NL_PER_UL = 1_000
NL_PER_TENTH_UL = 100
NL_PER_ML = 1_000_000
PMOL_PER_NMOL = 1_000

DEFAULT_WELL_CAPACITY_NL = 300_000       # 300.0 uL standard 96-well microplate well
DEFAULT_WELL_DEAD_VOLUME_NL = 5_000      # 5.0 uL minimum residual well dead volume
DEFAULT_RESERVOIR_CAPACITY_NL = 10_000_000  # 10,000.0 uL (10.0 mL) reagent trough
DEFAULT_RESERVOIR_DEAD_VOLUME_NL = 100_000  # 100.0 uL trough dead volume
DEFAULT_STOCK_CAPACITY_NL = 5_000_000    # 5,000.0 uL (5.0 mL) stock tube
DEFAULT_STOCK_DEAD_VOLUME_NL = 20_000    # 20.0 uL stock tube dead volume
DEFAULT_WASTE_CAPACITY_NL = 10_000_000   # 10,000.0 uL liquid waste trough

PIPETTE_RANGES_NL: dict[int, tuple[int, int]] = {
    pip_id: (lo * NL_PER_TENTH_UL, hi * NL_PER_TENTH_UL)
    for pip_id, (lo, hi) in PIPETTE_RANGES_TENTHS_UL.items()
}

VALID_DAG_OPS = frozenset(
    {
        "prefill_diluent",
        "load_stock",
        "dispense_reagent",
        "transfer",
        "mix",
        "discard",
        "incubate",
    }
)

VOLUMETRIC_DAG_OPS = frozenset(
    {
        "prefill_diluent",
        "load_stock",
        "dispense_reagent",
        "transfer",
        "mix",
        "discard",
    }
)

VALID_EDGE_KINDS = frozenset(
    {
        "RAW",
        "WAR",
        "WAW",
        "MIX_BEFORE_XFER",
        "XFER_BEFORE_MIX",
        "PREFILL_BEFORE_MIX",
        "MIX_BEFORE_DISCARD",
        "BARRIER",
        "DISCOURSE_ORDER",
    }
)

_DILUENT_KEYWORDS = frozenset(
    {
        "pbs",
        "buffer",
        "diluent",
        "water",
        "h2o",
        "ddh2o",
        "nuclease-free water",
        "saline",
        "media",
        "medium",
        "tris",
        "hepes",
        "dmso_diluent",
    }
)

_VAGUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\ba\s+splash\b", re.IGNORECASE),
    re.compile(r"\bsplash\s+of\b", re.IGNORECASE),
    re.compile(r"\ba\s+drop\s+of\b", re.IGNORECASE),
    re.compile(r"\b(?:a\s+few|several)\s+drops(?:\s+of)?\b", re.IGNORECASE),
    re.compile(r"\ba\s+pinch(?:\s+of)?\b", re.IGNORECASE),
    re.compile(r"\ba\s+dash(?:\s+of)?\b", re.IGNORECASE),
    re.compile(r"\ba\s+dab(?:\s+of)?\b", re.IGNORECASE),
    re.compile(r"\ba\s+scoop(?:\s+of)?\b", re.IGNORECASE),
    re.compile(r"\ba\s+spatula\s+tip(?:\s+of)?\b", re.IGNORECASE),
    re.compile(r"\b(?:generous|liberal|small|tiny|minimal|trace)\s+amount(?:\s+of)?\b", re.IGNORECASE),
    re.compile(r"\benough\s+to\s+(?:cover|submerge)\b", re.IGNORECASE),
    re.compile(r"\bto\s+taste\b", re.IGNORECASE),
    re.compile(r"\bas\s+(?:needed|required)\b", re.IGNORECASE),
    re.compile(r"\bq\.?s\.?\b", re.IGNORECASE),
    re.compile(r"\bunmeasured\b", re.IGNORECASE),
    re.compile(r"\ba\s+bit\s+of\b", re.IGNORECASE),
    re.compile(r"\ba\s+little\b", re.IGNORECASE),
    re.compile(r"\bsome\s+(?:buffer|pbs|dmso|stock|water|reagent|compound|diluent|solvent)\b", re.IGNORECASE),
    re.compile(r"\bsomehow\b", re.IGNORECASE),
    re.compile(r"\bbriefly\b", re.IGNORECASE),
    re.compile(r"\bfor\s+a\s+while\b", re.IGNORECASE),
    re.compile(r"\buncharted|unspecified|unknown\s+(?:volume|concentration|amount)\b", re.IGNORECASE),
    re.compile(r"\barbitrary\b", re.IGNORECASE),
)


class AmbiguousDilutionSpecError(ValueError):
    """Raised when shorthand protocol text contains vague or underspecified quantities."""


class PlateDAGVerificationError(ValueError):
    """Raised when a compiled ``ProtocolDAG`` fails formal verification after CEGAR repair."""

    def __init__(self, report: PlateDAGVerificationReport) -> None:
        self.report = report
        codes = ", ".join(v.code for v in report.violations) or "UNKNOWN"
        details = "; ".join(f"{v.code}: {v.message}" for v in report.violations[:4])
        super().__init__(f"ProtocolDAG verification failed ({codes}): {details}")


def ul_to_nl(microliters: float | int | str | Decimal) -> int:
    """Convert microliters to exact integer nanoliters (``1 uL = 1,000 nL``)."""
    try:
        dec = Decimal(str(microliters))
    except InvalidOperation as exc:
        raise ValueError(f"Invalid microliter value: {microliters!r}") from exc
    nl_dec = dec * Decimal(NL_PER_UL)
    if nl_dec != nl_dec.to_integral_value():
        raise ValueError(f"Volume {microliters!r} uL is not an exact integer nanoliter quantity")
    return int(nl_dec)


def nl_to_ul(volume_nl: int) -> float:
    """Convert integer nanoliters to microliters."""
    return float(volume_nl) / float(NL_PER_UL)


def parse_volume_to_nl(amount_str: str, unit_str: str) -> int:
    """Convert a parsed ``(amount, unit)`` pair into exact integer nanoliters."""
    try:
        dec = Decimal(amount_str.strip())
    except InvalidOperation as exc:
        raise AmbiguousDilutionSpecError(f"Invalid numeric volume {amount_str!r}") from exc
    if dec <= 0:
        raise AmbiguousDilutionSpecError(f"Volume must be positive, got {amount_str!r} {unit_str!r}")

    u = unit_str.strip().replace("\u00b5", "u").replace("\u03bc", "u").lower()
    if u == "nl":
        scale = Decimal(1)
    elif u == "ul":
        scale = Decimal(NL_PER_UL)
    elif u == "ml":
        scale = Decimal(NL_PER_ML)
    elif u == "l":
        scale = Decimal(1_000_000_000)
    else:
        raise AmbiguousDilutionSpecError(f"Unsupported volume unit: {unit_str!r}")

    nl_dec = dec * scale
    if nl_dec != nl_dec.to_integral_value():
        raise AmbiguousDilutionSpecError(
            f"Volume {amount_str} {unit_str} ({nl_dec} nL) does not map to an integer nanoliter"
        )
    return int(nl_dec)


def parse_conc_to_mM(amount_str: str, unit_str: str) -> Fraction:
    """Convert a parsed ``(amount, unit)`` concentration into exact rational millimolar (``mM``)."""
    try:
        dec = Decimal(amount_str.strip())
    except InvalidOperation as exc:
        raise AmbiguousDilutionSpecError(f"Invalid numeric concentration {amount_str!r}") from exc
    if dec < 0:
        raise AmbiguousDilutionSpecError(f"Concentration must be >= 0, got {amount_str!r} {unit_str!r}")

    u = unit_str.strip().replace("\u00b5", "u").replace("\u03bc", "u")
    base = Fraction(dec)
    if u == "M":
        return base * 1_000
    if u == "mM":
        return base
    if u in ("uM", "um"):
        return base / 1_000
    if u in ("nM", "nm"):
        return base / 1_000_000
    if u.lower() == "mm":
        return base
    if u.lower() == "x":
        return base
    raise AmbiguousDilutionSpecError(f"Unsupported concentration unit: {unit_str!r}")


def volume_conc_to_pmol_exact(volume_nl: int, conc_mM: float | int | str | Decimal | Fraction) -> Fraction:
    """Compute exact rational picomoles from ``volume_nl`` and ``conc_mM`` (``1 nL * 1 mM = 1 pmol``)."""
    if isinstance(conc_mM, Fraction):
        c_frac = conc_mM
    elif isinstance(conc_mM, Decimal):
        c_frac = Fraction(conc_mM)
    else:
        c_frac = Fraction(Decimal(str(conc_mM)))
    return Fraction(int(volume_nl)) * c_frac


def pick_pipette_for_nl(volume_nl: int) -> int:
    """Select the smallest LabLean pipette covering ``volume_nl`` nanoliters."""
    if volume_nl <= 0:
        return PIP_NONE
    for pip_id in (PIP_P2, PIP_P20, PIP_P200, PIP_P1000):
        lo_nl, hi_nl = PIPETTE_RANGES_NL[pip_id]
        if lo_nl <= volume_nl <= hi_nl:
            return pip_id
    return PIP_NONE


def is_plate_well(container_id: str) -> bool:
    """Return True iff ``container_id`` is a valid 96-well plate coordinate ``A1..H12``."""
    s = container_id.strip().upper()
    if len(s) < 2 or len(s) > 3 or not ("A" <= s[0] <= "H") or not s[1:].isdigit():
        return False
    col = int(s[1:])
    return 1 <= col <= PLATE_COLS


def canonical_well(label: str) -> str:
    """Normalize ``'a01'`` or ``'A1'`` to canonical ``'A1'..'H12'``."""
    idx = index_of_well(label)
    return well_of_index(idx)


def expand_well_range(expr: str) -> list[str]:
    """Expand 96-well expressions such as ``'A1:A6'``, ``'A1:H6'``, or ``'rows A-D columns 1-8'``."""
    s = expr.strip()
    if not s:
        raise AmbiguousDilutionSpecError("Empty well specification")

    rc_match = re.fullmatch(
        r"rows?\s+([A-Ha-h])(?:\s*(?:[-:.]{1,2}|to|through)\s*([A-Ha-h]))?"
        r"(?:\s*,?\s*col(?:umn)?s?\s+(\d{1,2})(?:\s*(?:[-:.]{1,2}|to|through)\s*(\d{1,2}))?)?",
        s,
        flags=re.IGNORECASE,
    )
    if rc_match:
        r0 = ord(rc_match.group(1).upper()) - ord("A")
        r1 = ord((rc_match.group(2) or rc_match.group(1)).upper()) - ord("A")
        c0 = int(rc_match.group(3) or "1")
        c1 = int(rc_match.group(4) or (rc_match.group(3) or "12"))
        if r0 > r1 or not (0 <= r0 < PLATE_ROWS and 0 <= r1 < PLATE_ROWS):
            raise AmbiguousDilutionSpecError(f"Invalid row range in {expr!r}")
        if c0 > c1 or not (1 <= c0 <= PLATE_COLS and 1 <= c1 <= PLATE_COLS):
            raise AmbiguousDilutionSpecError(f"Invalid column range in {expr!r}")
        return [f"{chr(ord('A') + r)}{c}" for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]

    col_only = re.fullmatch(
        r"col(?:umn)?s?\s+(\d{1,2})(?:\s*(?:[-:.]{1,2}|to|through)\s*(\d{1,2}))?"
        r"(?:\s*,?\s*rows?\s+([A-Ha-h])(?:\s*(?:[-:.]{1,2}|to|through)\s*([A-Ha-h]))?)?",
        s,
        flags=re.IGNORECASE,
    )
    if col_only:
        c0 = int(col_only.group(1))
        c1 = int(col_only.group(2) or col_only.group(1))
        r0 = ord((col_only.group(3) or "A").upper()) - ord("A")
        r1 = ord((col_only.group(4) or (col_only.group(3) or "H")).upper()) - ord("A")
        if c0 > c1 or not (1 <= c0 <= PLATE_COLS and 1 <= c1 <= PLATE_COLS):
            raise AmbiguousDilutionSpecError(f"Invalid column range in {expr!r}")
        if r0 > r1 or not (0 <= r0 < PLATE_ROWS and 0 <= r1 < PLATE_ROWS):
            raise AmbiguousDilutionSpecError(f"Invalid row range in {expr!r}")
        return [f"{chr(ord('A') + r)}{c}" for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]

    rect_match = re.fullmatch(
        r"(?:from\s+|across\s+)?([A-Ha-h]\d{1,2})\s*(?::|\.\.|-|to|through)\s*([A-Ha-h]\d{1,2})",
        s,
        flags=re.IGNORECASE,
    )
    if rect_match:
        w0 = canonical_well(rect_match.group(1))
        w1 = canonical_well(rect_match.group(2))
        r0, c0 = ord(w0[0]) - ord("A"), int(w0[1:])
        r1, c1 = ord(w1[0]) - ord("A"), int(w1[1:])
        if r0 > r1 or c0 > c1:
            raise AmbiguousDilutionSpecError(f"Reversed well range {expr!r}; expected top-left to bottom-right")
        return [f"{chr(ord('A') + r)}{c}" for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]

    if "," in s:
        out: list[str] = []
        seen: set[str] = set()
        for part in s.split(","):
            part_clean = re.sub(r"^\s*and\s+", "", part.strip(), flags=re.IGNORECASE)
            if part_clean:
                for w in expand_well_range(part_clean):
                    if w not in seen:
                        seen.add(w)
                        out.append(w)
        if out:
            return out

    return [canonical_well(s)]


def group_wells_by_row(wells: Sequence[str]) -> dict[str, list[str]]:
    """Group canonical wells by row letter ``'A'..'H'``, sorted by ascending column."""
    grouped: dict[str, list[str]] = {}
    for w in wells:
        cw = canonical_well(w)
        grouped.setdefault(cw[0], []).append(cw)
    for r in grouped:
        grouped[r].sort(key=lambda x: int(x[1:]))
    return dict(sorted(grouped.items(), key=lambda kv: kv[0]))


# ---------------------------------------------------------------------------
# High-level Plate-Fill & Serial-Dilution Specification Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlateFillSpec:
    """Upstream diluent pre-fill or reagent stock dispense across one or more target wells."""

    wells: tuple[str, ...]
    volume_nl: int
    source_id: str
    conc_mM: float = 0.0
    is_diluent: bool = True
    mix_cycles: int = 0
    mix_volume_nl: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "wells": list(self.wells),
            "volume_nl": self.volume_nl,
            "source_id": self.source_id,
            "conc_mM": self.conc_mM,
            "is_diluent": self.is_diluent,
            "mix_cycles": self.mix_cycles,
            "mix_volume_nl": self.mix_volume_nl,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PlateFillSpec:
        raw_wells = data.get("wells", [])
        if isinstance(raw_wells, str):
            wells = tuple(expand_well_range(raw_wells))
        else:
            wells_acc: list[str] = []
            for item in raw_wells:
                wells_acc.extend(expand_well_range(str(item)))
            wells = tuple(wells_acc)
        return cls(
            wells=wells,
            volume_nl=int(data["volume_nl"]),
            source_id=str(data["source_id"]),
            conc_mM=float(data.get("conc_mM", 0.0)),
            is_diluent=bool(data.get("is_diluent", float(data.get("conc_mM", 0.0)) == 0.0)),
            mix_cycles=int(data.get("mix_cycles", 0)),
            mix_volume_nl=int(data.get("mix_volume_nl", 0)),
        )


@dataclass(frozen=True)
class SerialDilutionSeries:
    """Single-row or ordered-well geometric serial dilution chain ``wells[0] -> ... -> wells[-1]``."""

    series_id: str
    wells: tuple[str, ...]
    fold_factor: float
    transfer_volume_nl: int
    mix_cycles: int = 3
    mix_volume_nl: int = 0
    discard_final_volume_nl: int = 0
    waste_id: str = "waste"
    initial_mix_cycles: int = 0
    starting_conc_mM: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "series_id": self.series_id,
            "wells": list(self.wells),
            "fold_factor": self.fold_factor,
            "transfer_volume_nl": self.transfer_volume_nl,
            "mix_cycles": self.mix_cycles,
            "mix_volume_nl": self.mix_volume_nl,
            "discard_final_volume_nl": self.discard_final_volume_nl,
            "waste_id": self.waste_id,
            "initial_mix_cycles": self.initial_mix_cycles,
            "starting_conc_mM": self.starting_conc_mM,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SerialDilutionSeries:
        raw_wells = data["wells"]
        wells = tuple(expand_well_range(raw_wells)) if isinstance(raw_wells, str) else tuple(
            canonical_well(str(w)) for w in raw_wells
        )
        xfer_nl = int(data["transfer_volume_nl"])
        mix_nl = int(data.get("mix_volume_nl", 0)) or xfer_nl
        return cls(
            series_id=str(data.get("series_id", f"series_{wells[0]}_{wells[-1]}" if wells else "series")),
            wells=wells,
            fold_factor=float(data["fold_factor"]),
            transfer_volume_nl=xfer_nl,
            mix_cycles=int(data.get("mix_cycles", 3)),
            mix_volume_nl=mix_nl,
            discard_final_volume_nl=int(data.get("discard_final_volume_nl", 0)),
            waste_id=str(data.get("waste_id", "waste")),
            initial_mix_cycles=int(data.get("initial_mix_cycles", 0)),
            starting_conc_mM=(
                float(data["starting_conc_mM"]) if data.get("starting_conc_mM") is not None else None
            ),
        )


@dataclass(frozen=True)
class PlateDilutionPlan:
    """Structured plate-fill and multi-row serial-dilution specification."""

    protocol_id: str = "plate_serial_dilution"
    fills: tuple[PlateFillSpec, ...] = ()
    series: tuple[SerialDilutionSeries, ...] = ()
    well_capacity_nl: int = DEFAULT_WELL_CAPACITY_NL
    well_dead_volume_nl: int = DEFAULT_WELL_DEAD_VOLUME_NL
    reservoir_volumes_nl: Mapping[str, int] = field(default_factory=dict)
    reservoir_capacities_nl: Mapping[str, int] = field(default_factory=dict)
    reservoir_dead_volumes_nl: Mapping[str, int] = field(default_factory=dict)
    reservoir_conc_mM: Mapping[str, float] = field(default_factory=dict)
    incubate_temp_c: float | None = None
    incubate_duration_s: int = 0
    ambient_temp_c: float = 25.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_id": self.protocol_id,
            "fills": [f.to_dict() for f in self.fills],
            "series": [s.to_dict() for s in self.series],
            "well_capacity_nl": self.well_capacity_nl,
            "well_dead_volume_nl": self.well_dead_volume_nl,
            "reservoir_volumes_nl": dict(self.reservoir_volumes_nl),
            "reservoir_capacities_nl": dict(self.reservoir_capacities_nl),
            "reservoir_dead_volumes_nl": dict(self.reservoir_dead_volumes_nl),
            "reservoir_conc_mM": dict(self.reservoir_conc_mM),
            "incubate_temp_c": self.incubate_temp_c,
            "incubate_duration_s": self.incubate_duration_s,
            "ambient_temp_c": self.ambient_temp_c,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PlateDilutionPlan:
        return cls(
            protocol_id=str(data.get("protocol_id", "plate_serial_dilution")),
            fills=tuple(PlateFillSpec.from_dict(x) for x in data.get("fills", [])),
            series=tuple(SerialDilutionSeries.from_dict(x) for x in data.get("series", [])),
            well_capacity_nl=int(data.get("well_capacity_nl", DEFAULT_WELL_CAPACITY_NL)),
            well_dead_volume_nl=int(data.get("well_dead_volume_nl", DEFAULT_WELL_DEAD_VOLUME_NL)),
            reservoir_volumes_nl={str(k): int(v) for k, v in data.get("reservoir_volumes_nl", {}).items()},
            reservoir_capacities_nl={str(k): int(v) for k, v in data.get("reservoir_capacities_nl", {}).items()},
            reservoir_dead_volumes_nl={str(k): int(v) for k, v in data.get("reservoir_dead_volumes_nl", {}).items()},
            reservoir_conc_mM={str(k): float(v) for k, v in data.get("reservoir_conc_mM", {}).items()},
            incubate_temp_c=(
                float(data["incubate_temp_c"]) if data.get("incubate_temp_c") is not None else None
            ),
            incubate_duration_s=int(data.get("incubate_duration_s", 0)),
            ambient_temp_c=float(data.get("ambient_temp_c", 25.0)),
        )


# ---------------------------------------------------------------------------
# Canonical autolab-protocol-dag/v1 Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProtocolStepNode:
    """Single atomic liquid-handling or plate operation in ``autolab-protocol-dag/v1``."""

    node_id: str
    step_index: int
    op: str
    src: str | None = None
    dst: str | None = None
    volume_nl: int = 0
    mix_cycles: int = 0
    mix_volume_nl: int = 0
    pipette_id: int = PIP_NONE
    tip_group: str = ""
    channel_lane: int | None = None
    temp_c: float | None = None
    duration_s: float = 1.0
    reads_resources: tuple[str, ...] = ()
    writes_resources: tuple[str, ...] = ()
    volume_deltas_nl: Mapping[str, int] = field(default_factory=dict)
    declared_solute_deltas_pmol: Mapping[str, float] | None = None
    expected_post_conc_mM: float | None = None
    series_id: str | None = None
    series_step_k: int | None = None
    fold_factor: float | None = None
    topological_rank: int = 0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "node_id": self.node_id,
            "step_index": self.step_index,
            "op": self.op,
            "src": self.src,
            "dst": self.dst,
            "volume_nl": self.volume_nl,
            "mix_cycles": self.mix_cycles,
            "mix_volume_nl": self.mix_volume_nl,
            "pipette_id": self.pipette_id,
            "tip_group": self.tip_group,
            "channel_lane": self.channel_lane,
            "temp_c": self.temp_c,
            "duration_s": self.duration_s,
            "reads_resources": list(self.reads_resources),
            "writes_resources": list(self.writes_resources),
            "volume_deltas_nl": dict(self.volume_deltas_nl),
            "expected_post_conc_mM": self.expected_post_conc_mM,
            "series_id": self.series_id,
            "series_step_k": self.series_step_k,
            "fold_factor": self.fold_factor,
            "topological_rank": self.topological_rank,
        }
        if self.declared_solute_deltas_pmol is not None:
            out["declared_solute_deltas_pmol"] = dict(self.declared_solute_deltas_pmol)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProtocolStepNode:
        decl_sol = data.get("declared_solute_deltas_pmol")
        return cls(
            node_id=str(data["node_id"]),
            step_index=int(data["step_index"]),
            op=str(data["op"]),
            src=str(data["src"]) if data.get("src") is not None else None,
            dst=str(data["dst"]) if data.get("dst") is not None else None,
            volume_nl=int(data.get("volume_nl", 0)),
            mix_cycles=int(data.get("mix_cycles", 0)),
            mix_volume_nl=int(data.get("mix_volume_nl", 0)),
            pipette_id=int(data.get("pipette_id", PIP_NONE)),
            tip_group=str(data.get("tip_group", "")),
            channel_lane=int(data["channel_lane"]) if data.get("channel_lane") is not None else None,
            temp_c=float(data["temp_c"]) if data.get("temp_c") is not None else None,
            duration_s=float(data.get("duration_s", 1.0)),
            reads_resources=tuple(str(r) for r in data.get("reads_resources", [])),
            writes_resources=tuple(str(r) for r in data.get("writes_resources", [])),
            volume_deltas_nl={str(k): int(v) for k, v in data.get("volume_deltas_nl", {}).items()},
            declared_solute_deltas_pmol=(
                {str(k): float(v) for k, v in decl_sol.items()} if decl_sol is not None else None
            ),
            expected_post_conc_mM=(
                float(data["expected_post_conc_mM"])
                if data.get("expected_post_conc_mM") is not None
                else None
            ),
            series_id=str(data["series_id"]) if data.get("series_id") is not None else None,
            series_step_k=int(data["series_step_k"]) if data.get("series_step_k") is not None else None,
            fold_factor=float(data["fold_factor"]) if data.get("fold_factor") is not None else None,
            topological_rank=int(data.get("topological_rank", 0)),
        )


@dataclass(frozen=True)
class DependencyEdge:
    """Directed causal dependency ``src -> dst`` in ``autolab-protocol-dag/v1``."""

    src: str
    dst: str
    kind: str
    resource: str
    min_lag_s: float = 0.0
    max_lag_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "src": self.src,
            "dst": self.dst,
            "kind": self.kind,
            "resource": self.resource,
            "min_lag_s": self.min_lag_s,
            "max_lag_s": self.max_lag_s,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DependencyEdge:
        return cls(
            src=str(data["src"]),
            dst=str(data["dst"]),
            kind=str(data.get("kind", "RAW")),
            resource=str(data.get("resource", "")),
            min_lag_s=float(data.get("min_lag_s", 0.0)),
            max_lag_s=float(data["max_lag_s"]) if data.get("max_lag_s") is not None else None,
        )


@dataclass
class TensorWavefrontPlan:
    """Batched 8-channel / GPU tensorized wavefront lowering of a ``ProtocolDAG``."""

    num_wavefronts: int
    max_width: int
    container_names: tuple[str, ...]
    container_index: dict[str, int]
    op: Tensor               # (D, W_max) int64 LabLean op code (OP_TRANSFER, OP_MIX, OP_INCUBATE)
    src: Tensor              # (D, W_max) int64 container index
    dst: Tensor              # (D, W_max) int64 container index
    vol_nl: Tensor           # (D, W_max) int64 nanoliters
    vol_tenths_ul: Tensor    # (D, W_max) int64 0.1 uL units
    pipette: Tensor          # (D, W_max) int64 pipette id
    channel_lane: Tensor     # (D, W_max) int64 0..7 row lane or -1
    node_indices: Tensor     # (D, W_max) int64 0..N-1 DAG step index or -1
    active_mask: Tensor      # (D, W_max) bool


def _compute_dag_topology(
    nodes: Sequence[ProtocolStepNode],
    edges: Sequence[DependencyEdge],
) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...], dict[str, int], float, float, float]:
    """Compute Kahn topological order, wavefront ``depth_layers``, critical path, and speedup."""
    n = len(nodes)
    if n == 0:
        return (), (), {}, 0.0, 0.0, 1.0

    id_to_idx = {nd.node_id: i for i, nd in enumerate(nodes)}
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    indeg = [0] * n
    seen: set[tuple[int, int]] = set()

    for e in edges:
        u = id_to_idx.get(e.src)
        v = id_to_idx.get(e.dst)
        if u is None or v is None or u == v:
            return (), (), {}, 0.0, sum(max(nd.duration_s, 0.0) for nd in nodes), 0.0
        if (u, v) not in seen:
            seen.add((u, v))
            adj[u].append((v, max(e.min_lag_s, 0.0)))
            indeg[v] += 1

    heap: list[int] = [i for i in range(n) if indeg[i] == 0]
    heapq.heapify(heap)
    topo_idx: list[int] = []
    depth = [0] * n
    earliest_finish = [max(nodes[i].duration_s, 0.0) for i in range(n)]

    while heap:
        u = heapq.heappop(heap)
        topo_idx.append(u)
        for v, lag in adj[u]:
            if depth[u] + 1 > depth[v]:
                depth[v] = depth[u] + 1
            cand_finish = earliest_finish[u] + lag + max(nodes[v].duration_s, 0.0)
            if cand_finish > earliest_finish[v]:
                earliest_finish[v] = cand_finish
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, v)

    total_serial_s = float(sum(max(nd.duration_s, 0.0) for nd in nodes))
    if len(topo_idx) != n:
        return (), (), {}, 0.0, total_serial_s, 0.0

    max_d = max(depth)
    layers: list[list[str]] = [[] for _ in range(max_d + 1)]
    for i in topo_idx:
        layers[depth[i]].append(nodes[i].node_id)

    rank_map = {nodes[i].node_id: depth[i] for i in range(n)}
    crit_s = float(max(earliest_finish)) if earliest_finish else 0.0
    speedup = (total_serial_s / crit_s) if crit_s > 0.0 else 1.0
    return (
        tuple(nodes[i].node_id for i in topo_idx),
        tuple(tuple(layer) for layer in layers),
        rank_map,
        crit_s,
        total_serial_s,
        speedup,
    )


def _compute_dag_sha256(payload_without_hash: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload_without_hash, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ProtocolDAG:
    """Canonical ``autolab-protocol-dag/v1`` plate-fill and serial-dilution DAG."""

    protocol_id: str
    nodes: tuple[ProtocolStepNode, ...]
    edges: tuple[DependencyEdge, ...]
    initial_volumes_nl: Mapping[str, int]
    well_capacities_nl: Mapping[str, int]
    dead_volumes_nl: Mapping[str, int]
    initial_solute_pmol: Mapping[str, float]
    topological_order: tuple[str, ...] = ()
    depth_layers: tuple[tuple[str, ...], ...] = ()
    critical_path_s: float = 0.0
    total_serial_s: float = 0.0
    parallelism_speedup: float = 1.0
    dag_sha256: str = ""
    schema_version: str = PROTOCOL_DAG_SCHEMA_VERSION
    source_repo: str = "labfill"
    initial_conc_mM: Mapping[str, float] = field(default_factory=dict)
    diluent_containers: tuple[str, ...] = ()
    waste_containers: tuple[str, ...] = ("waste",)
    dilution_series_specs: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if not self.dag_sha256:
            base = self._serializable_core()
            object.__setattr__(self, "dag_sha256", _compute_dag_sha256(base))

    def _serializable_core(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "protocol_id": self.protocol_id,
            "source_repo": self.source_repo,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "initial_volumes_nl": {str(k): int(v) for k, v in sorted(self.initial_volumes_nl.items())},
            "well_capacities_nl": {str(k): int(v) for k, v in sorted(self.well_capacities_nl.items())},
            "dead_volumes_nl": {str(k): int(v) for k, v in sorted(self.dead_volumes_nl.items())},
            "initial_solute_pmol": {str(k): float(v) for k, v in sorted(self.initial_solute_pmol.items())},
            "initial_conc_mM": {str(k): float(v) for k, v in sorted(self.initial_conc_mM.items())},
            "diluent_containers": list(self.diluent_containers),
            "waste_containers": list(self.waste_containers),
            "dilution_series_specs": list(self.dilution_series_specs),
            "topological_order": list(self.topological_order),
            "depth_layers": [list(layer) for layer in self.depth_layers],
            "critical_path_s": round(self.critical_path_s, 6),
            "total_serial_s": round(self.total_serial_s, 6),
            "parallelism_speedup": round(self.parallelism_speedup, 6),
        }

    def to_dict(self) -> dict[str, Any]:
        out = self._serializable_core()
        out["dag_sha256"] = self.dag_sha256
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProtocolDAG:
        nodes = tuple(ProtocolStepNode.from_dict(n) for n in data.get("nodes", []))
        edges = tuple(DependencyEdge.from_dict(e) for e in data.get("edges", []))
        topo = tuple(str(x) for x in data.get("topological_order", []))
        layers = tuple(tuple(str(x) for x in layer) for layer in data.get("depth_layers", []))
        crit_s = float(data.get("critical_path_s", 0.0))
        serial_s = float(data.get("total_serial_s", sum(n.duration_s for n in nodes)))
        speedup = float(data.get("parallelism_speedup", (serial_s / crit_s) if crit_s > 0 else 1.0))
        return cls(
            schema_version=str(data.get("schema_version", PROTOCOL_DAG_SCHEMA_VERSION)),
            protocol_id=str(data.get("protocol_id", "protocol_dag")),
            source_repo=str(data.get("source_repo", "labfill")),
            nodes=nodes,
            edges=edges,
            initial_volumes_nl={str(k): int(v) for k, v in data.get("initial_volumes_nl", {}).items()},
            well_capacities_nl={str(k): int(v) for k, v in data.get("well_capacities_nl", {}).items()},
            dead_volumes_nl={str(k): int(v) for k, v in data.get("dead_volumes_nl", {}).items()},
            initial_solute_pmol={str(k): float(v) for k, v in data.get("initial_solute_pmol", {}).items()},
            initial_conc_mM={str(k): float(v) for k, v in data.get("initial_conc_mM", {}).items()},
            diluent_containers=tuple(str(x) for x in data.get("diluent_containers", [])),
            waste_containers=tuple(str(x) for x in data.get("waste_containers", ["waste"])),
            dilution_series_specs=tuple(dict(x) for x in data.get("dilution_series_specs", [])),
            topological_order=topo,
            depth_layers=layers,
            critical_path_s=crit_s,
            total_serial_s=serial_s,
            parallelism_speedup=speedup,
            dag_sha256=str(data.get("dag_sha256", "")),
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> ProtocolDAG:
        return cls.from_dict(json.loads(text))

    def to_mermaid(self) -> str:
        """Export the ``ProtocolDAG`` as a Mermaid ``flowchart TD`` diagram."""
        lines = ["flowchart TD"]
        for nd in self.nodes:
            vol_txt = f" ({nl_to_ul(nd.volume_nl):g} uL)" if nd.volume_nl > 0 else ""
            target = f"{nd.src or ''} -> {nd.dst or ''}".strip(" ->")
            label = f"{nd.op}: {target}{vol_txt}"
            safe_id = re.sub(r"[^A-Za-z0-9_]", "_", nd.node_id)
            lines.append(f'    {safe_id}["{label}"]')
        for e in self.edges:
            u_id = re.sub(r"[^A-Za-z0-9_]", "_", e.src)
            v_id = re.sub(r"[^A-Za-z0-9_]", "_", e.dst)
            lines.append(f'    {u_id} -->|"{e.kind} ({e.resource})"| {v_id}')
        return "\n".join(lines)

    def container_mapping_96well(self) -> tuple[tuple[str, ...], dict[str, int]]:
        """Map ``A1..H12`` to ``0..95``, primary diluent to ``96``, primary stock to ``97``, waste to ``98``."""
        names: list[str] = [well_of_index(i) for i in range(NUM_WELLS_96)]
        all_non_wells = sorted(
            c for c in set(self.initial_volumes_nl) | set(self.well_capacities_nl) if not is_plate_well(c)
        )
        diluents = [c for c in self.diluent_containers if not is_plate_well(c)]
        wastes = [c for c in self.waste_containers if not is_plate_well(c)]
        stocks = [
            c
            for c in all_non_wells
            if c not in diluents and c not in wastes
        ]

        primary_dil = diluents[0] if diluents else "__reservoir_diluent_96__"
        primary_stk = stocks[0] if stocks else "__stock_analyte_97__"
        primary_wst = wastes[0] if wastes else "waste"
        names.extend([primary_dil, primary_stk, primary_wst])

        used = set(names)
        for extra in diluents[1:] + stocks[1:] + wastes[1:] + all_non_wells:
            if extra not in used:
                used.add(extra)
                names.append(extra)
        idx_map = {name: idx for idx, name in enumerate(names)}
        return tuple(names), idx_map

    def build_lab_state_batch(
        self,
        device: str | torch.device | None = None,
    ) -> tuple[LabStateBatch, Tensor, dict[str, int]]:
        """Construct ``(LabStateBatch, initial_conc_mM_tensor, container_idx_map)`` for ``B=1``."""
        dev = default_device(device)
        names, idx_map = self.container_mapping_96well()
        c_total = len(names)

        vol_tenths = torch.zeros((1, c_total), dtype=torch.int64)
        cap_tenths = torch.full(
            (1, c_total),
            DEFAULT_WELL_CAPACITY_NL // NL_PER_TENTH_UL,
            dtype=torch.int64,
        )
        rmask = torch.zeros((1, c_total), dtype=torch.int64)
        conc_t = torch.zeros((1, c_total), dtype=torch.float64)

        diluent_set = set(self.diluent_containers)
        waste_set = set(self.waste_containers)
        diluent_mask = 0
        next_stock_bit = 1

        for name, c_idx in idx_map.items():
            v_nl = int(self.initial_volumes_nl.get(name, 0))
            if v_nl % NL_PER_TENTH_UL != 0:
                raise ValueError(
                    f"Container {name!r} volume {v_nl} nL is not aligned to LabLean 0.1 uL (100 nL) units"
                )
            default_cap = (
                DEFAULT_WELL_CAPACITY_NL
                if is_plate_well(name)
                else DEFAULT_RESERVOIR_CAPACITY_NL
            )
            cap_nl = int(self.well_capacities_nl.get(name, default_cap))
            vol_tenths[0, c_idx] = v_nl // NL_PER_TENTH_UL
            cap_tenths[0, c_idx] = max(cap_nl // NL_PER_TENTH_UL, vol_tenths[0, c_idx].item())

            pmol = float(self.initial_solute_pmol.get(name, 0.0))
            if name in self.initial_conc_mM:
                c_mm = float(self.initial_conc_mM[name])
            elif v_nl > 0 and pmol > 0.0:
                c_mm = pmol / float(v_nl)
            else:
                c_mm = 0.0
            conc_t[0, c_idx] = c_mm

            if v_nl > 0 and name not in waste_set:
                if name in diluent_set or (c_mm == 0.0 and c_idx == 96):
                    rmask[0, c_idx] = 1 << 0
                    diluent_mask |= 1 << 0
                elif c_mm > 0.0 or not is_plate_well(name):
                    bit = min(next_stock_bit, 60)
                    rmask[0, c_idx] = 1 << bit
                    next_stock_bit += 1

        state = LabStateBatch(
            volume=vol_tenths.to(dev),
            capacity=cap_tenths.to(dev),
            sealed=torch.zeros((1, c_total), dtype=torch.bool, device=dev),
            frozen=torch.zeros((1, c_total), dtype=torch.bool, device=dev),
            reagent_mask=rmask.to(dev),
            diluent_mask=diluent_mask,
        )
        return state, conc_t.to(dev), idx_map

    def to_tensor_wavefronts(
        self,
        device: str | torch.device | None = None,
    ) -> TensorWavefrontPlan:
        """Lower parallel ``depth_layers`` into ``(D, W_max)`` 8-channel / GPU wavefront tensors."""
        dev = default_device(device)
        names, idx_map = self.container_mapping_96well()
        id_map = {nd.node_id: nd for nd in self.nodes}
        d_count = len(self.depth_layers)
        w_max = max((len(layer) for layer in self.depth_layers), default=0)

        op_t = torch.full((d_count, w_max), OP_NOOP, dtype=torch.int64)
        src_t = torch.zeros((d_count, w_max), dtype=torch.int64)
        dst_t = torch.zeros((d_count, w_max), dtype=torch.int64)
        vol_nl_t = torch.zeros((d_count, w_max), dtype=torch.int64)
        vol_10_t = torch.zeros((d_count, w_max), dtype=torch.int64)
        pip_t = torch.full((d_count, w_max), PIP_NONE, dtype=torch.int64)
        lane_t = torch.full((d_count, w_max), -1, dtype=torch.int64)
        nidx_t = torch.full((d_count, w_max), -1, dtype=torch.int64)
        mask_t = torch.zeros((d_count, w_max), dtype=torch.bool)

        for d_i, layer in enumerate(self.depth_layers):
            ordered_ids = sorted(
                layer,
                key=lambda nid: (
                    id_map[nid].channel_lane if id_map[nid].channel_lane is not None else 99,
                    id_map[nid].step_index,
                ),
            )
            for w_j, nid in enumerate(ordered_ids):
                nd = id_map[nid]
                mask_t[d_i, w_j] = True
                nidx_t[d_i, w_j] = nd.step_index
                lane_t[d_i, w_j] = nd.channel_lane if nd.channel_lane is not None else -1
                if nd.op == "mix":
                    op_t[d_i, w_j] = OP_MIX
                    s_name = nd.src or nd.dst or "A1"
                    src_t[d_i, w_j] = idx_map[s_name]
                    v_nl = nd.mix_volume_nl or nd.volume_nl
                    vol_nl_t[d_i, w_j] = v_nl
                    vol_10_t[d_i, w_j] = v_nl // NL_PER_TENTH_UL
                    pip_t[d_i, w_j] = nd.pipette_id or pick_pipette_for_nl(v_nl)
                elif nd.op == "incubate":
                    op_t[d_i, w_j] = OP_INCUBATE
                    s_name = nd.src or "A1"
                    src_t[d_i, w_j] = idx_map.get(s_name, 0)
                else:
                    op_t[d_i, w_j] = OP_TRANSFER
                    assert nd.src is not None and nd.dst is not None
                    src_t[d_i, w_j] = idx_map[nd.src]
                    dst_t[d_i, w_j] = idx_map[nd.dst]
                    vol_nl_t[d_i, w_j] = nd.volume_nl
                    vol_10_t[d_i, w_j] = nd.volume_nl // NL_PER_TENTH_UL
                    pip_t[d_i, w_j] = nd.pipette_id or pick_pipette_for_nl(nd.volume_nl)

        return TensorWavefrontPlan(
            num_wavefronts=d_count,
            max_width=w_max,
            container_names=names,
            container_index=idx_map,
            op=op_t.to(dev),
            src=src_t.to(dev),
            dst=dst_t.to(dev),
            vol_nl=vol_nl_t.to(dev),
            vol_tenths_ul=vol_10_t.to(dev),
            pipette=pip_t.to(dev),
            channel_lane=lane_t.to(dev),
            node_indices=nidx_t.to(dev),
            active_mask=mask_t.to(dev),
        )

    def to_protocol_batch(
        self,
        schedule: Sequence[str] | None = None,
        device: str | torch.device | None = None,
    ) -> tuple[LabStateBatch, ProtocolBatch]:
        """Lower a valid topological ``schedule`` into a ``(1, T)`` ``LabStateBatch`` + ``ProtocolBatch``."""
        dev = default_device(device)
        init_state, _, idx_map = self.build_lab_state_batch(device="cpu")
        order = tuple(schedule) if schedule is not None else self.topological_order
        if not order and self.nodes:
            raise ValueError("Cannot lower cyclic or unscheduled ProtocolDAG without an explicit schedule")

        id_map = {nd.node_id: nd for nd in self.nodes}
        steps: list[dict[str, int]] = []
        cur_tip_group: str | None = None

        def _append_atomic(step_dict: dict[str, int]) -> None:
            cand_steps = [*steps, step_dict]
            pr_try = ProtocolBatch.from_steps_list([cand_steps], device="cpu")
            chk = check_protocols_batched(init_state, pr_try)
            if bool(chk.ok[0].item()):
                steps.append(step_dict)
            else:
                # Tip contamination or pipette boundary requires fresh tip swap on single-arm checker
                steps.append({"op": OP_DROP_TIP})
                steps.append({"op": OP_PICK_TIP})
                steps.append(step_dict)

        for nid in order:
            nd = id_map[nid]
            if nd.op == "incubate":
                if cur_tip_group is not None:
                    steps.append({"op": OP_DROP_TIP})
                    cur_tip_group = None
                c_idx = idx_map.get(nd.src or "A1", 0)
                steps.append(
                    {
                        "op": OP_INCUBATE,
                        "src": c_idx,
                        "temp": int(round(nd.temp_c if nd.temp_c is not None else 25.0)),
                        "duration": max(int(round(nd.duration_s)), 1),
                    }
                )
                continue

            desired_group = nd.tip_group or f"node_{nd.node_id}"
            if cur_tip_group != desired_group:
                if cur_tip_group is not None:
                    steps.append({"op": OP_DROP_TIP})
                steps.append({"op": OP_PICK_TIP})
                cur_tip_group = desired_group

            if nd.op == "mix":
                s_name = nd.src or nd.dst or "A1"
                v_nl = nd.mix_volume_nl or nd.volume_nl
                if v_nl % NL_PER_TENTH_UL != 0:
                    raise ValueError(f"Mix volume {v_nl} nL is not a multiple of 100 nL (0.1 uL)")
                v_10 = v_nl // NL_PER_TENTH_UL
                pip = nd.pipette_id or pick_pipette_for_vol(v_10)
                _append_atomic({"op": OP_MIX, "src": idx_map[s_name], "vol": v_10, "pipette": pip})
            else:
                assert nd.src is not None and nd.dst is not None
                if nd.volume_nl % NL_PER_TENTH_UL != 0:
                    raise ValueError(f"Transfer volume {nd.volume_nl} nL is not a multiple of 100 nL (0.1 uL)")
                v_10 = nd.volume_nl // NL_PER_TENTH_UL
                pip = nd.pipette_id or pick_pipette_for_vol(v_10)
                _append_atomic(
                    {
                        "op": OP_TRANSFER,
                        "src": idx_map[nd.src],
                        "dst": idx_map[nd.dst],
                        "vol": v_10,
                        "pipette": pip,
                    }
                )

        if cur_tip_group is not None:
            steps.append({"op": OP_DROP_TIP})

        proto = ProtocolBatch.from_steps_list([steps], device=dev)
        return init_state.to(dev), proto

    def to_csr_protocol_batch(
        self,
        schedule: Sequence[str] | None = None,
        device: str | torch.device | None = None,
    ) -> tuple[LabStateBatch, CSRProtocolBatch]:
        """Lower the ``ProtocolDAG`` directly into an unpadded ``CSRProtocolBatch``."""
        st, pr = self.to_protocol_batch(schedule=schedule, device=device)
        return st, CSRProtocolBatch.from_protocol_batch(pr)

    def to_step_dag_problem(
        self,
        device: str | torch.device | None = None,
        group_tip_chains: bool = True,
    ) -> StepDAGProblem:
        """Bridge ``ProtocolDAG`` into ``labfill.planner.StepDAGProblem``.

        When ``group_tip_chains=True`` (default), consecutive nodes sharing a ``tip_group`` along a
        strictly ordered causal chain share one ``pick_tip ... drop_tip`` envelope, keeping step counts
        compact for bitmask beam search (``S <= 62``) while preserving parallel cross-row freedom.
        """
        dev = default_device(device)
        init_state, _, idx_map = self.build_lab_state_batch(device=dev)
        id_to_node = {nd.node_id: nd for nd in self.nodes}

        if not self.nodes:
            raise ValueError("StepDAGProblem requires at least 1 step")

        edge_set = {(e.src, e.dst) for e in self.edges}
        raw_steps: list[dict[str, int]] = []
        dag_edges: list[tuple[int, int]] = []
        node_entry_step: dict[str, int] = {}
        node_exit_step: dict[str, int] = {}

        # Group strictly chained nodes with identical non-empty tip_group when requested
        assigned: set[str] = set()
        chains: list[list[ProtocolStepNode]] = []
        order = self.topological_order if self.topological_order else tuple(n.node_id for n in self.nodes)

        preds_by_id: dict[str, list[str]] = {n.node_id: [] for n in self.nodes}
        succs_by_id: dict[str, list[str]] = {n.node_id: [] for n in self.nodes}
        for e in self.edges:
            if e.src in succs_by_id and e.dst in preds_by_id:
                succs_by_id[e.src].append(e.dst)
                preds_by_id[e.dst].append(e.src)

        for nid in order:
            if nid in assigned:
                continue
            nd = id_to_node[nid]
            chain = [nd]
            assigned.add(nid)
            if group_tip_chains and nd.tip_group and nd.op != "incubate":
                cur = nd
                while True:
                    same_group_succs = [
                        s
                        for s in succs_by_id[cur.node_id]
                        if s not in assigned
                        and id_to_node[s].tip_group == cur.tip_group
                        and id_to_node[s].op != "incubate"
                        and (cur.node_id, s) in edge_set
                    ]
                    if len(same_group_succs) != 1:
                        break
                    nxt_id = same_group_succs[0]
                    nxt_nd = id_to_node[nxt_id]
                    # Only fuse if all other predecessors of nxt_id are already in chain or upstream
                    chain.append(nxt_nd)
                    assigned.add(nxt_id)
                    cur = nxt_nd
            chains.append(chain)

        for chain in chains:
            if len(chain) == 1 and chain[0].op == "incubate":
                nd = chain[0]
                idx = len(raw_steps)
                raw_steps.append(
                    {
                        "op": OP_INCUBATE,
                        "src": idx_map.get(nd.src or "A1", 0),
                        "temp": int(round(nd.temp_c if nd.temp_c is not None else 25.0)),
                        "duration": max(int(round(nd.duration_s)), 1),
                    }
                )
                node_entry_step[nd.node_id] = idx
                node_exit_step[nd.node_id] = idx
                continue

            pick_idx = len(raw_steps)
            raw_steps.append({"op": OP_PICK_TIP})
            prev_idx = pick_idx
            for i, nd in enumerate(chain):
                op_idx = len(raw_steps)
                if nd.op == "mix":
                    v_10 = (nd.mix_volume_nl or nd.volume_nl) // NL_PER_TENTH_UL
                    s_name = nd.src or nd.dst or "A1"
                    raw_steps.append(
                        {
                            "op": OP_MIX,
                            "src": idx_map[s_name],
                            "vol": v_10,
                            "pipette": nd.pipette_id or pick_pipette_for_vol(v_10),
                        }
                    )
                else:
                    assert nd.src is not None and nd.dst is not None
                    v_10 = nd.volume_nl // NL_PER_TENTH_UL
                    raw_steps.append(
                        {
                            "op": OP_TRANSFER,
                            "src": idx_map[nd.src],
                            "dst": idx_map[nd.dst],
                            "vol": v_10,
                            "pipette": nd.pipette_id or pick_pipette_for_vol(v_10),
                        }
                    )
                dag_edges.append((prev_idx, op_idx))
                node_entry_step[nd.node_id] = pick_idx if i == 0 else op_idx
                node_exit_step[nd.node_id] = op_idx
                prev_idx = op_idx

            drop_idx = len(raw_steps)
            raw_steps.append({"op": OP_DROP_TIP})
            dag_edges.append((prev_idx, drop_idx))
            node_exit_step[chain[-1].node_id] = drop_idx

        for e in self.edges:
            u_out = node_exit_step[e.src]
            v_in = node_entry_step[e.dst]
            if u_out != v_in:
                dag_edges.append((u_out, v_in))

        steps_batch = ProtocolBatch.from_steps_list([raw_steps], device=dev)
        return StepDAGProblem(init_state=init_state, steps=steps_batch, edges=dag_edges)

    def to_token_ids(self, vocab_size: int = 1024) -> np.ndarray:
        """Deterministically encode DAG nodes and causal edges into ``int32`` token IDs."""
        if not self.nodes:
            return np.array([1], dtype=np.int32)
        op_list = sorted(VALID_DAG_OPS)
        op_id_map = {name: idx + 4 for idx, name in enumerate(op_list)}
        tokens: list[int] = [2]  # BOS_DAG
        order = self.topological_order if self.topological_order else tuple(n.node_id for n in self.nodes)
        id_map = {n.node_id: n for n in self.nodes}
        for nid in order:
            nd = id_map[nid]
            op_tok = op_id_map.get(nd.op, 12)
            src_tok = (zlib_crc16(nd.src or "none") % (vocab_size - 64)) + 32
            dst_tok = (zlib_crc16(nd.dst or "none") % (vocab_size - 64)) + 32
            vol_tok = ((nd.volume_nl // max(NL_PER_TENTH_UL, 1)) % (vocab_size - 64)) + 32
            rank_tok = (nd.topological_rank % 28) + 4
            tokens.extend([op_tok, src_tok, dst_tok, vol_tok, rank_tok, 3])  # 3 = STEP_SEP
        return np.asarray(tokens, dtype=np.int32)

    def pack_wavefront_tokens_csr(
        self,
        bin_cap: int = 512,
        strategy: str = "bfd",
        workspace: CSRPackWorkspace | None = None,
    ) -> FastPackedCSR:
        """Pack per-wavefront serialized step token sequences into ``FastPackedCSR`` via ``fast_packer``."""
        id_map = {n.node_id: n for n in self.nodes}
        lengths = [max(len(layer) * 6, 1) for layer in self.depth_layers if len(layer) > 0]
        if not lengths:
            lengths = [max(len(id_map) * 6, 1)]
        eff_cap = max(bin_cap, max(lengths))
        return _dispatch_fast_packer(lengths, bin_cap=eff_cap, strategy=strategy, workspace=workspace)


def zlib_crc16(text: str) -> int:
    digest = hashlib.blake2s(text.encode("utf-8"), digest_size=2).digest()
    return int.from_bytes(digest, "little")


def _dispatch_fast_packer(
    lengths: Sequence[int] | np.ndarray,
    *,
    bin_cap: int = 512,
    strategy: str = "bfd",
    workspace: CSRPackWorkspace | None = None,
) -> FastPackedCSR:
    strat = strategy.strip().lower()
    if strat == "bfd":
        return pack_bfd_segment_tree(lengths, bin_cap=bin_cap, workspace=workspace)
    if strat == "ffd":
        return pack_ffd_segment_tree(lengths, bin_cap=bin_cap, workspace=workspace)
    if strat == "ff":
        return pack_ff_segment_tree(lengths, bin_cap=bin_cap, workspace=workspace)
    raise ValueError(f"Unsupported packing strategy {strategy!r}; expected 'bfd', 'ffd', or 'ff'")


def pack_protocol_dags_csr(
    dags: Sequence[ProtocolDAG],
    *,
    bin_cap: int = 512,
    strategy: str = "bfd",
    vocab_size: int = 1024,
    workspace: CSRPackWorkspace | None = None,
) -> tuple[FastPackedCSR, np.ndarray]:
    """Pack multiple variable-length ``ProtocolDAG`` token sequences into a single ``FastPackedCSR``."""
    if not dags:
        return _dispatch_fast_packer([], bin_cap=bin_cap, strategy=strategy, workspace=workspace), np.empty(
            0, dtype=np.int32
        )
    seq_arrays = [dag.to_token_ids(vocab_size=vocab_size) for dag in dags]
    lengths = np.asarray([int(arr.shape[0]) for arr in seq_arrays], dtype=np.int32)
    eff_cap = max(bin_cap, int(lengths.max()))
    packed = _dispatch_fast_packer(lengths, bin_cap=eff_cap, strategy=strategy, workspace=workspace)
    ordered_tokens = np.concatenate([seq_arrays[idx] for idx in packed.seq_order.tolist()]).astype(
        np.int32, copy=False
    )
    return packed, ordered_tokens


def simulate_tensor_wavefronts(
    init_state: LabStateBatch,
    wavefronts: TensorWavefrontPlan,
    initial_conc_mM: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Execute ``TensorWavefrontPlan`` in vectorized PyTorch wavefront steps on CPU/CUDA.

    Returns ``(well_volumes_nl, well_solute_nmol, well_conc_mM)`` each shaped ``(8, 12)``.
    """
    if init_state.batch_size != 1:
        raise ValueError(f"simulate_tensor_wavefronts expects batch_size == 1, got {init_state.batch_size}")
    dev = init_state.device
    wf = wavefronts
    c_count = init_state.num_containers
    cur_vol_nl = init_state.volume[0].to(dtype=torch.int64, device=dev) * NL_PER_TENTH_UL

    if initial_conc_mM is not None:
        conc64 = initial_conc_mM.reshape(-1)[:c_count].to(dtype=torch.float64, device=dev)
    else:
        conc64 = torch.zeros((c_count,), dtype=torch.float64, device=dev)
        if c_count > 97:
            conc64[97] = 1.0
    solute_pmol = cur_vol_nl.to(torch.float64) * conc64

    for d in range(wf.num_wavefronts):
        active = wf.active_mask[d]
        xfer = active & (wf.op[d] == OP_TRANSFER)
        if not bool(xfer.any().item()):
            continue
        srcs = wf.src[d][xfer]
        dsts = wf.dst[d][xfer]
        vols = wf.vol_nl[d][xfer]

        src_vols_before = cur_vol_nl[srcs]
        src_pmol_before = solute_pmol[srcs]
        frac = torch.where(
            src_vols_before > 0,
            vols.to(torch.float64) / src_vols_before.clamp(min=1).to(torch.float64),
            torch.zeros_like(src_pmol_before),
        )
        moved_pmol = src_pmol_before * frac

        cur_vol_nl.scatter_add_(0, srcs, -vols)
        cur_vol_nl.scatter_add_(0, dsts, vols)
        solute_pmol.scatter_add_(0, srcs, -moved_pmol)
        solute_pmol.scatter_add_(0, dsts, moved_pmol)

    well_vol_nl = cur_vol_nl[:NUM_WELLS_96].view(PLATE_ROWS, PLATE_COLS)
    well_pmol = solute_pmol[:NUM_WELLS_96].view(PLATE_ROWS, PLATE_COLS)
    well_nmol = well_pmol / float(PMOL_PER_NMOL)
    well_conc = torch.where(
        well_vol_nl > 0,
        well_pmol / well_vol_nl.to(torch.float64).clamp(min=1.0),
        torch.zeros_like(well_pmol),
    )
    return well_vol_nl, well_nmol, well_conc


# ---------------------------------------------------------------------------
# Deliverable 1: Plate-Fill & Serial-Dilution DAG Compiler
# ---------------------------------------------------------------------------


class PlateDilutionDAGCompiler:
    """Compiles ``PlateDilutionPlan`` specifications into canonical ``ProtocolDAG``s."""

    def __init__(
        self,
        *,
        step_duration_s: float = 2.0,
        mix_cycle_duration_s: float = 0.8,
    ) -> None:
        self.step_duration_s = float(step_duration_s)
        self.mix_cycle_duration_s = float(mix_cycle_duration_s)

    def compile(self, plan: PlateDilutionPlan) -> ProtocolDAG:
        nodes_draft: list[ProtocolStepNode] = []
        edges_draft: list[DependencyEdge] = []
        seen_edges: set[tuple[str, str]] = set()

        last_writer_on_well: dict[str, str] = {}
        prefill_nodes_on_well: dict[str, list[str]] = {}
        well_est_vol_nl: dict[str, int] = {}
        well_est_pmol: dict[str, Fraction] = {}

        reservoir_draws_nl: dict[str, int] = {}
        diluent_sources: list[str] = []
        waste_sinks: list[str] = []
        source_conc_mM: dict[str, float] = dict(plan.reservoir_conc_mM)

        def _add_edge(src_id: str, dst_id: str, kind: str, resource: str) -> None:
            if src_id != dst_id and (src_id, dst_id) not in seen_edges:
                seen_edges.add((src_id, dst_id))
                edges_draft.append(DependencyEdge(src=src_id, dst=dst_id, kind=kind, resource=resource))

        # 1. Upstream plate pre-fills & stock dispenses (parallel across independent wells/rows)
        for fill_idx, fill in enumerate(plan.fills):
            src_id = fill.source_id.strip()
            if fill.is_diluent and fill.conc_mM == 0.0:
                if src_id not in diluent_sources:
                    diluent_sources.append(src_id)
                source_conc_mM.setdefault(src_id, 0.0)
                op_name = "prefill_diluent"
                tip_grp = f"prefill_{src_id}"
            else:
                source_conc_mM[src_id] = float(fill.conc_mM)
                op_name = "load_stock" if fill.conc_mM > 0.0 else "dispense_reagent"
                tip_grp = f"stock_{src_id}_{fill_idx}"

            for raw_w in fill.wells:
                w = canonical_well(raw_w)
                row_lane = ord(w[0]) - ord("A")
                step_i = len(nodes_draft)
                nid = f"{op_name}_{w}_{step_i}"
                pip = pick_pipette_for_nl(fill.volume_nl)
                prev_w = last_writer_on_well.get(w)
                # If target well already had liquid, isolate tip_group to prevent back-contamination
                eff_tip_grp = f"{tip_grp}_{w}" if prev_w is not None else tip_grp

                nd = ProtocolStepNode(
                    node_id=nid,
                    step_index=step_i,
                    op=op_name,
                    src=src_id,
                    dst=w,
                    volume_nl=fill.volume_nl,
                    pipette_id=pip,
                    tip_group=eff_tip_grp,
                    channel_lane=row_lane,
                    duration_s=self.step_duration_s,
                    reads_resources=(src_id,),
                    writes_resources=(w,),
                    volume_deltas_nl={src_id: -fill.volume_nl, w: fill.volume_nl},
                )
                nodes_draft.append(nd)
                if prev_w is not None:
                    _add_edge(prev_w, nid, "WAW", w)
                last_writer_on_well[w] = nid
                prefill_nodes_on_well.setdefault(w, []).append(nid)

                reservoir_draws_nl[src_id] = reservoir_draws_nl.get(src_id, 0) + fill.volume_nl
                well_est_vol_nl[w] = well_est_vol_nl.get(w, 0) + fill.volume_nl
                well_est_pmol[w] = well_est_pmol.get(w, Fraction(0)) + volume_conc_to_pmol_exact(
                    fill.volume_nl, source_conc_mM.get(src_id, 0.0)
                )

                if fill.mix_cycles > 0:
                    mix_v = fill.mix_volume_nl or min(fill.volume_nl, well_est_vol_nl[w] // 2 or fill.volume_nl)
                    mix_i = len(nodes_draft)
                    mix_id = f"mix_{w}_{mix_i}"
                    mix_nd = ProtocolStepNode(
                        node_id=mix_id,
                        step_index=mix_i,
                        op="mix",
                        src=w,
                        dst=w,
                        volume_nl=mix_v,
                        mix_cycles=fill.mix_cycles,
                        mix_volume_nl=mix_v,
                        pipette_id=pick_pipette_for_nl(mix_v),
                        tip_group=f"mix_init_{w}_{mix_i}",
                        channel_lane=row_lane,
                        duration_s=round(fill.mix_cycles * self.mix_cycle_duration_s, 4),
                        reads_resources=(w,),
                        writes_resources=(w,),
                        volume_deltas_nl={},
                    )
                    nodes_draft.append(mix_nd)
                    _add_edge(nid, mix_id, "XFER_BEFORE_MIX", w)
                    last_writer_on_well[w] = mix_id

        # 2. Sequential serial dilution chains (independent rows form parallel depth_layers!)
        series_metadata: list[dict[str, Any]] = []
        for ser in plan.series:
            if len(ser.wells) < 2:
                raise AmbiguousDilutionSpecError(
                    f"SerialDilutionSeries {ser.series_id!r} must span at least 2 wells, got {ser.wells!r}"
                )
            wells = [canonical_well(w) for w in ser.wells]
            w0 = wells[0]
            if ser.waste_id not in waste_sinks:
                waste_sinks.append(ser.waste_id)

            v0_nl = well_est_vol_nl.get(w0, 0)
            pmol0 = well_est_pmol.get(w0, Fraction(0))
            if ser.starting_conc_mM is not None:
                c0_frac = Fraction(Decimal(str(ser.starting_conc_mM)))
            elif v0_nl > 0:
                c0_frac = pmol0 / Fraction(v0_nl)
            else:
                c0_frac = Fraction(0)
            fold_frac = Fraction(Decimal(str(ser.fold_factor)))

            tip_grp = f"serial_{ser.series_id}"
            row_lane_0 = ord(w0[0]) - ord("A") if len({w[0] for w in wells}) == 1 else None

            if ser.initial_mix_cycles > 0:
                mix0_v = ser.mix_volume_nl or ser.transfer_volume_nl
                mix0_i = len(nodes_draft)
                mix0_id = f"mix_{ser.series_id}_{w0}"
                mix0_nd = ProtocolStepNode(
                    node_id=mix0_id,
                    step_index=mix0_i,
                    op="mix",
                    src=w0,
                    dst=w0,
                    volume_nl=mix0_v,
                    mix_cycles=ser.initial_mix_cycles,
                    mix_volume_nl=mix0_v,
                    pipette_id=pick_pipette_for_nl(mix0_v),
                    tip_group=tip_grp,
                    channel_lane=row_lane_0,
                    duration_s=round(ser.initial_mix_cycles * self.mix_cycle_duration_s, 4),
                    reads_resources=(w0,),
                    writes_resources=(w0,),
                    volume_deltas_nl={},
                    expected_post_conc_mM=float(c0_frac),
                    series_id=ser.series_id,
                    series_step_k=1,
                    fold_factor=ser.fold_factor,
                )
                nodes_draft.append(mix0_nd)
                if w0 in last_writer_on_well:
                    _add_edge(last_writer_on_well[w0], mix0_id, "RAW", w0)
                last_writer_on_well[w0] = mix0_id

            for step_pos in range(len(wells) - 1):
                w_src = wells[step_pos]
                w_dst = wells[step_pos + 1]
                lane = ord(w_dst[0]) - ord("A") if row_lane_0 is not None else None
                k_dst = step_pos + 2
                exp_conc_dst = float(c0_frac / (fold_frac ** (k_dst - 1))) if fold_frac > 0 else 0.0

                xfer_i = len(nodes_draft)
                xfer_id = f"xfer_{ser.series_id}_{w_src}_to_{w_dst}"
                xfer_nd = ProtocolStepNode(
                    node_id=xfer_id,
                    step_index=xfer_i,
                    op="transfer",
                    src=w_src,
                    dst=w_dst,
                    volume_nl=ser.transfer_volume_nl,
                    pipette_id=pick_pipette_for_nl(ser.transfer_volume_nl),
                    tip_group=tip_grp,
                    channel_lane=lane,
                    duration_s=self.step_duration_s,
                    reads_resources=(w_src,),
                    writes_resources=(w_src, w_dst),
                    volume_deltas_nl={w_src: -ser.transfer_volume_nl, w_dst: ser.transfer_volume_nl},
                    expected_post_conc_mM=exp_conc_dst,
                    series_id=ser.series_id,
                    series_step_k=k_dst,
                    fold_factor=ser.fold_factor,
                )
                nodes_draft.append(xfer_nd)

                # Strict causal ordering: prior writer/mix on w_src BEFORE transfer(w_src -> w_dst)
                if w_src in last_writer_on_well:
                    prev_src_node = last_writer_on_well[w_src]
                    prev_op = nodes_draft[int(prev_src_node.split("_")[-1])].op if prev_src_node.split("_")[-1].isdigit() else ""
                    edge_kind = "MIX_BEFORE_XFER" if prev_src_node.startswith("mix_") or prev_op == "mix" else "RAW"
                    _add_edge(prev_src_node, xfer_id, edge_kind, w_src)

                # Any prefill on w_dst BEFORE transfer(w_src -> w_dst) (wet dispense + single-well occupancy)
                if w_dst in last_writer_on_well:
                    _add_edge(last_writer_on_well[w_dst], xfer_id, "WAW", w_dst)

                # Update estimated volumes/pmol
                cur_sv = well_est_vol_nl.get(w_src, 0)
                cur_sp = well_est_pmol.get(w_src, Fraction(0))
                moved_p = (cur_sp * Fraction(ser.transfer_volume_nl, cur_sv)) if cur_sv > 0 else Fraction(0)
                well_est_vol_nl[w_src] = cur_sv - ser.transfer_volume_nl
                well_est_pmol[w_src] = cur_sp - moved_p
                well_est_vol_nl[w_dst] = well_est_vol_nl.get(w_dst, 0) + ser.transfer_volume_nl
                well_est_pmol[w_dst] = well_est_pmol.get(w_dst, Fraction(0)) + moved_p

                last_writer_on_well[w_src] = xfer_id
                last_writer_on_well[w_dst] = xfer_id

                if ser.mix_cycles > 0:
                    mix_v = ser.mix_volume_nl or ser.transfer_volume_nl
                    mix_i = len(nodes_draft)
                    mix_id = f"mix_{ser.series_id}_{w_dst}"
                    mix_nd = ProtocolStepNode(
                        node_id=mix_id,
                        step_index=mix_i,
                        op="mix",
                        src=w_dst,
                        dst=w_dst,
                        volume_nl=mix_v,
                        mix_cycles=ser.mix_cycles,
                        mix_volume_nl=mix_v,
                        pipette_id=pick_pipette_for_nl(mix_v),
                        tip_group=tip_grp,
                        channel_lane=lane,
                        duration_s=round(ser.mix_cycles * self.mix_cycle_duration_s, 4),
                        reads_resources=(w_dst,),
                        writes_resources=(w_dst,),
                        volume_deltas_nl={},
                        expected_post_conc_mM=exp_conc_dst,
                        series_id=ser.series_id,
                        series_step_k=k_dst,
                        fold_factor=ser.fold_factor,
                    )
                    nodes_draft.append(mix_nd)
                    _add_edge(xfer_id, mix_id, "XFER_BEFORE_MIX", w_dst)
                    for pf_id in prefill_nodes_on_well.get(w_dst, []):
                        _add_edge(pf_id, mix_id, "PREFILL_BEFORE_MIX", w_dst)
                    last_writer_on_well[w_dst] = mix_id

            w_last = wells[-1]
            if ser.discard_final_volume_nl > 0:
                disc_i = len(nodes_draft)
                disc_id = f"discard_{ser.series_id}_{w_last}"
                lane_last = ord(w_last[0]) - ord("A") if row_lane_0 is not None else None
                exp_conc_last = float(c0_frac / (fold_frac ** (len(wells) - 1))) if fold_frac > 0 else 0.0
                disc_nd = ProtocolStepNode(
                    node_id=disc_id,
                    step_index=disc_i,
                    op="discard",
                    src=w_last,
                    dst=ser.waste_id,
                    volume_nl=ser.discard_final_volume_nl,
                    pipette_id=pick_pipette_for_nl(ser.discard_final_volume_nl),
                    tip_group=tip_grp,
                    channel_lane=lane_last,
                    duration_s=self.step_duration_s,
                    reads_resources=(w_last,),
                    writes_resources=(w_last,),
                    volume_deltas_nl={
                        w_last: -ser.discard_final_volume_nl,
                        ser.waste_id: ser.discard_final_volume_nl,
                    },
                    expected_post_conc_mM=exp_conc_last,
                    series_id=ser.series_id,
                    series_step_k=len(wells),
                    fold_factor=ser.fold_factor,
                )
                nodes_draft.append(disc_nd)
                if w_last in last_writer_on_well:
                    prev_last = last_writer_on_well[w_last]
                    kind_last = "MIX_BEFORE_DISCARD" if prev_last.startswith("mix_") else "RAW"
                    _add_edge(prev_last, disc_id, kind_last, w_last)
                last_writer_on_well[w_last] = disc_id

            series_metadata.append(
                {
                    "series_id": ser.series_id,
                    "wells": wells,
                    "fold_factor": ser.fold_factor,
                    "starting_conc_mM": float(c0_frac),
                    "transfer_volume_nl": ser.transfer_volume_nl,
                    "discard_final_volume_nl": ser.discard_final_volume_nl,
                }
            )

        # 3. Optional terminal plate incubation barrier
        if plan.incubate_temp_c is not None and plan.incubate_duration_s > 0:
            active_wells = sorted(last_writer_on_well)
            anchor_well = active_wells[0] if active_wells else "A1"
            inc_i = len(nodes_draft)
            inc_id = f"incubate_plate_{inc_i}"
            inc_nd = ProtocolStepNode(
                node_id=inc_id,
                step_index=inc_i,
                op="incubate",
                src=anchor_well,
                dst=None,
                temp_c=plan.incubate_temp_c,
                duration_s=float(plan.incubate_duration_s),
                reads_resources=tuple(active_wells) if active_wells else (anchor_well,),
                writes_resources=tuple(active_wells) if active_wells else (anchor_well,),
                volume_deltas_nl={},
            )
            nodes_draft.append(inc_nd)
            for w in active_wells:
                _add_edge(last_writer_on_well[w], inc_id, "BARRIER", w)

        # 4. Initial volumes, capacities, dead volumes, and initial solute pmol
        init_vols: dict[str, int] = {well_of_index(i): 0 for i in range(NUM_WELLS_96)}
        capacities: dict[str, int] = {
            well_of_index(i): plan.well_capacity_nl for i in range(NUM_WELLS_96)
        }
        dead_vols: dict[str, int] = {
            well_of_index(i): plan.well_dead_volume_nl for i in range(NUM_WELLS_96)
        }
        init_pmol: dict[str, float] = {well_of_index(i): 0.0 for i in range(NUM_WELLS_96)}
        init_conc_out: dict[str, float] = {}

        for src_id, drawn_nl in reservoir_draws_nl.items():
            is_dil = src_id in diluent_sources
            def_dead = DEFAULT_RESERVOIR_DEAD_VOLUME_NL if is_dil else DEFAULT_STOCK_DEAD_VOLUME_NL
            d_nl = int(plan.reservoir_dead_volumes_nl.get(src_id, def_dead))
            headroom = 500_000 if is_dil else 200_000
            def_init = max(
                5_000_000 if is_dil else 2_000_000,
                drawn_nl + d_nl + headroom,
            )
            v_init = int(plan.reservoir_volumes_nl.get(src_id, def_init))
            def_cap = max(
                DEFAULT_RESERVOIR_CAPACITY_NL if is_dil else DEFAULT_STOCK_CAPACITY_NL,
                v_init,
            )
            c_init = int(plan.reservoir_capacities_nl.get(src_id, def_cap))

            init_vols[src_id] = v_init
            capacities[src_id] = c_init
            dead_vols[src_id] = d_nl
            c_mm = float(source_conc_mM.get(src_id, 0.0))
            init_conc_out[src_id] = c_mm
            init_pmol[src_id] = float(volume_conc_to_pmol_exact(v_init, c_mm))

        if not waste_sinks:
            waste_sinks.append("waste")
        total_waste_nl = sum(
            s.discard_final_volume_nl for s in plan.series if s.discard_final_volume_nl > 0
        )
        for wst in waste_sinks:
            init_vols.setdefault(wst, int(plan.reservoir_volumes_nl.get(wst, 0)))
            capacities.setdefault(
                wst,
                int(
                    plan.reservoir_capacities_nl.get(
                        wst, max(DEFAULT_WASTE_CAPACITY_NL, init_vols[wst] + total_waste_nl + 500_000)
                    )
                ),
            )
            dead_vols.setdefault(wst, int(plan.reservoir_dead_volumes_nl.get(wst, 0)))
            init_pmol.setdefault(wst, 0.0)
            init_conc_out.setdefault(wst, 0.0)

        # Include any extra explicitly configured reservoirs
        for extra_id, extra_v in plan.reservoir_volumes_nl.items():
            if extra_id not in init_vols:
                init_vols[extra_id] = int(extra_v)
                capacities[extra_id] = int(
                    plan.reservoir_capacities_nl.get(extra_id, max(DEFAULT_RESERVOIR_CAPACITY_NL, int(extra_v)))
                )
                dead_vols[extra_id] = int(
                    plan.reservoir_dead_volumes_nl.get(extra_id, DEFAULT_RESERVOIR_DEAD_VOLUME_NL)
                )
                c_mm = float(plan.reservoir_conc_mM.get(extra_id, 0.0))
                init_conc_out[extra_id] = c_mm
                init_pmol[extra_id] = float(volume_conc_to_pmol_exact(int(extra_v), c_mm))

        topo_order, depth_layers, rank_map, crit_s, serial_s, speedup = _compute_dag_topology(
            nodes_draft, edges_draft
        )
        ranked_nodes = tuple(
            dataclasses.replace(nd, topological_rank=rank_map.get(nd.node_id, 0))
            for nd in nodes_draft
        )

        return ProtocolDAG(
            protocol_id=plan.protocol_id,
            nodes=ranked_nodes,
            edges=tuple(edges_draft),
            initial_volumes_nl=init_vols,
            well_capacities_nl=capacities,
            dead_volumes_nl=dead_vols,
            initial_solute_pmol=init_pmol,
            initial_conc_mM=init_conc_out,
            diluent_containers=tuple(diluent_sources),
            waste_containers=tuple(waste_sinks),
            dilution_series_specs=tuple(series_metadata),
            topological_order=topo_order,
            depth_layers=depth_layers,
            critical_path_s=crit_s,
            total_serial_s=serial_s,
            parallelism_speedup=speedup,
        )


def build_plate_dilution_dag(plan: PlateDilutionPlan | Mapping[str, Any]) -> ProtocolDAG:
    """Compile a ``PlateDilutionPlan`` (or plan dict) into a canonical ``ProtocolDAG``."""
    typed_plan = plan if isinstance(plan, PlateDilutionPlan) else PlateDilutionPlan.from_dict(plan)
    return PlateDilutionDAGCompiler().compile(typed_plan)


def derive_transfer_series_chains(
    dag: ProtocolDAG,
) -> list[tuple[str, tuple[str, ...], tuple[float, ...]]]:
    """Re-derive ``(series_id, ordered wells, per-step fold factors)`` from ``transfer`` nodes.

    The chain is rebuilt from the nodes themselves (ordered by ``series_step_k``), not from
    ``dag.dilution_series_specs``, so a DAG cannot hide a series by omitting its spec.
    """
    by_sid: dict[str, list[ProtocolStepNode]] = {}
    for nd in dag.nodes:
        if nd.op == "transfer" and nd.series_id is not None and nd.src and nd.dst:
            by_sid.setdefault(nd.series_id, []).append(nd)
    chains: list[tuple[str, tuple[str, ...], tuple[float, ...]]] = []
    for sid in sorted(by_sid):
        steps = sorted(
            by_sid[sid],
            key=lambda n: (n.series_step_k if n.series_step_k is not None else 0, n.step_index),
        )
        wells = [canonical_well(steps[0].src)] if is_plate_well(steps[0].src or "") else [str(steps[0].src)]
        wells.extend(canonical_well(n.dst) if is_plate_well(n.dst or "") else str(n.dst) for n in steps)
        folds = tuple(float(n.fold_factor) if n.fold_factor is not None else 0.0 for n in steps)
        chains.append((sid, tuple(wells), folds))
    return chains


# ---------------------------------------------------------------------------
# Deliverable 3: Deterministic Rules + Formal Mathematical Verifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DAGViolation:
    """Single deterministic rule or formal mathematical invariant violation."""

    code: str
    message: str
    node_ids: tuple[str, ...] = ()
    resource: str | None = None
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "node_ids": list(self.node_ids),
            "resource": self.resource,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class WavefrontConservationCut:
    """Exact volume and solute balance certificate after wavefront ``wavefront_index``."""

    wavefront_index: int
    volume_in_nl: int
    well_volume_nl: int
    waste_volume_nl: int
    reservoir_remaining_nl: int
    solute_in_nmol: float
    well_solute_nmol: float
    waste_solute_nmol: float
    exact_volume_conserved: bool
    exact_solute_conserved: bool


@dataclass(frozen=True)
class PlateDAGVerificationReport:
    """Complete formal verification certificate for a ``ProtocolDAG``."""

    ok: bool
    deterministic_rules_ok: bool
    topological_rank_ok: bool
    conservation_ok: bool
    volume_bounds_ok: bool
    confluence_ok: bool
    bernstein_hazards_ok: bool
    violations: tuple[DAGViolation, ...]
    rank_certificate: Mapping[str, int]
    cycle_witness: tuple[str, ...]
    wavefront_cuts: tuple[WavefrontConservationCut, ...]
    final_well_volumes_nl: tuple[tuple[int, ...], ...]        # (8, 12) int nanoliters
    final_well_solute_nmol: tuple[tuple[float, ...], ...]     # (8, 12) float nanomoles
    final_well_conc_mM: tuple[tuple[float, ...], ...]         # (8, 12) float mM
    schedules_checked: int = 0
    confluence_witness: Mapping[str, Any] = field(default_factory=dict)
    # None: no prompt was checked; True/False: result of the prompt-to-plan fidelity check
    intent_fidelity_ok: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "deterministic_rules_ok": self.deterministic_rules_ok,
            "topological_rank_ok": self.topological_rank_ok,
            "conservation_ok": self.conservation_ok,
            "volume_bounds_ok": self.volume_bounds_ok,
            "confluence_ok": self.confluence_ok,
            "bernstein_hazards_ok": self.bernstein_hazards_ok,
            "violations": [v.to_dict() for v in self.violations],
            "rank_certificate": dict(self.rank_certificate),
            "cycle_witness": list(self.cycle_witness),
            "schedules_checked": self.schedules_checked,
            "confluence_witness": dict(self.confluence_witness),
            "intent_fidelity_ok": self.intent_fidelity_ok,
        }


def _find_cycle_witness(
    nodes: Sequence[ProtocolStepNode],
    edges: Sequence[DependencyEdge],
) -> tuple[str, ...]:
    id_to_idx = {nd.node_id: i for i, nd in enumerate(nodes)}
    adj: list[list[int]] = [[] for _ in range(len(nodes))]
    for e in edges:
        u = id_to_idx.get(e.src)
        v = id_to_idx.get(e.dst)
        if u is not None and v is not None:
            if u == v:
                return (e.src, e.dst)
            adj[u].append(v)

    state = [0] * len(nodes)  # 0=unvisited, 1=visiting, 2=done
    parent = [-1] * len(nodes)

    for start in range(len(nodes)):
        if state[start] != 0:
            continue
        stack: list[tuple[int, int]] = [(start, 0)]
        state[start] = 1
        while stack:
            u, edge_pos = stack[-1]
            if edge_pos < len(adj[u]):
                v = adj[u][edge_pos]
                stack[-1] = (u, edge_pos + 1)
                if state[v] == 1:
                    cycle_ids = [nodes[v].node_id]
                    cur = u
                    rev_chain: list[str] = []
                    while cur != v and cur != -1:
                        rev_chain.append(nodes[cur].node_id)
                        cur = parent[cur]
                    cycle_ids.extend(reversed(rev_chain))
                    cycle_ids.append(nodes[v].node_id)
                    return tuple(cycle_ids)
                if state[v] == 0:
                    parent[v] = u
                    state[v] = 1
                    stack.append((v, 0))
            else:
                state[u] = 2
                stack.pop()
    return ()


class FormalPlateDAGVerifier:
    """Deterministic hygiene rule engine and formal mathematical verifier for ``ProtocolDAG``."""

    def __init__(
        self,
        *,
        require_mix_before_serial_transfer: bool = True,
        require_tenth_ul_alignment: bool = False,
        num_random_schedules: int = 4,
    ) -> None:
        self.require_mix_before_serial_transfer = require_mix_before_serial_transfer
        self.require_tenth_ul_alignment = require_tenth_ul_alignment
        self.num_random_schedules = max(int(num_random_schedules), 0)

    def verify(self, dag: ProtocolDAG) -> PlateDAGVerificationReport:
        violations: list[DAGViolation] = []
        id_to_node: dict[str, ProtocolStepNode] = {}

        # -------------------------------------------------------------------
        # 0. Deterministic Unit, Solute, Pipette Range & Mix Hygiene Rules
        # -------------------------------------------------------------------
        if dag.schema_version != PROTOCOL_DAG_SCHEMA_VERSION:
            violations.append(
                DAGViolation(
                    code="INVALID_SCHEMA_VERSION",
                    message=f"Expected schema_version={PROTOCOL_DAG_SCHEMA_VERSION!r}, got {dag.schema_version!r}",
                )
            )

        for idx, nd in enumerate(dag.nodes):
            if nd.node_id in id_to_node:
                violations.append(
                    DAGViolation(
                        code="DUPLICATE_NODE_ID",
                        message=f"Duplicate node_id {nd.node_id!r}",
                        node_ids=(nd.node_id,),
                    )
                )
            id_to_node[nd.node_id] = nd
            if nd.op not in VALID_DAG_OPS:
                violations.append(
                    DAGViolation(
                        code="INVALID_OP",
                        message=f"Unsupported DAG op {nd.op!r}",
                        node_ids=(nd.node_id,),
                    )
                )
            if not isinstance(nd.volume_nl, int) or isinstance(nd.volume_nl, bool):
                violations.append(
                    DAGViolation(
                        code="NON_INTEGER_NANOLITER",
                        message=f"Node {nd.node_id!r} volume_nl must be int, got {nd.volume_nl!r}",
                        node_ids=(nd.node_id,),
                    )
                )
            if nd.op in VOLUMETRIC_DAG_OPS:
                eff_v = nd.mix_volume_nl if nd.op == "mix" and nd.mix_volume_nl > 0 else nd.volume_nl
                if eff_v <= 0:
                    violations.append(
                        DAGViolation(
                            code="NON_POSITIVE_VOLUME",
                            message=f"Volumetric op {nd.op!r} on {nd.node_id!r} requires volume_nl > 0, got {eff_v}",
                            node_ids=(nd.node_id,),
                        )
                    )
                elif self.require_tenth_ul_alignment and eff_v % NL_PER_TENTH_UL != 0:
                    violations.append(
                        DAGViolation(
                            code="UNALIGNED_TENTH_UL_VOLUME",
                            message=f"Node {nd.node_id!r} volume {eff_v} nL is not aligned to 100 nL (0.1 uL)",
                            node_ids=(nd.node_id,),
                        )
                    )
                if nd.pipette_id not in PIPETTE_RANGES_NL:
                    violations.append(
                        DAGViolation(
                            code="BAD_PIPETTE_RANGE",
                            message=f"Node {nd.node_id!r} has invalid pipette_id={nd.pipette_id} for {eff_v} nL",
                            node_ids=(nd.node_id,),
                        )
                    )
                else:
                    lo_nl, hi_nl = PIPETTE_RANGES_NL[nd.pipette_id]
                    if not (lo_nl <= eff_v <= hi_nl):
                        violations.append(
                            DAGViolation(
                                code="BAD_PIPETTE_RANGE",
                                message=(
                                    f"Node {nd.node_id!r} volume {eff_v} nL outside pipette "
                                    f"{nd.pipette_id} range [{lo_nl}, {hi_nl}] nL"
                                ),
                                node_ids=(nd.node_id,),
                            )
                        )
                if nd.op != "mix" and (not nd.src or not nd.dst or nd.src == nd.dst):
                    violations.append(
                        DAGViolation(
                            code="INVALID_TRANSFER_ENDPOINTS",
                            message=f"Node {nd.node_id!r} requires distinct src and dst, got {nd.src!r}->{nd.dst!r}",
                            node_ids=(nd.node_id,),
                        )
                    )
            if nd.step_index != idx:
                violations.append(
                    DAGViolation(
                        code="INVALID_STEP_INDEX",
                        message=f"Node {nd.node_id!r} step_index={nd.step_index} != position {idx}",
                        node_ids=(nd.node_id,),
                    )
                )

        for cname, v_nl in dag.initial_volumes_nl.items():
            if not isinstance(v_nl, int) or isinstance(v_nl, bool) or v_nl < 0:
                violations.append(
                    DAGViolation(
                        code="INVALID_INITIAL_VOLUME",
                        message=f"Container {cname!r} initial volume must be non-negative int, got {v_nl!r}",
                        resource=cname,
                    )
                )
            pmol = float(dag.initial_solute_pmol.get(cname, 0.0))
            if pmol < 0.0 or (v_nl == 0 and pmol > 0.0):
                violations.append(
                    DAGViolation(
                        code="INVALID_INITIAL_SOLUTE",
                        message=f"Container {cname!r} has invalid initial solute {pmol} pmol at {v_nl} nL",
                        resource=cname,
                    )
                )

        # -------------------------------------------------------------------
        # (a) Topological Rank Certificate & Acyclicity
        # -------------------------------------------------------------------
        rank_violations: list[DAGViolation] = []
        cycle_witness: tuple[str, ...] = ()
        for e in dag.edges:
            if e.src not in id_to_node or e.dst not in id_to_node:
                rank_violations.append(
                    DAGViolation(
                        code="DANGLING_EDGE_ENDPOINT",
                        message=f"Edge ({e.src!r} -> {e.dst!r}) references unknown node",
                        node_ids=(e.src, e.dst),
                    )
                )
            elif e.src == e.dst:
                rank_violations.append(
                    DAGViolation(
                        code="CYCLE_DETECTED",
                        message=f"Self-loop edge ({e.src!r} -> {e.dst!r}) violates DAG acyclicity",
                        node_ids=(e.src, e.dst),
                    )
                )
                cycle_witness = (e.src, e.dst)

        topo_order, calc_layers, rank_cert, _, _, _ = _compute_dag_topology(dag.nodes, dag.edges)
        if not rank_violations and len(topo_order) != len(dag.nodes):
            cycle_witness = _find_cycle_witness(dag.nodes, dag.edges)
            rank_violations.append(
                DAGViolation(
                    code="CYCLE_DETECTED",
                    message=f"Directed cycle detected in ProtocolDAG: {' -> '.join(cycle_witness)}",
                    node_ids=cycle_witness,
                )
            )
        elif not rank_violations:
            for e in dag.edges:
                u_nd = id_to_node[e.src]
                v_nd = id_to_node[e.dst]
                if not (u_nd.topological_rank < v_nd.topological_rank):
                    rank_violations.append(
                        DAGViolation(
                            code="INVALID_TOPOLOGICAL_RANK",
                            message=(
                                f"Edge ({e.src} -> {e.dst}) violates topological rank certificate: "
                                f"tau({e.src})={u_nd.topological_rank} >= tau({e.dst})={v_nd.topological_rank}"
                            ),
                            node_ids=(e.src, e.dst),
                            resource=e.resource,
                        )
                    )
                if not (rank_cert[e.src] < rank_cert[e.dst]):
                    rank_violations.append(
                        DAGViolation(
                            code="INVALID_TOPOLOGICAL_RANK",
                            message=f"Edge ({e.src} -> {e.dst}) failed canonical rank inequality",
                            node_ids=(e.src, e.dst),
                        )
                    )

        topological_rank_ok = len(rank_violations) == 0
        violations.extend(rank_violations)

        # Build transitive reachability bitsets if acyclic
        n = len(dag.nodes)
        reach_bits = [0] * n
        if topological_rank_ok and n > 0:
            id_to_idx = {nd.node_id: i for i, nd in enumerate(dag.nodes)}
            adj_idx: list[list[int]] = [[] for _ in range(n)]
            for e in dag.edges:
                adj_idx[id_to_idx[e.src]].append(id_to_idx[e.dst])
            for nid in reversed(topo_order):
                u = id_to_idx[nid]
                mask = 0
                for v in adj_idx[u]:
                    mask |= (1 << v) | reach_bits[v]
                reach_bits[u] = mask

            # Mix-before-next-serial-transfer hygiene check along serial dilution chains
            if self.require_mix_before_serial_transfer:
                self._check_mix_hygiene(dag, id_to_node, id_to_idx, reach_bits, violations)

        deterministic_rules_ok = all(
            v.code
            not in {
                "INVALID_SCHEMA_VERSION",
                "DUPLICATE_NODE_ID",
                "INVALID_OP",
                "NON_INTEGER_NANOLITER",
                "NON_POSITIVE_VOLUME",
                "UNALIGNED_TENTH_UL_VOLUME",
                "BAD_PIPETTE_RANGE",
                "INVALID_TRANSFER_ENDPOINTS",
                "INVALID_STEP_INDEX",
                "INVALID_INITIAL_VOLUME",
                "INVALID_INITIAL_SOLUTE",
                "MIX_HYGIENE_VIOLATION",
                "TIP_HYGIENE_VIOLATION",
            }
            for v in violations
        )

        # If cyclic or structurally malformed, return early with empty simulation arrays
        if not topological_rank_ok:
            z_vol = tuple(tuple(0 for _ in range(PLATE_COLS)) for _ in range(PLATE_ROWS))
            z_flt = tuple(tuple(0.0 for _ in range(PLATE_COLS)) for _ in range(PLATE_ROWS))
            return PlateDAGVerificationReport(
                ok=False,
                deterministic_rules_ok=deterministic_rules_ok,
                topological_rank_ok=False,
                conservation_ok=False,
                volume_bounds_ok=False,
                confluence_ok=False,
                bernstein_hazards_ok=False,
                violations=tuple(violations),
                rank_certificate=rank_cert,
                cycle_witness=cycle_witness,
                wavefront_cuts=(),
                final_well_volumes_nl=z_vol,
                final_well_solute_nmol=z_flt,
                final_well_conc_mM=z_flt,
                schedules_checked=0,
            )

        # -------------------------------------------------------------------
        # (b) & (c) Wavefront Conservation & [dead_volume_nl, max_volume_nl] Bounds
        # -------------------------------------------------------------------
        conservation_violations: list[DAGViolation] = []
        bounds_violations: list[DAGViolation] = []

        # Verify per-node delta zero-sum conservation
        for nd in dag.nodes:
            delta_sum = sum(int(v) for v in nd.volume_deltas_nl.values())
            if delta_sum != 0:
                conservation_violations.append(
                    DAGViolation(
                        code="VOLUME_CONSERVATION_VIOLATION",
                        message=f"Node {nd.node_id!r} volume_deltas_nl sum to {delta_sum} nL != 0",
                        node_ids=(nd.node_id,),
                    )
                )
            if nd.op in ("prefill_diluent", "load_stock", "dispense_reagent", "transfer", "discard"):
                if nd.src and nd.dst:
                    exp_deltas = {nd.src: -nd.volume_nl, nd.dst: nd.volume_nl}
                    if dict(nd.volume_deltas_nl) != exp_deltas:
                        conservation_violations.append(
                            DAGViolation(
                                code="VOLUME_CONSERVATION_VIOLATION",
                                message=(
                                    f"Node {nd.node_id!r} volume_deltas_nl {dict(nd.volume_deltas_nl)} "
                                    f"mismatch transfer {exp_deltas}"
                                ),
                                node_ids=(nd.node_id,),
                            )
                        )
            if nd.declared_solute_deltas_pmol is not None:
                s_sum = sum(Fraction(Decimal(str(v))) for v in nd.declared_solute_deltas_pmol.values())
                if s_sum != 0:
                    conservation_violations.append(
                        DAGViolation(
                            code="SOLUTE_CONSERVATION_VIOLATION",
                            message=f"Node {nd.node_id!r} declared_solute_deltas_pmol sum to {float(s_sum)} != 0",
                            node_ids=(nd.node_id,),
                        )
                    )

        sim_vol, sim_pmol, cuts = self._simulate_wavefronts_exact(
            dag=dag,
            layers=calc_layers,
            id_to_node=id_to_node,
            conservation_violations=conservation_violations,
            bounds_violations=bounds_violations,
        )

        # Check tip hygiene on the canonical schedule
        self._check_tip_hygiene(dag, topo_order, id_to_node, violations)
        if any(v.code == "TIP_HYGIENE_VIOLATION" for v in violations):
            deterministic_rules_ok = False

        # Verify theoretical C_0 * f^{-(k-1)} geometric dilution series in every series well
        self._check_geometric_dilution_series(dag, sim_vol, sim_pmol, id_to_node, conservation_violations)

        conservation_ok = len(conservation_violations) == 0
        volume_bounds_ok = len(bounds_violations) == 0
        violations.extend(conservation_violations)
        violations.extend(bounds_violations)

        # -------------------------------------------------------------------
        # (d) Bernstein Hazard Completeness & Multi-Schedule Confluence
        # -------------------------------------------------------------------
        hazard_violations: list[DAGViolation] = []
        self._check_bernstein_hazards(dag, reach_bits, hazard_violations)
        bernstein_hazards_ok = len(hazard_violations) == 0
        violations.extend(hazard_violations)

        confluence_violations: list[DAGViolation] = []
        schedules_checked, confluence_witness = self._check_multi_schedule_confluence(
            dag=dag,
            id_to_node=id_to_node,
            ref_vol=sim_vol,
            ref_pmol=sim_pmol,
            confluence_violations=confluence_violations,
            bounds_violations=bounds_violations,
        )
        if bounds_violations and volume_bounds_ok:
            volume_bounds_ok = False
            violations.extend(bounds_violations)

        confluence_ok = bernstein_hazards_ok and len(confluence_violations) == 0
        violations.extend(confluence_violations)

        well_vol_grid: list[tuple[int, ...]] = []
        well_nmol_grid: list[tuple[float, ...]] = []
        well_conc_grid: list[tuple[float, ...]] = []
        for r in range(PLATE_ROWS):
            r_v: list[int] = []
            r_n: list[float] = []
            r_c: list[float] = []
            for c in range(PLATE_COLS):
                w = well_of_index(r * PLATE_COLS + c)
                vn = sim_vol.get(w, 0)
                pm = sim_pmol.get(w, Fraction(0))
                r_v.append(vn)
                r_n.append(float(pm / Fraction(PMOL_PER_NMOL)))
                r_c.append(float(pm / Fraction(vn)) if vn > 0 else 0.0)
            well_vol_grid.append(tuple(r_v))
            well_nmol_grid.append(tuple(r_n))
            well_conc_grid.append(tuple(r_c))

        overall_ok = (
            deterministic_rules_ok
            and topological_rank_ok
            and conservation_ok
            and volume_bounds_ok
            and confluence_ok
        )
        return PlateDAGVerificationReport(
            ok=overall_ok,
            deterministic_rules_ok=deterministic_rules_ok,
            topological_rank_ok=topological_rank_ok,
            conservation_ok=conservation_ok,
            volume_bounds_ok=volume_bounds_ok,
            confluence_ok=confluence_ok,
            bernstein_hazards_ok=bernstein_hazards_ok,
            violations=tuple(violations),
            rank_certificate=rank_cert,
            cycle_witness=cycle_witness,
            wavefront_cuts=tuple(cuts),
            final_well_volumes_nl=tuple(well_vol_grid),
            final_well_solute_nmol=tuple(well_nmol_grid),
            final_well_conc_mM=tuple(well_conc_grid),
            schedules_checked=schedules_checked,
            confluence_witness=confluence_witness,
        )

    def _check_mix_hygiene(
        self,
        dag: ProtocolDAG,
        id_to_node: Mapping[str, ProtocolStepNode],
        id_to_idx: Mapping[str, int],
        reach_bits: Sequence[int],
        violations: list[DAGViolation],
    ) -> None:
        # Every serial transfer (w_{i-1} -> w_i) followed by another transfer out of w_i (w_i -> w_{i+1})
        # or discard(w_i -> waste) must have an intervening mix(w_i) ordered between them.
        xfers_into_well: dict[str, list[ProtocolStepNode]] = {}
        mixes_on_well: dict[str, list[ProtocolStepNode]] = {}
        for nd in dag.nodes:
            if nd.op == "transfer" and nd.dst and is_plate_well(nd.dst):
                xfers_into_well.setdefault(nd.dst, []).append(nd)
            elif nd.op == "mix":
                w = nd.src or nd.dst
                if w:
                    mixes_on_well.setdefault(w, []).append(nd)

        for nd in dag.nodes:
            if nd.op in ("transfer", "discard") and nd.src and nd.src in xfers_into_well:
                v_idx = id_to_idx[nd.node_id]
                for prior_in in xfers_into_well[nd.src]:
                    u_idx = id_to_idx[prior_in.node_id]
                    if (reach_bits[u_idx] & (1 << v_idx)) != 0 or prior_in.series_id == nd.series_id:
                        has_ordered_mix = any(
                            m.mix_cycles >= 1
                            and (reach_bits[u_idx] & (1 << id_to_idx[m.node_id])) != 0
                            and (reach_bits[id_to_idx[m.node_id]] & (1 << v_idx)) != 0
                            for m in mixes_on_well.get(nd.src, [])
                        )
                        if not has_ordered_mix:
                            violations.append(
                                DAGViolation(
                                    code="MIX_HYGIENE_VIOLATION",
                                    message=(
                                        f"Serial transfer {prior_in.node_id!r} into {nd.src} must be mixed "
                                        f"before downstream aspirate/discard {nd.node_id!r}"
                                    ),
                                    node_ids=(prior_in.node_id, nd.node_id),
                                    resource=nd.src,
                                )
                            )

    def _check_tip_hygiene(
        self,
        dag: ProtocolDAG,
        order: Sequence[str],
        id_to_node: Mapping[str, ProtocolStepNode],
        violations: list[DAGViolation],
    ) -> None:
        all_containers = set(dag.initial_volumes_nl) | set(dag.well_capacities_nl)
        vol = {c: int(dag.initial_volumes_nl.get(c, 0)) for c in all_containers}
        pmol = {c: Fraction(Decimal(str(dag.initial_solute_pmol.get(c, 0.0)))) for c in all_containers}
        diluent_set = set(dag.diluent_containers)

        tip_min_conc: dict[str, Fraction] = {}
        tip_touched_solute: set[str] = set()

        for nid in order:
            nd = id_to_node[nid]
            grp = nd.tip_group
            if nd.op == "incubate":
                continue
            if nd.op == "mix":
                w = nd.src or nd.dst or ""
                if grp and vol.get(w, 0) > 0:
                    c_w = pmol.get(w, Fraction(0)) / Fraction(vol[w])
                    if grp in tip_touched_solute and w in diluent_set and c_w == 0:
                        violations.append(
                            DAGViolation(
                                code="TIP_HYGIENE_VIOLATION",
                                message=f"Solute-bearing tip_group {grp!r} dipped into pure diluent {w!r}",
                                node_ids=(nid,),
                                resource=w,
                            )
                        )
                    if c_w > 0:
                        tip_touched_solute.add(grp)
                        if grp not in tip_min_conc or c_w < tip_min_conc[grp]:
                            tip_min_conc[grp] = c_w
                continue

            if not nd.src or not nd.dst:
                continue
            sv = vol.get(nd.src, 0)
            sp = pmol.get(nd.src, Fraction(0))
            c_src = (sp / Fraction(sv)) if sv > 0 else Fraction(0)

            if grp:
                if grp in tip_touched_solute and nd.src in diluent_set and c_src == 0:
                    violations.append(
                        DAGViolation(
                            code="TIP_HYGIENE_VIOLATION",
                            message=f"Solute-contaminated tip_group {grp!r} aspirated from diluent {nd.src!r}",
                            node_ids=(nid,),
                            resource=nd.src,
                        )
                    )
                if grp in tip_min_conc and c_src > tip_min_conc[grp] * Fraction(1001, 1000):
                    violations.append(
                        DAGViolation(
                            code="TIP_HYGIENE_VIOLATION",
                            message=(
                                f"Tip group {grp!r} back-contaminated higher-conc source {nd.src!r} "
                                f"({float(c_src):.4g} mM > {float(tip_min_conc[grp]):.4g} mM)"
                            ),
                            node_ids=(nid,),
                            resource=nd.src,
                        )
                    )

            moved_v = nd.volume_nl
            moved_p = (sp * Fraction(moved_v, sv)) if sv > 0 else Fraction(0)
            vol[nd.src] = sv - moved_v
            pmol[nd.src] = sp - moved_p
            vol[nd.dst] = vol.get(nd.dst, 0) + moved_v
            pmol[nd.dst] = pmol.get(nd.dst, Fraction(0)) + moved_p

            if grp:
                if c_src > 0:
                    tip_touched_solute.add(grp)
                    if grp not in tip_min_conc or c_src < tip_min_conc[grp]:
                        tip_min_conc[grp] = c_src
                if vol[nd.dst] > 0 and pmol[nd.dst] > 0 and nd.dst not in dag.waste_containers:
                    c_dst = pmol[nd.dst] / Fraction(vol[nd.dst])
                    tip_touched_solute.add(grp)
                    if grp not in tip_min_conc or c_dst < tip_min_conc[grp]:
                        tip_min_conc[grp] = c_dst

    def _simulate_wavefronts_exact(
        self,
        *,
        dag: ProtocolDAG,
        layers: Sequence[Sequence[str]],
        id_to_node: Mapping[str, ProtocolStepNode],
        conservation_violations: list[DAGViolation],
        bounds_violations: list[DAGViolation],
    ) -> tuple[dict[str, int], dict[str, Fraction], list[WavefrontConservationCut]]:
        all_c = (
            set(dag.initial_volumes_nl)
            | set(dag.well_capacities_nl)
            | {well_of_index(i) for i in range(NUM_WELLS_96)}
            | set(dag.waste_containers)
            | set(dag.diluent_containers)
        )
        for nd in dag.nodes:
            if nd.src:
                all_c.add(nd.src)
            if nd.dst:
                all_c.add(nd.dst)

        vol: dict[str, int] = {c: int(dag.initial_volumes_nl.get(c, 0)) for c in all_c}
        cap: dict[str, int] = {
            c: int(
                dag.well_capacities_nl.get(
                    c, DEFAULT_WELL_CAPACITY_NL if is_plate_well(c) else DEFAULT_RESERVOIR_CAPACITY_NL
                )
            )
            for c in all_c
        }
        dead: dict[str, int] = {c: int(dag.dead_volumes_nl.get(c, 0)) for c in all_c}
        pmol: dict[str, Fraction] = {
            c: Fraction(Decimal(str(dag.initial_solute_pmol.get(c, 0.0)))) for c in all_c
        }

        waste_set = set(dag.waste_containers)
        reservoir_set = {c for c in all_c if not is_plate_well(c) and c not in waste_set}

        # Check initial [0, max_volume_nl] bounds
        for c in sorted(all_c):
            if vol[c] < 0 or vol[c] > cap[c]:
                bounds_violations.append(
                    DAGViolation(
                        code="WELL_OVERFLOW" if vol[c] > cap[c] else "DEAD_VOLUME_VIOLATION",
                        message=f"Initial volume of {c!r} ({vol[c]} nL) outside [0, {cap[c]}] nL",
                        resource=c,
                    )
                )

        init_total_vol = sum(vol.values())
        init_total_pmol = sum(pmol.values(), Fraction(0))
        init_res_vol = sum(vol[c] for c in reservoir_set)
        init_res_pmol = sum((pmol[c] for c in reservoir_set), Fraction(0))
        init_well_vol = sum(vol[c] for c in all_c if is_plate_well(c))
        init_well_pmol = sum((pmol[c] for c in all_c if is_plate_well(c)), Fraction(0))
        init_waste_vol = sum(vol[c] for c in waste_set)
        init_waste_pmol = sum((pmol[c] for c in waste_set), Fraction(0))

        cuts: list[WavefrontConservationCut] = []

        for wf_idx, layer in enumerate(layers):
            concurrent_draw: dict[str, int] = {}
            concurrent_dispense: dict[str, int] = {}
            pending_moves: list[tuple[ProtocolStepNode, Fraction]] = []

            for nid in layer:
                nd = id_to_node[nid]
                if nd.op == "incubate":
                    continue
                if nd.op == "mix":
                    w = nd.src or nd.dst or ""
                    mv = nd.mix_volume_nl or nd.volume_nl
                    rem_during_mix = vol.get(w, 0) - mv
                    if rem_during_mix < dead.get(w, 0):
                        bounds_violations.append(
                            DAGViolation(
                                code="DEAD_VOLUME_VIOLATION",
                                message=(
                                    f"Mix {nid!r} aspirates {mv} nL from {w!r} holding {vol.get(w, 0)} nL, "
                                    f"leaving {rem_during_mix} nL < dead_volume_nl={dead.get(w, 0)} nL"
                                ),
                                node_ids=(nid,),
                                resource=w,
                            )
                        )
                    continue

                if not nd.src or not nd.dst:
                    continue
                concurrent_draw[nd.src] = concurrent_draw.get(nd.src, 0) + nd.volume_nl
                concurrent_dispense[nd.dst] = concurrent_dispense.get(nd.dst, 0) + nd.volume_nl

                sv_before = vol.get(nd.src, 0)
                sp_before = pmol.get(nd.src, Fraction(0))
                if sv_before > 0 and nd.volume_nl <= sv_before:
                    moved_pmol = sp_before * Fraction(nd.volume_nl, sv_before)
                else:
                    moved_pmol = Fraction(0)

                if nd.declared_solute_deltas_pmol is not None:
                    decl_dst = Fraction(Decimal(str(nd.declared_solute_deltas_pmol.get(nd.dst, 0.0))))
                    if abs(decl_dst - moved_pmol) > Fraction(1, 1_000_000):
                        conservation_violations.append(
                            DAGViolation(
                                code="SOLUTE_CONSERVATION_VIOLATION",
                                message=(
                                    f"Node {nid!r} declared solute transfer {float(decl_dst)} pmol != "
                                    f"physical {float(moved_pmol)} pmol"
                                ),
                                node_ids=(nid,),
                                resource=nd.dst,
                            )
                        )
                pending_moves.append((nd, moved_pmol))

            for src_c, draw_nl in concurrent_draw.items():
                rem_nl = vol.get(src_c, 0) - draw_nl
                if rem_nl < dead.get(src_c, 0):
                    offending = tuple(
                        nid for nid in layer if id_to_node[nid].src == src_c and id_to_node[nid].op != "mix"
                    )
                    bounds_violations.append(
                        DAGViolation(
                            code="DEAD_VOLUME_VIOLATION",
                            message=(
                                f"Wavefront {wf_idx} aspirates {draw_nl} nL from {src_c!r} (start {vol.get(src_c, 0)} nL), "
                                f"leaving {rem_nl} nL < dead_volume_nl={dead.get(src_c, 0)} nL"
                            ),
                            node_ids=offending,
                            resource=src_c,
                            details={
                                "wavefront": wf_idx,
                                "remaining_nl": rem_nl,
                                "dead_volume_nl": dead.get(src_c, 0),
                            },
                        )
                    )

            for dst_c, add_nl in concurrent_dispense.items():
                post_nl = vol.get(dst_c, 0) + add_nl - concurrent_draw.get(dst_c, 0)
                if post_nl > cap.get(dst_c, DEFAULT_WELL_CAPACITY_NL):
                    offending = tuple(
                        nid for nid in layer if id_to_node[nid].dst == dst_c and id_to_node[nid].op != "mix"
                    )
                    bounds_violations.append(
                        DAGViolation(
                            code="WELL_OVERFLOW",
                            message=(
                                f"Wavefront {wf_idx} dispenses into {dst_c!r} reaching {post_nl} nL > "
                                f"max_volume_nl={cap.get(dst_c, DEFAULT_WELL_CAPACITY_NL)} nL"
                            ),
                            node_ids=offending,
                            resource=dst_c,
                            details={
                                "wavefront": wf_idx,
                                "post_volume_nl": post_nl,
                                "max_volume_nl": cap.get(dst_c, DEFAULT_WELL_CAPACITY_NL),
                            },
                        )
                    )

            for nd, moved_pmol in pending_moves:
                assert nd.src is not None and nd.dst is not None
                vol[nd.src] = vol.get(nd.src, 0) - nd.volume_nl
                vol[nd.dst] = vol.get(nd.dst, 0) + nd.volume_nl
                pmol[nd.src] = pmol.get(nd.src, Fraction(0)) - moved_pmol
                pmol[nd.dst] = pmol.get(nd.dst, Fraction(0)) + moved_pmol

            # Check closed-system and assay-subsystem conservation at cut wf_idx
            cur_total_vol = sum(vol.values())
            cur_total_pmol = sum(pmol.values(), Fraction(0))
            cur_res_vol = sum(vol[c] for c in reservoir_set)
            cur_res_pmol = sum((pmol[c] for c in reservoir_set), Fraction(0))
            cur_well_vol = sum(vol[c] for c in all_c if is_plate_well(c))
            cur_well_pmol = sum((pmol[c] for c in all_c if is_plate_well(c)), Fraction(0))
            cur_waste_vol = sum(vol[c] for c in waste_set)
            cur_waste_pmol = sum((pmol[c] for c in waste_set), Fraction(0))

            vol_in_nl = init_well_vol + init_waste_vol + (init_res_vol - cur_res_vol)
            solute_in_pmol = init_well_pmol + init_waste_pmol + (init_res_pmol - cur_res_pmol)

            vol_ok = (cur_total_vol == init_total_vol) and (vol_in_nl == cur_well_vol + cur_waste_vol)
            sol_ok = (cur_total_pmol == init_total_pmol) and (
                solute_in_pmol == cur_well_pmol + cur_waste_pmol
            )
            if not vol_ok:
                conservation_violations.append(
                    DAGViolation(
                        code="VOLUME_CONSERVATION_VIOLATION",
                        message=(
                            f"Wavefront {wf_idx} volume conservation failed: volume_in={vol_in_nl} nL != "
                            f"wells({cur_well_vol}) + waste({cur_waste_vol})"
                        ),
                    )
                )
            if not sol_ok:
                conservation_violations.append(
                    DAGViolation(
                        code="SOLUTE_CONSERVATION_VIOLATION",
                        message=(
                            f"Wavefront {wf_idx} solute conservation failed: solute_in={float(solute_in_pmol)/1000.0} nmol != "
                            f"wells + waste"
                        ),
                    )
                )

            cuts.append(
                WavefrontConservationCut(
                    wavefront_index=wf_idx,
                    volume_in_nl=vol_in_nl,
                    well_volume_nl=cur_well_vol,
                    waste_volume_nl=cur_waste_vol,
                    reservoir_remaining_nl=cur_res_vol,
                    solute_in_nmol=float(solute_in_pmol / Fraction(PMOL_PER_NMOL)),
                    well_solute_nmol=float(cur_well_pmol / Fraction(PMOL_PER_NMOL)),
                    waste_solute_nmol=float(cur_waste_pmol / Fraction(PMOL_PER_NMOL)),
                    exact_volume_conserved=vol_ok,
                    exact_solute_conserved=sol_ok,
                )
            )

        return vol, pmol, cuts

    def _check_geometric_dilution_series(
        self,
        dag: ProtocolDAG,
        sim_vol: Mapping[str, int],
        sim_pmol: Mapping[str, Fraction],
        id_to_node: Mapping[str, ProtocolStepNode],
        conservation_violations: list[DAGViolation],
    ) -> None:
        # Do not trust dilution_series_specs alone: re-derive every series from its transfer chain
        # and require a declared spec that matches it, so dropping or editing a spec is not silent.
        spec_by_id = {str(s.get("series_id")): s for s in dag.dilution_series_specs}
        for sid, chain_wells, chain_folds in derive_transfer_series_chains(dag):
            spec = spec_by_id.get(sid)
            if spec is None:
                conservation_violations.append(
                    DAGViolation(
                        code="SERIES_SPEC_MISSING",
                        message=(
                            f"Transfer chain {sid!r} over {list(chain_wells)} has no matching "
                            f"dilution_series_specs entry"
                        ),
                        resource=chain_wells[0] if chain_wells else None,
                    )
                )
                continue
            spec_wells = tuple(canonical_well(str(w)) for w in spec.get("wells", []))
            spec_fold = float(spec.get("fold_factor", 0.0))
            if spec_wells != chain_wells or any(
                not math.isclose(f, spec_fold, rel_tol=1e-9) for f in chain_folds
            ):
                conservation_violations.append(
                    DAGViolation(
                        code="SERIES_SPEC_MISMATCH",
                        message=(
                            f"Series {sid!r} spec wells={list(spec_wells)} fold={spec_fold} != transfer chain "
                            f"wells={list(chain_wells)} node folds={sorted(set(chain_folds))}"
                        ),
                        resource=chain_wells[0] if chain_wells else None,
                    )
                )

        for spec in dag.dilution_series_specs:
            wells = [str(w) for w in spec.get("wells", [])]
            if not wells:
                continue
            fold = Fraction(Decimal(str(spec["fold_factor"])))
            c0 = Fraction(Decimal(str(spec["starting_conc_mM"])))
            if fold <= 0:
                conservation_violations.append(
                    DAGViolation(
                        code="DILUTION_SERIES_MISMATCH",
                        message=f"Series {spec.get('series_id')!r} has non-positive fold_factor={float(fold)}",
                    )
                )
                continue
            for idx_k, w in enumerate(wells):
                v_w = sim_vol.get(w, 0)
                p_w = sim_pmol.get(w, Fraction(0))
                actual_c = (p_w / Fraction(v_w)) if v_w > 0 else Fraction(0)
                expected_c = c0 / (fold ** idx_k)
                if not math.isclose(float(actual_c), float(expected_c), rel_tol=1e-9, abs_tol=1e-12):
                    conservation_violations.append(
                        DAGViolation(
                            code="DILUTION_SERIES_MISMATCH",
                            message=(
                                f"Well {w} in series {spec.get('series_id')!r} (k={idx_k + 1}) has "
                                f"final conc {float(actual_c):.8g} mM != theoretical C0*f^-(k-1) = "
                                f"{float(expected_c):.8g} mM"
                            ),
                            resource=w,
                        )
                    )

        for nd in dag.nodes:
            if nd.expected_post_conc_mM is not None:
                target_w = nd.dst if nd.op == "transfer" else (nd.src or "")
                if target_w and is_plate_well(target_w) and sim_vol.get(target_w, 0) > 0:
                    actual_c = float(sim_pmol.get(target_w, Fraction(0)) / Fraction(sim_vol[target_w]))
                    if not math.isclose(actual_c, nd.expected_post_conc_mM, rel_tol=1e-6, abs_tol=1e-9):
                        conservation_violations.append(
                            DAGViolation(
                                code="DILUTION_SERIES_MISMATCH",
                                message=(
                                    f"Node {nd.node_id!r} expected_post_conc_mM={nd.expected_post_conc_mM:.8g} "
                                    f"!= actual well {target_w} final conc {actual_c:.8g} mM"
                                ),
                                node_ids=(nd.node_id,),
                                resource=target_w,
                            )
                        )

    def _check_bernstein_hazards(
        self,
        dag: ProtocolDAG,
        reach_bits: Sequence[int],
        hazard_violations: list[DAGViolation],
    ) -> None:
        n = len(dag.nodes)
        waste_set = set(dag.waste_containers)
        reads_list: list[set[str]] = []
        writes_list: list[set[str]] = []

        for nd in dag.nodes:
            r_set = set(nd.reads_resources)
            w_set = set(nd.writes_resources)
            # Infer physical reads/writes from src/dst so omitting resource annotations cannot hide a race
            if nd.op == "mix":
                target = nd.src or nd.dst
                if target:
                    r_set.add(target)
                    w_set.add(target)
            elif nd.op in ("prefill_diluent", "load_stock", "dispense_reagent", "transfer", "discard"):
                if nd.src:
                    r_set.add(nd.src)
                    if is_plate_well(nd.src):
                        w_set.add(nd.src)
                if nd.dst and nd.dst not in waste_set:
                    w_set.add(nd.dst)
            reads_list.append(r_set)
            writes_list.append(w_set)

        for i in range(n):
            for j in range(i + 1, n):
                ordered = ((reach_bits[i] & (1 << j)) != 0) or ((reach_bits[j] & (1 << i)) != 0)
                if ordered:
                    continue
                raw_res = writes_list[i] & reads_list[j]
                war_res = reads_list[i] & writes_list[j]
                waw_res = writes_list[i] & writes_list[j]
                conflict = sorted(raw_res | war_res | waw_res)
                if conflict:
                    res = conflict[0]
                    kind = "RAW" if res in raw_res else ("WAR" if res in war_res else "WAW")
                    hazard_violations.append(
                        DAGViolation(
                            code="MISSING_BERNSTEIN_HAZARD",
                            message=(
                                f"Unordered {kind} hazard on shared resource {res!r} between concurrent nodes "
                                f"{dag.nodes[i].node_id!r} and {dag.nodes[j].node_id!r}"
                            ),
                            node_ids=(dag.nodes[i].node_id, dag.nodes[j].node_id),
                            resource=res,
                            details={"hazard_kind": kind},
                        )
                    )

    def _generate_extremal_and_random_schedules(self, dag: ProtocolDAG) -> list[tuple[str, list[str]]]:
        n = len(dag.nodes)
        if n == 0:
            return [("empty", [])]

        id_to_idx = {nd.node_id: i for i, nd in enumerate(dag.nodes)}
        adj: list[list[int]] = [[] for _ in range(n)]
        base_indeg = [0] * n
        seen: set[tuple[int, int]] = set()
        for e in dag.edges:
            u, v = id_to_idx[e.src], id_to_idx[e.dst]
            if (u, v) not in seen:
                seen.add((u, v))
                adj[u].append(v)
                base_indeg[v] += 1

        def _kahn_with_key(key_fn: Callable[[int], tuple[Any, ...]]) -> list[str]:
            indeg = list(base_indeg)
            heap: list[tuple[tuple[Any, ...], int]] = [
                (key_fn(i), i) for i in range(n) if indeg[i] == 0
            ]
            heapq.heapify(heap)
            out: list[str] = []
            while heap:
                _, u = heapq.heappop(heap)
                out.append(dag.nodes[u].node_id)
                for v in adj[u]:
                    indeg[v] -= 1
                    if indeg[v] == 0:
                        heapq.heappush(heap, (key_fn(v), v))
            return out

        schedules: list[tuple[str, list[str]]] = [
            (
                "row_major_serial",
                _kahn_with_key(
                    lambda i: (
                        dag.nodes[i].channel_lane if dag.nodes[i].channel_lane is not None else -1,
                        i,
                    )
                ),
            ),
            (
                "reverse_row_serial",
                _kahn_with_key(
                    lambda i: (
                        -(dag.nodes[i].channel_lane if dag.nodes[i].channel_lane is not None else 99),
                        -i,
                    )
                ),
            ),
            (
                "wavefront_8channel",
                _kahn_with_key(
                    lambda i: (
                        dag.nodes[i].topological_rank,
                        dag.nodes[i].channel_lane if dag.nodes[i].channel_lane is not None else 99,
                        i,
                    )
                ),
            ),
        ]

        rng = random.Random(0)
        for s_idx in range(self.num_random_schedules):
            prios = [rng.random() for _ in range(n)]
            schedules.append((f"random_topo_{s_idx}", _kahn_with_key(lambda i, p=prios: (p[i], i))))
        return schedules

    def _simulate_linear_schedule(
        self,
        dag: ProtocolDAG,
        order: Sequence[str],
        id_to_node: Mapping[str, ProtocolStepNode],
    ) -> tuple[dict[str, int], dict[str, Fraction], DAGViolation | None]:
        all_c = (
            set(dag.initial_volumes_nl)
            | set(dag.well_capacities_nl)
            | {well_of_index(i) for i in range(NUM_WELLS_96)}
            | set(dag.waste_containers)
            | set(dag.diluent_containers)
        )
        for nd in dag.nodes:
            if nd.src:
                all_c.add(nd.src)
            if nd.dst:
                all_c.add(nd.dst)

        vol = {c: int(dag.initial_volumes_nl.get(c, 0)) for c in all_c}
        cap = {
            c: int(
                dag.well_capacities_nl.get(
                    c, DEFAULT_WELL_CAPACITY_NL if is_plate_well(c) else DEFAULT_RESERVOIR_CAPACITY_NL
                )
            )
            for c in all_c
        }
        dead = {c: int(dag.dead_volumes_nl.get(c, 0)) for c in all_c}
        pmol = {c: Fraction(Decimal(str(dag.initial_solute_pmol.get(c, 0.0)))) for c in all_c}
        first_bound_err: DAGViolation | None = None

        for nid in order:
            nd = id_to_node[nid]
            if nd.op in ("incubate", "mix"):
                continue
            if not nd.src or not nd.dst:
                continue
            sv = vol.get(nd.src, 0)
            sp = pmol.get(nd.src, Fraction(0))
            if sv - nd.volume_nl < dead.get(nd.src, 0) and first_bound_err is None:
                first_bound_err = DAGViolation(
                    code="DEAD_VOLUME_VIOLATION",
                    message=(
                        f"Schedule step {nid!r} leaves {sv - nd.volume_nl} nL < "
                        f"dead_volume_nl={dead.get(nd.src, 0)} nL in {nd.src!r}"
                    ),
                    node_ids=(nid,),
                    resource=nd.src,
                )
            actual_move = min(max(sv, 0), nd.volume_nl) if sv < nd.volume_nl else nd.volume_nl
            moved_p = (sp * Fraction(actual_move, sv)) if sv > 0 else Fraction(0)
            vol[nd.src] = sv - nd.volume_nl
            pmol[nd.src] = sp - moved_p
            vol[nd.dst] = vol.get(nd.dst, 0) + nd.volume_nl
            pmol[nd.dst] = pmol.get(nd.dst, Fraction(0)) + moved_p
            if vol[nd.dst] > cap.get(nd.dst, DEFAULT_WELL_CAPACITY_NL) and first_bound_err is None:
                first_bound_err = DAGViolation(
                    code="WELL_OVERFLOW",
                    message=f"Schedule step {nid!r} overflows {nd.dst!r} to {vol[nd.dst]} nL",
                    node_ids=(nid,),
                    resource=nd.dst,
                )
        return vol, pmol, first_bound_err

    def _check_multi_schedule_confluence(
        self,
        *,
        dag: ProtocolDAG,
        id_to_node: Mapping[str, ProtocolStepNode],
        ref_vol: Mapping[str, int],
        ref_pmol: Mapping[str, Fraction],
        confluence_violations: list[DAGViolation],
        bounds_violations: list[DAGViolation],
    ) -> tuple[int, dict[str, Any]]:
        schedules = self._generate_extremal_and_random_schedules(dag)
        plate_wells = [well_of_index(i) for i in range(NUM_WELLS_96)]
        witness: dict[str, Any] = {}

        for sched_name, order in schedules:
            s_vol, s_pmol, bound_err = self._simulate_linear_schedule(dag, order, id_to_node)
            if bound_err is not None and not bounds_violations:
                bounds_violations.append(bound_err)
            for w in plate_wells:
                if s_vol[w] != ref_vol[w] or s_pmol[w] != ref_pmol[w]:
                    witness = {
                        "diverging_schedule": sched_name,
                        "schedule_order": order,
                        "well": w,
                        "schedule_vol_nl": s_vol[w],
                        "wavefront_vol_nl": ref_vol[w],
                        "schedule_solute_nmol": float(s_pmol[w] / Fraction(PMOL_PER_NMOL)),
                        "wavefront_solute_nmol": float(ref_pmol[w] / Fraction(PMOL_PER_NMOL)),
                    }
                    confluence_violations.append(
                        DAGViolation(
                            code="NON_CONFLUENT_SCHEDULES",
                            message=(
                                f"Schedule {sched_name!r} diverged from wavefront state at well {w}: "
                                f"({s_vol[w]} nL, {float(s_pmol[w])/1000.0:.6g} nmol) != "
                                f"({ref_vol[w]} nL, {float(ref_pmol[w])/1000.0:.6g} nmol)"
                            ),
                            resource=w,
                            details=witness,
                        )
                    )
                    return len(schedules), witness

        return len(schedules), {"all_schedules_identical": True, "schedule_names": [s[0] for s in schedules]}


# ---------------------------------------------------------------------------
# Deliverable 2: Pluggable LLM Backend, Shorthand Parser & CEGAR Repair Loop
# ---------------------------------------------------------------------------


class LLMBackend(Protocol):
    """Pluggable structured-JSON backend for plate-map and serial-dilution compilation."""

    def generate_plan_json(
        self,
        prompt: str,
        repair_feedback: str | None = None,
    ) -> Mapping[str, Any]: ...


class CallableLLMBackend:
    """Adapter wrapping a Python callable ``(prompt, repair_feedback) -> dict | str``."""

    def __init__(self, fn: Callable[[str, str | None], Mapping[str, Any] | str]) -> None:
        self._fn = fn

    def generate_plan_json(
        self,
        prompt: str,
        repair_feedback: str | None = None,
    ) -> Mapping[str, Any]:
        raw = self._fn(prompt, repair_feedback)
        if isinstance(raw, str):
            parsed = json.loads(raw)
            if not isinstance(parsed, Mapping):
                raise ValueError("LLM backend JSON response must decode to an object")
            return parsed
        return raw


class HTTPJSONLLMBackend:
    """Stdlib ``urllib.request`` structured JSON client for OpenAI, Gemini, and Anthropic APIs."""

    SYSTEM_PROMPT = (
        "You compile wet-lab 96-well plate pre-fill and serial-dilution shorthand into strict JSON "
        "matching PlateDilutionPlan: {protocol_id, fills:[{wells, volume_nl, source_id, conc_mM, "
        "is_diluent, mix_cycles}], series:[{series_id, wells, fold_factor, transfer_volume_nl, "
        "mix_cycles, discard_final_volume_nl}]}. Use exact integer nanoliters (1 uL = 1000 nL). "
        "If any volume or concentration is vague/unspecified, return {\"ambiguous_error\": \"reason\"}."
    )

    def __init__(
        self,
        provider: str = "openai",
        *,
        model: str | None = None,
        api_key: str | None = None,
        endpoint: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.provider = provider.strip().lower()
        self.timeout_s = float(timeout_s)
        if self.provider == "openai":
            self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
            self.model = _resolve_llm_model(model)
            self.endpoint = endpoint or "https://api.openai.com/v1/chat/completions"
        elif self.provider == "gemini":
            self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
            self.model = _resolve_llm_model(model)
            self.endpoint = endpoint or (
                f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
            )
        elif self.provider == "anthropic":
            self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
            self.model = _resolve_llm_model(model)
            self.endpoint = endpoint or "https://api.anthropic.com/v1/messages"
        else:
            raise ValueError(f"Unsupported LLM provider {provider!r}; expected 'openai', 'gemini', or 'anthropic'")

        if not self.api_key:
            raise ValueError(f"Missing API key for provider {self.provider!r}")

    def generate_plan_json(
        self,
        prompt: str,
        repair_feedback: str | None = None,
    ) -> Mapping[str, Any]:
        user_msg = prompt if not repair_feedback else f"{prompt}\n\nVERIFIER COUNTEREXAMPLE:\n{repair_feedback}"
        headers = {"Content-Type": "application/json"}

        if self.provider == "openai":
            headers["Authorization"] = f"Bearer {self.api_key}"
            body = {
                "model": self.model,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                "temperature": 0.0,
            }
            url = self.endpoint
        elif self.provider == "gemini":
            sep = "&" if "?" in self.endpoint else "?"
            url = f"{self.endpoint}{sep}key={self.api_key}"
            body = {
                "systemInstruction": {"parts": [{"text": self.SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
            }
        else:
            headers["x-api-key"] = self.api_key
            headers["anthropic-version"] = "2023-06-01"
            url = self.endpoint
            body = {
                "model": self.model,
                "max_tokens": 2048,
                "system": self.SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": user_msg}],
                "temperature": 0.0,
            }

        req = urllib.request.Request(
            url=url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                resp_json = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"HTTP LLM request failed for {self.provider}: {exc}") from exc

        if self.provider == "openai":
            text = resp_json["choices"][0]["message"]["content"]
        elif self.provider == "gemini":
            text = resp_json["candidates"][0]["content"]["parts"][0]["text"]
        else:
            text = resp_json["content"][0]["text"]

        parsed = json.loads(text)
        if not isinstance(parsed, Mapping):
            raise ValueError("Structured LLM response did not decode to a JSON object")
        return parsed


class ShorthandPlateDilutionBackend:
    """Deterministic offline compiler for non-standard plate-map and serial-dilution shorthand."""

    _VOL_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(nL|uL|\u00b5L|\u03bcL|mL|L)\b", re.IGNORECASE)
    _CONC_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(mM|uM|\u00b5M|\u03bcM|nM|M|x)\b")
    _FOLD_RE = re.compile(r"(?:(\d+(?:\.\d+)?)\s*-\s*fold|\b1\s*:\s*(\d+(?:\.\d+)?)\b)", re.IGNORECASE)
    _MIX_RE = re.compile(
        r"(?:(\d+)\s*x\s*(?:(\d+(?:\.\d+)?)\s*(nL|uL|\u00b5L|\u03bcL|mL)\s*)?mix"
        r"|mix(?:ing)?\s*(\d+)\s*(?:x|times|cycles))",
        re.IGNORECASE,
    )
    _WELL_EXPR_PAT = (
        r"(?:rows?\s+[A-Ha-h](?:\s*(?:[-:.]{1,2}|to|through)\s*[A-Ha-h])?"
        r"(?:\s*,?\s*col(?:umn)?s?\s+\d{1,2}(?:\s*(?:[-:.]{1,2}|to|through)\s*\d{1,2})?)?"
        r"|col(?:umn)?s?\s+\d{1,2}(?:\s*(?:[-:.]{1,2}|to|through)\s*\d{1,2})?"
        r"(?:\s*,?\s*rows?\s+[A-Ha-h](?:\s*(?:[-:.]{1,2}|to|through)\s*[A-Ha-h])?)?"
        r"|[A-Ha-h]\d{1,2}\s*(?::|\.\.|-|to|through)\s*[A-Ha-h]\d{1,2}"
        r"|[A-Ha-h]\d{1,2}(?:\s*,\s*[A-Ha-h]\d{1,2})*)"
    )

    def generate_plan_json(
        self,
        prompt: str,
        repair_feedback: str | None = None,
    ) -> dict[str, Any]:
        text = prompt.strip()
        if not text:
            raise AmbiguousDilutionSpecError("Empty shorthand protocol specification")

        for pat in _VAGUE_PATTERNS:
            m = pat.search(text)
            if m:
                raise AmbiguousDilutionSpecError(
                    f"Ambiguous or unspecified quantity/manner {m.group(0)!r} in shorthand specification"
                )

        ambient_temp_c = 25.0
        if re.search(r"\bon\s+ice\b|\bice-cold\b|\bat\s+4\s*C\b", text, re.IGNORECASE):
            ambient_temp_c = 4.0
        elif re.search(r"\bRT\b|\broom\s+temp(?:erature)?\b", text, re.IGNORECASE):
            ambient_temp_c = 25.0

        incubate_temp_c: float | None = None
        incubate_duration_s = 0

        clauses = self._split_and_normalize_retroactive_clauses(text)
        fills: list[PlateFillSpec] = []
        raw_series_clauses: list[str] = []
        raw_discard_clauses: list[tuple[list[str], int]] = []

        for clause in clauses:
            c_strip = clause.strip(" ,.;")
            if not c_strip:
                continue

            # Extract embedded "(except ...)" overrides BEFORE splitting or classifying outer clause
            except_overrides: list[tuple[list[str], str | None]] = []
            for ex_m in re.finditer(r"\(\s*except\s+([^)]+)\)", c_strip, flags=re.IGNORECASE):
                except_overrides.append(self._parse_except_clause(ex_m.group(1).strip()))
            c_no_except = re.sub(
                r"\(\s*except\s+([^)]+)\)",
                " ",
                c_strip,
                flags=re.IGNORECASE,
            )
            inline_except = re.search(r"\bexcept\s+(.+)$", c_no_except, flags=re.IGNORECASE)
            if inline_except and not re.search(r"\bserial\s+dilution\b", c_no_except, flags=re.IGNORECASE):
                except_overrides.append(self._parse_except_clause(inline_except.group(1).strip()))
                c_no_except = c_no_except[: inline_except.start()].strip()

            excluded_wells: set[str] = set()
            override_fills: list[PlateFillSpec] = []
            for ex_wells, ex_action in except_overrides:
                excluded_wells.update(ex_wells)
                if ex_action:
                    override_fills.append(self._parse_fill_action(ex_action, default_wells=ex_wells))

            lower_c = c_no_except.lower()
            if re.search(r"\bincubat(?:e|ing)\b", lower_c):
                incubate_temp_c, incubate_duration_s = self._parse_incubate_clause(c_no_except, ambient_temp_c)
            elif re.search(r"\bdiscard\b|\baspirate\s+to\s+waste\b|\bremove\b.*\bwaste\b", lower_c):
                raw_discard_clauses.append(self._parse_discard_clause(c_no_except))
            elif re.search(r"\bserial\s+dilution\b|\bdilut(?:e|ion|ing)\b", lower_c):
                raw_series_clauses.append(c_no_except)
            elif re.search(r"\b(?:pre-?fill|fill|load|dispense|add|transfer|aliquot|seed)\b", lower_c):
                # Support compound "pre-fill ... and load ..." within a single clause
                sub_parts = re.split(
                    r"\s+and\s+(?=(?:pre-?fill|fill|load|dispense|add|aliquot)\b)",
                    c_no_except,
                    flags=re.IGNORECASE,
                )
                for sp in sub_parts:
                    fill_spec = self._parse_fill_action(sp, excluded_wells=excluded_wells)
                    fills.append(fill_spec)
            else:
                raise AmbiguousDilutionSpecError(f"Unrecognized or underspecified protocol clause: {c_strip!r}")

            fills.extend(override_fills)

        # Resolve serial dilution clauses against pre-filled volumes & stock concentrations
        prefill_vol_by_well: dict[str, int] = {}
        stock_vol_by_well: dict[str, int] = {}
        stock_conc_by_well: dict[str, Fraction] = {}
        for f in fills:
            for w in f.wells:
                if f.is_diluent and f.conc_mM == 0.0:
                    prefill_vol_by_well[w] = prefill_vol_by_well.get(w, 0) + f.volume_nl
                else:
                    stock_vol_by_well[w] = stock_vol_by_well.get(w, 0) + f.volume_nl
                    stock_conc_by_well[w] = Fraction(Decimal(str(f.conc_mM)))

        discard_map: dict[str, int] = {}
        for d_wells, d_vol in raw_discard_clauses:
            for w in d_wells:
                discard_map[w] = discard_map.get(w, 0) + d_vol

        series_list: list[SerialDilutionSeries] = []
        for s_clause in raw_series_clauses:
            built_fills, built_series = self._parse_series_clause(
                s_clause,
                prefill_vol_by_well=prefill_vol_by_well,
                stock_vol_by_well=stock_vol_by_well,
                stock_conc_by_well=stock_conc_by_well,
                discard_map=discard_map,
            )
            fills.extend(built_fills)
            series_list.extend(built_series)

        # Any standalone discard not attached to a serial dilution series becomes a transfer to waste
        covered_discards = {s.wells[-1] for s in series_list if s.discard_final_volume_nl > 0}
        for w, d_vol in discard_map.items():
            if w not in covered_discards:
                series_match = [s for s in series_list if s.wells[-1] == w]
                if series_match:
                    idx_s = series_list.index(series_match[0])
                    series_list[idx_s] = dataclasses.replace(series_match[0], discard_final_volume_nl=d_vol)

        if not fills and not series_list:
            raise AmbiguousDilutionSpecError(f"No actionable plate-fill or dilution operations in {text!r}")

        plan = PlateDilutionPlan(
            protocol_id="shorthand_plate_dilution",
            fills=tuple(fills),
            series=tuple(series_list),
            incubate_temp_c=incubate_temp_c,
            incubate_duration_s=incubate_duration_s,
            ambient_temp_c=ambient_temp_c,
        )
        return plan.to_dict()

    def _split_and_normalize_retroactive_clauses(self, text: str) -> list[str]:
        # Split top-level sentences on ';' or '. ' while preserving decimal numbers like '0.5 mL'
        raw_segments = re.split(r";|\.(?=\s+[A-Za-z])", text)
        ordered_clauses: list[str] = []

        for seg in raw_segments:
            s = seg.strip()
            if not s:
                continue

            # Pattern 1: "Before / Prior to <Clause B>, <Clause A>" -> [Clause A, Clause B]
            m_before = re.match(
                r"^(?:before|prior\s+to)\s+(.+?),\s*((?:pre-?fill|fill|load|dispense|add|run|aliquot|seed)\b.+)$",
                s,
                flags=re.IGNORECASE,
            )
            if m_before:
                clause_b = self._gerund_to_imperative(m_before.group(1).strip())
                clause_a = m_before.group(2).strip()
                ordered_clauses.extend(self._split_then_clauses(clause_a))
                ordered_clauses.extend(self._split_then_clauses(clause_b))
                continue

            # Pattern 2: "After <Clause A>, <Clause B>" -> [Clause A, Clause B]
            m_after_lead = re.match(
                r"^after\s+(.+?),\s*((?:pre-?fill|fill|load|dispense|add|run|discard|incubate)\b.+)$",
                s,
                flags=re.IGNORECASE,
            )
            if m_after_lead:
                clause_a = self._gerund_to_imperative(m_after_lead.group(1).strip())
                clause_b = m_after_lead.group(2).strip()
                ordered_clauses.extend(self._split_then_clauses(clause_a))
                ordered_clauses.extend(self._split_then_clauses(clause_b))
                continue

            # Pattern 3: "<Clause B> after <Clause A>" -> [Clause A, Clause B]
            m_after = re.split(
                r"\s+after\s+(?=(?:pre-?filling|filling|loading|dispensing|adding|running)\b)",
                s,
                maxsplit=1,
                flags=re.IGNORECASE,
            )
            if len(m_after) == 2:
                clause_b = m_after[0].strip()
                clause_a = self._gerund_to_imperative(m_after[1].strip())
                ordered_clauses.extend(self._split_then_clauses(clause_a))
                ordered_clauses.extend(self._split_then_clauses(clause_b))
                continue

            ordered_clauses.extend(self._split_then_clauses(s))

        return ordered_clauses

    @staticmethod
    def _gerund_to_imperative(clause: str) -> str:
        replacements = (
            (r"(^|\band\s+)running\b", r"\1run"),
            (r"(^|\band\s+)pre-?filling\b", r"\1pre-fill"),
            (r"(^|\band\s+)filling\b", r"\1fill"),
            (r"(^|\band\s+)loading\b", r"\1load"),
            (r"(^|\band\s+)dispensing\b", r"\1dispense"),
            (r"(^|\band\s+)adding\b", r"\1add"),
            (r"(^|\band\s+)discarding\b", r"\1discard"),
        )
        out = clause
        for pat, rep in replacements:
            out = re.sub(pat, rep, out, flags=re.IGNORECASE)
        return out

    @staticmethod
    def _split_then_clauses(segment: str) -> list[str]:
        parts = re.split(
            r"(?:,\s*then\s+|\bthen\s+|,\s*(?=(?:run|discard|incubate)\b))",
            segment,
            flags=re.IGNORECASE,
        )
        return [p.strip() for p in parts if p.strip()]

    def _parse_except_clause(self, inner: str) -> tuple[list[str], str | None]:
        m = re.match(
            rf"^({self._WELL_EXPR_PAT})\s*(?:(?:gets?|receives?)\s+(.+))?$",
            inner.strip(),
            flags=re.IGNORECASE,
        )
        if not m:
            raise AmbiguousDilutionSpecError(f"Could not parse 'except' override clause: {inner!r}")
        wells = expand_well_range(m.group(1))
        rest = m.group(2).strip() if m.group(2) else None
        return wells, rest

    def _extract_wells_from_clause(self, clause: str) -> list[str]:
        matches = list(re.finditer(self._WELL_EXPR_PAT, clause, flags=re.IGNORECASE))
        if not matches:
            raise AmbiguousDilutionSpecError(f"No valid 96-well target found in clause: {clause!r}")
        wells: list[str] = []
        seen: set[str] = set()
        for m in matches:
            for w in expand_well_range(m.group(0)):
                if w not in seen:
                    seen.add(w)
                    wells.append(w)
        return wells

    def _parse_fill_action(
        self,
        clause: str,
        *,
        default_wells: Sequence[str] | None = None,
        excluded_wells: set[str] | None = None,
    ) -> PlateFillSpec:
        vol_m = self._VOL_RE.search(clause)
        if not vol_m:
            raise AmbiguousDilutionSpecError(f"Missing explicit volume in dispense clause: {clause!r}")
        vol_nl = parse_volume_to_nl(vol_m.group(1), vol_m.group(2))

        wells = list(default_wells) if default_wells is not None else self._extract_wells_from_clause(clause)
        if excluded_wells:
            wells = [w for w in wells if w not in excluded_wells]
        if not wells:
            raise AmbiguousDilutionSpecError(f"All target wells were excluded in clause: {clause!r}")

        conc_m = self._CONC_RE.search(clause)
        conc_frac = parse_conc_to_mM(conc_m.group(1), conc_m.group(2)) if conc_m else None

        mix_cycles = 0
        mix_vol_nl = 0
        mix_m = self._MIX_RE.search(clause)
        if mix_m:
            mix_cycles = int(mix_m.group(1) or mix_m.group(4))
            if mix_m.group(2) and mix_m.group(3):
                mix_vol_nl = parse_volume_to_nl(mix_m.group(2), mix_m.group(3))

        lower = clause.lower()
        detected_diluent: str | None = None
        for kw in sorted(_DILUENT_KEYWORDS, key=len, reverse=True):
            if re.search(rf"\b{re.escape(kw)}\b", lower):
                detected_diluent = kw.upper() if kw in ("pbs", "h2o", "ddh2o", "hepes") else kw
                break

        is_prefill_verb = bool(re.search(r"\bpre-?fill\b", lower))
        if conc_frac is not None and conc_frac > 0:
            # Explicit concentrated stock
            stock_label = "stock"
            m_name = re.search(
                r"(?:mM|uM|\u00b5M|\u03bcM|nM|M|x)\s+([A-Za-z0-9_-]+)",
                clause,
            )
            if m_name and m_name.group(1).lower() not in ("into", "in", "to", "across", "at", "on"):
                stock_label = m_name.group(1)
            src_id = f"stock:{stock_label}" if not stock_label.startswith("stock:") else stock_label
            return PlateFillSpec(
                wells=tuple(wells),
                volume_nl=vol_nl,
                source_id=src_id,
                conc_mM=float(conc_frac),
                is_diluent=False,
                mix_cycles=mix_cycles,
                mix_volume_nl=mix_vol_nl,
            )

        if detected_diluent is not None or is_prefill_verb:
            dil_name = detected_diluent or "diluent"
            return PlateFillSpec(
                wells=tuple(wells),
                volume_nl=vol_nl,
                source_id=f"reservoir:{dil_name}",
                conc_mM=0.0,
                is_diluent=True,
                mix_cycles=mix_cycles,
                mix_volume_nl=mix_vol_nl,
            )

        raise AmbiguousDilutionSpecError(
            f"Stock or reagent dispense in {clause!r} is missing an explicit concentration (e.g., '10 mM')"
        )

    def _parse_discard_clause(self, clause: str) -> tuple[list[str], int]:
        vol_m = self._VOL_RE.search(clause)
        if not vol_m:
            raise AmbiguousDilutionSpecError(f"Discard clause missing explicit volume: {clause!r}")
        vol_nl = parse_volume_to_nl(vol_m.group(1), vol_m.group(2))
        wells = self._extract_wells_from_clause(clause)
        return wells, vol_nl

    def _parse_incubate_clause(self, clause: str, default_temp_c: float) -> tuple[float, int]:
        temp_c = default_temp_c
        t_m = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:\u00b0?\s*C)\b", clause, flags=re.IGNORECASE)
        if t_m:
            temp_c = float(t_m.group(1))
        elif re.search(r"\bon\s+ice\b", clause, flags=re.IGNORECASE):
            temp_c = 4.0
        elif re.search(r"\bRT\b|\broom\s+temp", clause, flags=re.IGNORECASE):
            temp_c = 25.0

        dur_s = 0
        if re.search(r"\bovernight\b|\bO/N\b", clause, flags=re.IGNORECASE):
            dur_s = 43_200
        else:
            d_m = re.search(r"(\d+(?:\.\d+)?)\s*(s|sec|seconds?|m|min|minutes?|h|hr|hours?)\b", clause, re.IGNORECASE)
            if not d_m:
                raise AmbiguousDilutionSpecError(f"Incubate clause missing explicit duration: {clause!r}")
            val = float(d_m.group(1))
            unit = d_m.group(2).lower()
            mult = 3600 if unit.startswith("h") else (60 if unit.startswith("m") else 1)
            dur_s = max(int(round(val * mult)), 1)
        return temp_c, dur_s

    def _parse_series_clause(
        self,
        clause: str,
        *,
        prefill_vol_by_well: dict[str, int],
        stock_vol_by_well: dict[str, int],
        stock_conc_by_well: dict[str, Fraction],
        discard_map: Mapping[str, int],
    ) -> tuple[list[PlateFillSpec], list[SerialDilutionSeries]]:
        fold_m = self._FOLD_RE.search(clause)
        if not fold_m:
            raise AmbiguousDilutionSpecError(
                f"Serial dilution clause {clause!r} is missing an explicit fold factor (e.g., '2-fold' or '1:3')"
            )
        fold_str = fold_m.group(1) or fold_m.group(2)
        fold_dec = Decimal(fold_str)
        if fold_dec <= Decimal(1):
            raise AmbiguousDilutionSpecError(f"Dilution fold factor must be > 1, got {fold_str}")
        fold_frac = Fraction(fold_dec)

        wells_all = self._extract_wells_from_clause(clause)
        by_row = group_wells_by_row(wells_all)
        if not by_row:
            raise AmbiguousDilutionSpecError(f"No valid wells in serial dilution clause: {clause!r}")

        # Parse mix cycles (default 3x if 'mix' appears without count, else 3 if unspecified or explicit)
        mix_cycles = 3
        mix_vol_nl = 0
        mix_m = self._MIX_RE.search(clause)
        if mix_m:
            mix_cycles = int(mix_m.group(1) or mix_m.group(4))
            if mix_m.group(2) and mix_m.group(3):
                mix_vol_nl = parse_volume_to_nl(mix_m.group(2), mix_m.group(3))
        elif re.search(r"\bno\s+mix|\bwithout\s+mix", clause, flags=re.IGNORECASE):
            mix_cycles = 0

        # Strip mix volume match before finding dilution volume so "3x 40 uL mix" does not shadow transfer vol
        clause_sans_mix = self._MIX_RE.sub(" ", clause)
        vol_m = self._VOL_RE.search(clause_sans_mix)
        stated_vol_nl = parse_volume_to_nl(vol_m.group(1), vol_m.group(2)) if vol_m else None

        conc_m = self._CONC_RE.search(clause_sans_mix)
        stated_conc = parse_conc_to_mM(conc_m.group(1), conc_m.group(2)) if conc_m else None

        synthesized_fills: list[PlateFillSpec] = []
        built_series: list[SerialDilutionSeries] = []
        auto_discard = bool(re.search(r"\bequaliz|\bdiscard\s+excess\b", clause, flags=re.IGNORECASE))

        for row_letter, r_wells in by_row.items():
            if len(r_wells) < 2:
                raise AmbiguousDilutionSpecError(
                    f"Serial dilution in row {row_letter} requires at least 2 wells, got {r_wells!r}"
                )
            w_first = r_wells[0]
            w_second = r_wells[1]
            existing_prefill = prefill_vol_by_well.get(w_second, 0)

            if existing_prefill > 0:
                xfer_exact = Fraction(existing_prefill) / (fold_frac - 1)
                if xfer_exact.denominator != 1:
                    raise AmbiguousDilutionSpecError(
                        f"Prefill volume {existing_prefill} nL is not divisible by (fold - 1) = {float(fold_frac - 1)}"
                    )
                xfer_nl = int(xfer_exact)
                if (
                    stated_vol_nl is not None
                    and stated_vol_nl != xfer_nl
                    and stated_vol_nl != existing_prefill
                ):
                    raise AmbiguousDilutionSpecError(
                        f"Stated dilution volume {stated_vol_nl} nL conflicts with {float(fold_frac)}-fold "
                        f"prefill {existing_prefill} nL (expected {xfer_nl} nL transfer)"
                    )
            elif stated_vol_nl is not None:
                # Synthesize standard self-contained f-fold setup from stated final assay volume
                prefill_nl = stated_vol_nl
                xfer_exact = Fraction(prefill_nl) / (fold_frac - 1)
                if xfer_exact.denominator != 1:
                    raise AmbiguousDilutionSpecError(
                        f"Assay volume {prefill_nl} nL is not exact integer nL under {float(fold_frac)}-fold dilution"
                    )
                xfer_nl = int(xfer_exact)
                if stated_conc is None and w_first not in stock_conc_by_well:
                    raise AmbiguousDilutionSpecError(
                        f"Self-contained serial dilution in row {row_letter} requires an explicit stock concentration"
                    )
                c0_use = stated_conc if stated_conc is not None else stock_conc_by_well[w_first]
                synthesized_fills.append(
                    PlateFillSpec(
                        wells=tuple(r_wells[1:]),
                        volume_nl=prefill_nl,
                        source_id="reservoir:diluent",
                        conc_mM=0.0,
                        is_diluent=True,
                    )
                )
                if w_first not in stock_vol_by_well:
                    synthesized_fills.append(
                        PlateFillSpec(
                            wells=(w_first,),
                            volume_nl=prefill_nl + xfer_nl,
                            source_id="stock:compound",
                            conc_mM=float(c0_use),
                            is_diluent=False,
                        )
                    )
                stock_conc_by_well[w_first] = c0_use
                auto_discard = True
            else:
                raise AmbiguousDilutionSpecError(
                    f"Serial dilution across {r_wells[0]}:{r_wells[-1]} has neither pre-filled diluent nor explicit volume"
                )

            if w_first not in stock_conc_by_well and stated_conc is None:
                raise AmbiguousDilutionSpecError(
                    f"Starting well {w_first} has no concentrated stock loaded for serial dilution"
                )
            c0_row = stock_conc_by_well.get(w_first, stated_conc or Fraction(0))
            w_last = r_wells[-1]
            disc_nl = discard_map.get(w_last, xfer_nl if auto_discard else 0)

            built_series.append(
                SerialDilutionSeries(
                    series_id=f"row_{row_letter}",
                    wells=tuple(r_wells),
                    fold_factor=float(fold_frac),
                    transfer_volume_nl=xfer_nl,
                    mix_cycles=mix_cycles,
                    mix_volume_nl=mix_vol_nl or xfer_nl,
                    discard_final_volume_nl=disc_nl,
                    starting_conc_mM=float(c0_row),
                )
            )

        return synthesized_fills, built_series


@dataclass(frozen=True)
class CompilationResult:
    """Output of ``LLMPlateDilutionCompiler.compile_shorthand`` with CEGAR trace."""

    dag: ProtocolDAG
    report: PlateDAGVerificationReport
    attempts: int
    repair_history: tuple[str, ...] = ()
    # INTENT_VERIFIED: the plan was checked against the environment's own parse of the prompt.
    # INTENT_UNVERIFIED: the deterministic parser could not parse the prompt, so only the
    # DAG's internal consistency was checked (``report.ok``); the plan is NOT certified.
    intent_status: str = "unverified"
    intent_unverified_reason: str | None = None
    expected_state: PromptExpectedState | None = None

    @property
    def certified(self) -> bool:
        """True only if the DAG verified AND matched the environment-owned prompt expectation."""
        return bool(self.report.ok and self.intent_status == INTENT_VERIFIED)


# ---------------------------------------------------------------------------
# Environment-owned expected results & prompt-to-plan fidelity (issue #49)
# ---------------------------------------------------------------------------

INTENT_VERIFIED = "verified"
INTENT_UNVERIFIED = "unverified"

_DURATION_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(s|sec|seconds?|min|minutes?|h|hr|hours?)\b", re.IGNORECASE)
_TEMP_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:°\s*)?C\b")
_CONC_UNIT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(mM|uM|µM|μM|nM|M|x)\b")


def _qty(kind: str, value: float | int | Fraction) -> tuple[str, str]:
    """Canonical hashable quantity key; 9 significant digits absorbs float round-trips."""
    return (kind, f"{float(value):.9g}")


def extract_prompt_quantities(text: str) -> frozenset[tuple[str, str]]:
    """Every numeric quantity literally stated in the shorthand prompt, in canonical units.

    Kinds: ``volume_nl``, ``conc_mM``, ``fold``, ``mix_cycles``, ``temp_c``, ``duration_s``.
    Mix and fold expressions are consumed first so ``3x mix`` is not read as a ``3x`` stock.
    """
    out: set[tuple[str, str]] = set()
    rest = text
    for m in ShorthandPlateDilutionBackend._MIX_RE.finditer(rest):
        out.add(_qty("mix_cycles", int(m.group(1) or m.group(4))))
        if m.group(2) and m.group(3):
            out.add(_qty("volume_nl", parse_volume_to_nl(m.group(2), m.group(3))))
    rest = ShorthandPlateDilutionBackend._MIX_RE.sub(" ", rest)
    for m in ShorthandPlateDilutionBackend._FOLD_RE.finditer(rest):
        out.add(_qty("fold", Fraction(Decimal(m.group(1) or m.group(2)))))
    rest = ShorthandPlateDilutionBackend._FOLD_RE.sub(" ", rest)

    # Temperatures and durations are only read inside incubation clauses
    for seg in re.split(r";|\.(?=\s+[A-Za-z])", rest):
        if not re.search(r"\bincubat", seg, re.IGNORECASE):
            continue
        for m in _DURATION_RE.finditer(seg):
            unit = m.group(2).lower()
            mult = 3600 if unit.startswith("h") else (60 if unit.startswith("m") else 1)
            out.add(_qty("duration_s", max(int(round(float(m.group(1)) * mult)), 1)))
        for m in _TEMP_RE.finditer(_DURATION_RE.sub(" ", seg)):
            out.add(_qty("temp_c", float(m.group(1))))
        rest = rest.replace(seg, " ")

    for m in ShorthandPlateDilutionBackend._VOL_RE.finditer(rest):
        out.add(_qty("volume_nl", parse_volume_to_nl(m.group(1), m.group(2))))
    rest = ShorthandPlateDilutionBackend._VOL_RE.sub(" ", rest)
    for m in _CONC_UNIT_RE.finditer(rest):
        out.add(_qty("conc_mM", parse_conc_to_mM(m.group(1), m.group(2))))
    return frozenset(out)


def _source_conc_mM(dag: ProtocolDAG, src: str) -> Fraction:
    """Concentration of a source container from its initial volume and solute (not ``initial_conc_mM``)."""
    v = int(dag.initial_volumes_nl.get(src, 0))
    if v <= 0:
        return Fraction(0)
    return Fraction(Decimal(str(dag.initial_solute_pmol.get(src, 0.0)))) / Fraction(v)


def extract_dag_quantities(dag: ProtocolDAG) -> frozenset[tuple[str, str]]:
    """Every quantity a ``ProtocolDAG`` actually uses, in the same canonical units as the prompt."""
    out: set[tuple[str, str]] = set()
    for nd in dag.nodes:
        if nd.op == "mix":
            out.add(_qty("volume_nl", nd.mix_volume_nl or nd.volume_nl))
            if nd.mix_cycles > 0:
                out.add(_qty("mix_cycles", nd.mix_cycles))
        elif nd.op in VOLUMETRIC_DAG_OPS:
            out.add(_qty("volume_nl", nd.volume_nl))
            if nd.src and not is_plate_well(nd.src) and nd.dst and is_plate_well(nd.dst):
                c = _source_conc_mM(dag, nd.src)
                if c > 0:
                    out.add(_qty("conc_mM", c))
        elif nd.op == "incubate":
            if nd.temp_c is not None:
                out.add(_qty("temp_c", nd.temp_c))
            out.add(_qty("duration_s", nd.duration_s))
        if nd.op == "transfer" and nd.fold_factor is not None:
            out.add(_qty("fold", nd.fold_factor))
    for spec in dag.dilution_series_specs:
        if spec.get("fold_factor") is not None:
            out.add(_qty("fold", float(spec["fold_factor"])))
        if spec.get("starting_conc_mM"):
            out.add(_qty("conc_mM", float(spec["starting_conc_mM"])))
    return frozenset(out)


def _plate_transfer_edges(dag: ProtocolDAG) -> tuple[tuple[str, str], ...]:
    """Sorted multiset of well-to-well transfers: fixes series wells and their order."""
    return tuple(
        sorted(
            (canonical_well(nd.src), canonical_well(nd.dst))
            for nd in dag.nodes
            if nd.op == "transfer" and nd.src and nd.dst and is_plate_well(nd.src) and is_plate_well(nd.dst)
        )
    )


@dataclass(frozen=True)
class PromptExpectedState:
    """Expected results the environment derives from the prompt with its own deterministic parser.

    Nothing here is read from the candidate plan: the plan, the reference DAG, the final
    per-well volume and concentration, and the quantity sets all come from ``prompt``.
    """

    prompt: str
    plan: PlateDilutionPlan
    reference_dag: ProtocolDAG
    final_well_volumes_nl: tuple[tuple[int, ...], ...]
    final_well_conc_mM: tuple[tuple[float, ...], ...]
    prompt_quantities: frozenset[tuple[str, str]]
    sourced_quantities: frozenset[tuple[str, str]]
    transfer_edges: tuple[tuple[str, str], ...]
    series: tuple[tuple[tuple[str, ...], float, float], ...]  # (wells, fold, starting_conc_mM)

    @classmethod
    def from_prompt(
        cls,
        prompt: str,
        *,
        parser: ShorthandPlateDilutionBackend | None = None,
        dag_compiler: PlateDilutionDAGCompiler | None = None,
        verifier: FormalPlateDAGVerifier | None = None,
    ) -> PromptExpectedState:
        """Raises ``AmbiguousDilutionSpecError`` if the deterministic parser cannot parse ``prompt``."""
        plan = PlateDilutionPlan.from_dict((parser or ShorthandPlateDilutionBackend()).generate_plan_json(prompt))
        ref_dag = (dag_compiler or PlateDilutionDAGCompiler()).compile(plan)
        ref_report = (verifier or FormalPlateDAGVerifier()).verify(ref_dag)
        prompt_q = extract_prompt_quantities(prompt)
        return cls(
            prompt=prompt,
            plan=plan,
            reference_dag=ref_dag,
            final_well_volumes_nl=ref_report.final_well_volumes_nl,
            final_well_conc_mM=ref_report.final_well_conc_mM,
            prompt_quantities=prompt_q,
            sourced_quantities=prompt_q | extract_dag_quantities(ref_dag),
            transfer_edges=_plate_transfer_edges(ref_dag),
            series=tuple(
                (
                    tuple(canonical_well(str(w)) for w in s["wells"]),
                    float(s["fold_factor"]),
                    float(s["starting_conc_mM"]),
                )
                for s in ref_dag.dilution_series_specs
            ),
        )


def check_prompt_fidelity(
    expected: PromptExpectedState,
    dag: ProtocolDAG,
    report: PlateDAGVerificationReport,
) -> list[DAGViolation]:
    """Diff a candidate DAG (and its verifier-simulated plate state) against ``expected``."""
    out: list[DAGViolation] = []

    has_volumetric = any(nd.op in VOLUMETRIC_DAG_OPS for nd in dag.nodes)
    if not has_volumetric and any(nd.op in VOLUMETRIC_DAG_OPS for nd in expected.reference_dag.nodes):
        out.append(
            DAGViolation(
                code="SPEC_EMPTY_PLAN",
                message="Plan has no volumetric operation but the prompt asks for plate fills/dilutions",
            )
        )

    # 1. Initial plate state is owned by the environment (the prompt never pre-loads wells)
    for i in range(NUM_WELLS_96):
        w = well_of_index(i)
        cand_v = int(dag.initial_volumes_nl.get(w, 0))
        cand_p = float(dag.initial_solute_pmol.get(w, 0.0))
        ref_v = int(expected.reference_dag.initial_volumes_nl.get(w, 0))
        ref_p = float(expected.reference_dag.initial_solute_pmol.get(w, 0.0))
        if cand_v != ref_v or not math.isclose(cand_p, ref_p, rel_tol=1e-9, abs_tol=1e-9):
            out.append(
                DAGViolation(
                    code="SPEC_INITIAL_STATE_MISMATCH",
                    message=f"Well {w} starts with {cand_v} nL / {cand_p} pmol; prompt implies {ref_v} nL / {ref_p} pmol",
                    resource=w,
                )
            )

    # 2. Expected final plate state: per-well volume (exact nL) and concentration
    for r in range(len(expected.final_well_volumes_nl)):
        for c in range(len(expected.final_well_volumes_nl[r])):
            w = f"{chr(ord('A') + r)}{c + 1}"
            exp_v = expected.final_well_volumes_nl[r][c]
            exp_c = expected.final_well_conc_mM[r][c]
            got_v = report.final_well_volumes_nl[r][c] if report.final_well_volumes_nl else 0
            got_c = report.final_well_conc_mM[r][c] if report.final_well_conc_mM else 0.0
            if got_v != exp_v:
                out.append(
                    DAGViolation(
                        code="SPEC_MISMATCH_WELL_VOLUME",
                        message=f"Well {w} final volume {got_v} nL != prompt-derived {exp_v} nL",
                        resource=w,
                        details={"expected_nl": exp_v, "actual_nl": got_v},
                    )
                )
            if not math.isclose(got_c, exp_c, rel_tol=1e-9, abs_tol=1e-12):
                out.append(
                    DAGViolation(
                        code="SPEC_MISMATCH_WELL_CONC",
                        message=f"Well {w} final conc {got_c:.8g} mM != prompt-derived {exp_c:.8g} mM",
                        resource=w,
                        details={"expected_mM": exp_c, "actual_mM": got_c},
                    )
                )

    # 3. Series wells and order, from the physical transfers (not from declared specs)
    cand_edges = _plate_transfer_edges(dag)
    if expected.transfer_edges and not cand_edges:
        out.append(
            DAGViolation(
                code="SPEC_MISSING_SERIES",
                message=f"Prompt asks for a serial dilution ({len(expected.transfer_edges)} transfers); plan has none",
            )
        )
    else:
        exp_left = list(expected.transfer_edges)
        extra: list[tuple[str, str]] = []
        for e in cand_edges:
            if e in exp_left:
                exp_left.remove(e)
            else:
                extra.append(e)
        if exp_left or extra:
            out.append(
                DAGViolation(
                    code="SPEC_MISMATCH_WELLS",
                    message=(
                        f"Serial transfer steps differ from prompt: missing {[f'{a}->{b}' for a, b in exp_left]}, "
                        f"unsourced {[f'{a}->{b}' for a, b in extra]}"
                    ),
                    details={"missing": exp_left, "unsourced": extra},
                )
            )

    # 4. Fold factor on every transfer edge the prompt sources
    exp_fold_by_edge: dict[tuple[str, str], float] = {}
    for wells, fold, _c0 in expected.series:
        for a, b in zip(wells, wells[1:], strict=False):
            exp_fold_by_edge[(a, b)] = fold
    for nd in dag.nodes:
        if nd.op != "transfer" or not nd.src or not nd.dst:
            continue
        key = (
            canonical_well(nd.src) if is_plate_well(nd.src) else nd.src,
            canonical_well(nd.dst) if is_plate_well(nd.dst) else nd.dst,
        )
        if key in exp_fold_by_edge and (
            nd.fold_factor is None or not math.isclose(nd.fold_factor, exp_fold_by_edge[key], rel_tol=1e-9)
        ):
            out.append(
                DAGViolation(
                    code="SPEC_MISMATCH_FOLD",
                    message=f"Transfer {nd.node_id!r} declares fold {nd.fold_factor} != prompt fold {exp_fold_by_edge[key]}",
                    node_ids=(nd.node_id,),
                    resource=nd.dst,
                )
            )

    # 5. Declared series specs must exist and agree with the prompt (they drive the geometric check)
    cand_specs = {
        tuple(canonical_well(str(w)) for w in s.get("wells", [])): s for s in dag.dilution_series_specs
    }
    for wells, fold, c0 in expected.series:
        spec = cand_specs.pop(wells, None)
        if spec is None:
            out.append(
                DAGViolation(
                    code="SPEC_MISSING_SERIES_SPEC",
                    message=f"No dilution_series_specs entry for prompt series {list(wells)} (fold {fold}, {c0} mM)",
                    resource=wells[0],
                )
            )
            continue
        if not math.isclose(float(spec.get("fold_factor", 0.0)), fold, rel_tol=1e-9):
            out.append(
                DAGViolation(
                    code="SPEC_MISMATCH_FOLD",
                    message=f"Series {list(wells)} spec fold {spec.get('fold_factor')} != prompt fold {fold}",
                    resource=wells[0],
                )
            )
        if not math.isclose(float(spec.get("starting_conc_mM") or 0.0), c0, rel_tol=1e-9, abs_tol=1e-12):
            out.append(
                DAGViolation(
                    code="SPEC_MISMATCH_STOCK_CONC",
                    message=f"Series {list(wells)} spec start conc {spec.get('starting_conc_mM')} mM != prompt {c0} mM",
                    resource=wells[0],
                )
            )
    for wells in cand_specs:
        out.append(
            DAGViolation(
                code="SPEC_UNSOURCED_SERIES_SPEC",
                message=f"dilution_series_specs entry {list(wells)} has no source in the prompt",
                resource=wells[0] if wells else None,
            )
        )

    # 6. Quantity fidelity: prompt quantities must appear; plan quantities must have a prompt source
    cand_q = extract_dag_quantities(dag)
    for kind, val in sorted(expected.prompt_quantities - cand_q):
        out.append(
            DAGViolation(
                code="SPEC_MISSING_QUANTITY",
                message=f"Prompt quantity {kind}={val} does not appear in the plan",
                details={"kind": kind, "value": val},
            )
        )
    for kind, val in sorted(cand_q - expected.sourced_quantities):
        out.append(
            DAGViolation(
                code="SPEC_UNSOURCED_QUANTITY",
                message=f"Plan quantity {kind}={val} has no source in the prompt",
                details={"kind": kind, "value": val},
            )
        )
    return out


def apply_prompt_fidelity(
    expected: PromptExpectedState,
    dag: ProtocolDAG,
    report: PlateDAGVerificationReport,
) -> PlateDAGVerificationReport:
    """Return ``report`` with fidelity violations merged in and ``ok`` requiring fidelity."""
    fid = check_prompt_fidelity(expected, dag, report)
    return dataclasses.replace(
        report,
        ok=report.ok and not fid,
        violations=(*report.violations, *fid),
        intent_fidelity_ok=not fid,
    )


def synthesize_cegar_dag_repair(
    dag: ProtocolDAG,
    report: PlateDAGVerificationReport,
) -> ProtocolDAG:
    """Deterministically repair structural counterexamples (missing mix, hazards, pipette, dead-vol)."""
    nodes = list(dag.nodes)
    edges = list(dag.edges)
    init_vols = dict(dag.initial_volumes_nl)
    caps = dict(dag.well_capacities_nl)
    init_pmol = dict(dag.initial_solute_pmol)

    # 1. Fix bad pipette IDs
    for idx, nd in enumerate(nodes):
        if nd.op in VOLUMETRIC_DAG_OPS:
            eff_v = nd.mix_volume_nl if nd.op == "mix" and nd.mix_volume_nl > 0 else nd.volume_nl
            valid_pip = pick_pipette_for_nl(eff_v)
            if valid_pip != PIP_NONE and nd.pipette_id != valid_pip:
                lo_nl, hi_nl = PIPETTE_RANGES_NL.get(nd.pipette_id, (1, 0))
                if not (lo_nl <= eff_v <= hi_nl):
                    nodes[idx] = dataclasses.replace(nd, pipette_id=valid_pip)

    # 2. Break directed cycles if present by removing the back-edge closing each cycle witness
    codes = {v.code for v in report.violations}
    if "CYCLE_DETECTED" in codes and len(report.cycle_witness) >= 2:
        back_u = report.cycle_witness[-2]
        back_v = report.cycle_witness[-1]
        edges = [e for e in edges if not (e.src == back_u and e.dst == back_v)]

    # 3. Synthesize missing mix-before-next-serial-transfer nodes and causal edges
    for v in report.violations:
        if v.code == "MIX_HYGIENE_VIOLATION" and len(v.node_ids) == 2 and v.resource:
            u_id, nxt_id = v.node_ids
            w = v.resource
            id_map = {n.node_id: n for n in nodes}
            u_nd = id_map.get(u_id)
            if u_nd is not None:
                mix_v = u_nd.volume_nl
                mix_idx = len(nodes)
                mix_id = f"cegar_mix_{w}_{mix_idx}"
                mix_nd = ProtocolStepNode(
                    node_id=mix_id,
                    step_index=mix_idx,
                    op="mix",
                    src=w,
                    dst=w,
                    volume_nl=mix_v,
                    mix_cycles=3,
                    mix_volume_nl=mix_v,
                    pipette_id=pick_pipette_for_nl(mix_v),
                    tip_group=u_nd.tip_group,
                    channel_lane=u_nd.channel_lane,
                    duration_s=2.4,
                    reads_resources=(w,),
                    writes_resources=(w,),
                    volume_deltas_nl={},
                    expected_post_conc_mM=u_nd.expected_post_conc_mM,
                    series_id=u_nd.series_id,
                    series_step_k=u_nd.series_step_k,
                    fold_factor=u_nd.fold_factor,
                )
                nodes.append(mix_nd)
                edges.append(DependencyEdge(src=u_id, dst=mix_id, kind="XFER_BEFORE_MIX", resource=w))
                edges.append(DependencyEdge(src=mix_id, dst=nxt_id, kind="MIX_BEFORE_XFER", resource=w))

        elif v.code == "MISSING_BERNSTEIN_HAZARD" and len(v.node_ids) == 2 and v.resource:
            n0, n1 = v.node_ids
            id_map = {n.node_id: n for n in nodes}
            if n0 in id_map and n1 in id_map:
                first_n, second_n = (
                    (n0, n1) if id_map[n0].step_index <= id_map[n1].step_index else (n1, n0)
                )
                edges.append(
                    DependencyEdge(
                        src=first_n,
                        dst=second_n,
                        kind=str(v.details.get("hazard_kind", "RAW")),
                        resource=v.resource,
                    )
                )

        elif v.code == "DEAD_VOLUME_VIOLATION" and v.resource and not is_plate_well(v.resource):
            # Top up reservoir initial volume (preserving stock mM concentration!)
            res = v.resource
            old_v = init_vols.get(res, 0)
            dead_v = int(dag.dead_volumes_nl.get(res, DEFAULT_RESERVOIR_DEAD_VOLUME_NL))
            total_draw = sum(n.volume_nl for n in nodes if n.src == res and n.op != "mix")
            new_v = max(old_v, total_draw + dead_v + 200_000)
            c_mm = float(dag.initial_conc_mM.get(res, (init_pmol.get(res, 0.0) / old_v) if old_v > 0 else 0.0))
            init_vols[res] = new_v
            caps[res] = max(caps.get(res, DEFAULT_RESERVOIR_CAPACITY_NL), new_v)
            init_pmol[res] = float(volume_conc_to_pmol_exact(new_v, c_mm))

    # Re-index step_index and recompute topological ranks / wavefronts
    reindexed = [dataclasses.replace(nd, step_index=i) for i, nd in enumerate(nodes)]
    dedup_edges: list[DependencyEdge] = []
    seen_e: set[tuple[str, str]] = set()
    for e in edges:
        if e.src != e.dst and (e.src, e.dst) not in seen_e:
            seen_e.add((e.src, e.dst))
            dedup_edges.append(e)

    topo, layers, rmap, crit_s, serial_s, speedup = _compute_dag_topology(reindexed, dedup_edges)
    ranked = tuple(
        dataclasses.replace(nd, topological_rank=rmap.get(nd.node_id, nd.topological_rank))
        for nd in reindexed
    )
    return ProtocolDAG(
        protocol_id=dag.protocol_id,
        nodes=ranked,
        edges=tuple(dedup_edges),
        initial_volumes_nl=init_vols,
        well_capacities_nl=caps,
        dead_volumes_nl=dict(dag.dead_volumes_nl),
        initial_solute_pmol=init_pmol,
        initial_conc_mM=dict(dag.initial_conc_mM),
        diluent_containers=dag.diluent_containers,
        waste_containers=dag.waste_containers,
        dilution_series_specs=dag.dilution_series_specs,
        topological_order=topo,
        depth_layers=layers,
        critical_path_s=crit_s,
        total_serial_s=serial_s,
        parallelism_speedup=speedup,
    )


class LLMPlateDilutionCompiler:
    """Compiles messy plate-map and dilution shorthand into formally verified ``ProtocolDAG``s."""

    def __init__(
        self,
        backend: LLMBackend | None = None,
        *,
        verifier: FormalPlateDAGVerifier | None = None,
        dag_compiler: PlateDilutionDAGCompiler | None = None,
        enable_symbolic_cegar_fallback: bool = True,
        intent_parser: ShorthandPlateDilutionBackend | None = None,
    ) -> None:
        self.backend: LLMBackend = backend if backend is not None else ShorthandPlateDilutionBackend()
        self.verifier = verifier if verifier is not None else FormalPlateDAGVerifier()
        self.dag_compiler = dag_compiler if dag_compiler is not None else PlateDilutionDAGCompiler()
        self.enable_symbolic_cegar_fallback = enable_symbolic_cegar_fallback
        # Environment-owned parser for expected results; independent of ``backend``
        self.intent_parser = intent_parser if intent_parser is not None else ShorthandPlateDilutionBackend()

    def _verify_against_prompt(
        self,
        dag: ProtocolDAG,
        expected: PromptExpectedState | None,
    ) -> PlateDAGVerificationReport:
        report = self.verifier.verify(dag)
        if expected is None:
            return report
        return apply_prompt_fidelity(expected, dag, report)

    def compile_shorthand(
        self,
        text: str,
        *,
        max_repairs: int = 3,
    ) -> CompilationResult:
        if max_repairs < 0:
            raise ValueError(f"max_repairs must be >= 0, got {max_repairs}")

        feedback: str | None = None
        repair_history: list[str] = []
        last_report: PlateDAGVerificationReport | None = None

        # Expected results come from the environment's own parse of the prompt, never from the plan
        expected: PromptExpectedState | None = None
        unverified_reason: str | None = None
        try:
            expected = PromptExpectedState.from_prompt(
                text,
                parser=self.intent_parser,
                dag_compiler=self.dag_compiler,
                verifier=self.verifier,
            )
        except AmbiguousDilutionSpecError as exc:
            unverified_reason = str(exc)
        intent_status = INTENT_VERIFIED if expected is not None else INTENT_UNVERIFIED

        for attempt in range(max_repairs + 1):
            raw_payload = self.backend.generate_plan_json(text, repair_feedback=feedback)
            if "ambiguous_error" in raw_payload and raw_payload["ambiguous_error"]:
                raise AmbiguousDilutionSpecError(str(raw_payload["ambiguous_error"]))

            if raw_payload.get("schema_version") == PROTOCOL_DAG_SCHEMA_VERSION or "nodes" in raw_payload:
                dag = ProtocolDAG.from_dict(raw_payload)
            else:
                plan = PlateDilutionPlan.from_dict(raw_payload)
                dag = self.dag_compiler.compile(plan)

            report = self._verify_against_prompt(dag, expected)
            if report.ok:
                return CompilationResult(
                    dag=dag,
                    report=report,
                    attempts=attempt + 1,
                    repair_history=tuple(repair_history),
                    intent_status=intent_status,
                    intent_unverified_reason=unverified_reason,
                    expected_state=expected,
                )

            last_report = report
            feedback_lines = [
                f"- [{v.code}] nodes={list(v.node_ids)} resource={v.resource}: {v.message}"
                for v in report.violations
            ]
            feedback = "\n".join(feedback_lines)
            repair_history.append(feedback)

            if attempt == max_repairs and self.enable_symbolic_cegar_fallback and max_repairs > 0:
                repaired_dag = synthesize_cegar_dag_repair(dag, report)
                repaired_report = self._verify_against_prompt(repaired_dag, expected)
                if repaired_report.ok:
                    return CompilationResult(
                        dag=repaired_dag,
                        report=repaired_report,
                        attempts=attempt + 1,
                        repair_history=tuple(repair_history),
                        intent_status=intent_status,
                        intent_unverified_reason=unverified_reason,
                        expected_state=expected,
                    )
                last_report = repaired_report

        assert last_report is not None
        raise PlateDAGVerificationError(last_report)


# ---------------------------------------------------------------------------
# Command-Line Interface: python -m labfill.protocol_dag
# ---------------------------------------------------------------------------

DEFAULT_DEMO_SHORTHAND = (
    "Pre-fill A1:H6 with 50 uL PBS (except A1:H1 gets 100 uL of 10 mM stock), "
    "then run a 2-fold 50 uL serial dilution across A1:H6 with 3x mix at each step; "
    "discard 50 uL from A6:H6"
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m labfill.protocol_dag",
        description="Compile and formally verify 96-well plate-fill & serial-dilution ProtocolDAGs.",
    )
    parser.add_argument(
        "--shorthand",
        type=str,
        default=None,
        help="Assay plate-fill and serial-dilution shorthand specification to compile.",
    )
    parser.add_argument(
        "--verify-json",
        type=Path,
        default=None,
        help="Path to an existing autolab-protocol-dag/v1 JSON file to formally verify.",
    )
    parser.add_argument(
        "--backend",
        choices=("offline", "openai", "gemini", "anthropic"),
        default="offline",
        help="LLM parser backend (default: deterministic offline shorthand parser).",
    )
    parser.add_argument(
        "--max-repairs",
        type=int,
        default=3,
        help="Maximum CEGAR verifier-feedback self-repair iterations.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit full ProtocolDAG and verification summary as JSON.",
    )
    parser.add_argument(
        "--mermaid",
        action="store_true",
        help="Emit Mermaid flowchart TD diagram of the compiled ProtocolDAG.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional file path to write output JSON or Mermaid text.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    verifier = FormalPlateDAGVerifier()

    if args.verify_json is not None:
        dag_data = json.loads(args.verify_json.read_text(encoding="utf-8"))
        dag = ProtocolDAG.from_dict(dag_data)
        report = verifier.verify(dag)
        out_obj = {"protocol_id": dag.protocol_id, "dag_sha256": dag.dag_sha256, "verification": report.to_dict()}
        rendered = json.dumps(out_obj, indent=2, sort_keys=True)
        if args.output is not None:
            args.output.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0 if report.ok else 1

    backend: LLMBackend
    if args.backend == "offline":
        backend = ShorthandPlateDilutionBackend()
    else:
        backend = HTTPJSONLLMBackend(provider=args.backend)

    compiler = LLMPlateDilutionCompiler(backend=backend, verifier=verifier)
    spec_text = args.shorthand if args.shorthand is not None else DEFAULT_DEMO_SHORTHAND
    result = compiler.compile_shorthand(spec_text, max_repairs=args.max_repairs)
    dag = result.dag
    report = result.report

    if args.mermaid:
        rendered = dag.to_mermaid()
    elif args.json:
        wf = dag.to_tensor_wavefronts(device="cpu")
        packed_csr = dag.pack_wavefront_tokens_csr(bin_cap=512, strategy="bfd")
        out_payload = {
            "dag": dag.to_dict(),
            "verification": report.to_dict(),
            "intent_status": result.intent_status,
            "certified": result.certified,
            "wavefronts": {
                "num_wavefronts": wf.num_wavefronts,
                "max_width": wf.max_width,
                "parallelism_speedup": round(dag.parallelism_speedup, 4),
                "csr_packed_bins": packed_csr.num_bins,
                "csr_total_tokens": packed_csr.total_tokens,
            },
        }
        rendered = json.dumps(out_payload, indent=2, sort_keys=True)
    else:
        wf = dag.to_tensor_wavefronts(device="cpu")
        packed_csr = dag.pack_wavefront_tokens_csr(bin_cap=512, strategy="bfd")
        row_a_conc = [round(c, 6) for c in report.final_well_conc_mM[0][:6]]
        lines = [
            f"ProtocolDAG ({dag.schema_version}) id={dag.protocol_id} sha256={dag.dag_sha256[:16]}...",
            f"  Nodes: {len(dag.nodes)} | Edges: {len(dag.edges)} | Wavefronts: {wf.num_wavefronts} (max width {wf.max_width})",
            f"  Critical path: {dag.critical_path_s:.1f} s vs serial {dag.total_serial_s:.1f} s ({dag.parallelism_speedup:.2f}x parallel speedup)",
            f"  Formal verifier: ok={report.ok} (rank={report.topological_rank_ok}, conservation={report.conservation_ok}, bounds={report.volume_bounds_ok}, confluence={report.confluence_ok}, schedules={report.schedules_checked})",
            f"  Prompt fidelity: {result.intent_status} (certified={result.certified})",
            f"  Row A1..A6 final conc (mM): {row_a_conc}",
            f"  Segment-tree BFD wavefront CSR: {packed_csr.num_bins} bin(s), {packed_csr.total_tokens} tokens",
        ]
        rendered = "\n".join(lines)

    if args.output is not None:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
