"""Lean 4 FuzzyDilutionIR: serial-dilution & plate-fill IR with compounding alpha-cut bounds.

Mirrors the machine-checked definitions and soundness theorems in ``lean/LabFillLean.lean``
(Issue #52):

- Exact integer intervals (``IntervalInt``) for per-well volume (``nL``) and dissolved solute
  mass (``fmol = 10^-3 pmol``) derived from trapezoidal fuzzy quantities (``FuzzyVal``) over
  permille confidence ``alpha in [0, 1000]``.
- Outward-rounded fractional solute-transfer propagation (``moved_solute_interval``) that
  compounds pipette tolerances ``+-pip_tol_nl`` and prefill/aliquot vagueness across k-step
  serial dilutions and 8-channel column plate fills.
- Dual Possibility (``Pi``) / Necessity (``N``) safety & tail-drift verifier with automatic
  ``1``-cut core narrowing (``compile_fuzzy_dilution_ir``).
- Conversion from ``labfill`` ``LabStateBatch`` / ``ProtocolBatch`` lanes and emission of
  standalone Lean 4 ``plate_protocol`` DSL modules (``emit_labfill_lean_module``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from labfill.plate import NUM_WELLS_96, index_of_well, well_of_index
from labfill.protocol import OP_TRANSFER, LabStateBatch, ProtocolBatch

DilutionStageKind = Literal[
    "diluent_prefill",
    "stock_spike",
    "serial_transfer",
    "multichannel_fill",
]
DilutionVerdictStatus = Literal[
    "necessarily_safe",
    "core_safe_needs_narrowing",
    "necessarily_unsafe",
]


def tenths_ul_to_nl(tenths_ul: int) -> int:
    """Convert ``labfill`` ``0.1 uL`` integer units to exact nanoliters (``100 nL``)."""
    return int(tenths_ul) * 100


def ul_to_nl(vol_ul: float) -> int:
    """Convert microliters (``uL``) to exact integer nanoliters (``nL``)."""
    return round(float(vol_ul) * 1000.0)


def pmol_to_fmol(solute_pmol: float) -> int:
    """Convert picomoles (``pmol``) to exact integer femtomoles (``fmol = 10^-3 pmol``)."""
    return round(float(solute_pmol) * 1000.0)


@dataclass(frozen=True, slots=True)
class IntervalInt:
    """Closed integer interval ``[lo, hi]`` matching ``LabFillLean.Interval``."""

    lo: int
    hi: int

    def is_well_formed(self) -> bool:
        """Return ``True`` iff ``lo <= hi``."""
        return self.lo <= self.hi

    def contains(self, x: int) -> bool:
        """Return ``True`` iff ``lo <= x <= hi``."""
        return self.lo <= x <= self.hi

    def is_subset_of(self, other: IntervalInt) -> bool:
        """Return ``True`` iff ``self`` is enclosed inside ``other``."""
        return other.lo <= self.lo and self.hi <= other.hi

    def add(self, other: IntervalInt) -> IntervalInt:
        """Exact interval sum ``[a.lo + b.lo, a.hi + b.hi]``."""
        return IntervalInt(self.lo + other.lo, self.hi + other.hi)

    def sub(self, other: IntervalInt) -> IntervalInt:
        """Exact interval difference ``[a.lo - b.hi, a.hi - b.lo]``."""
        return IntervalInt(self.lo - other.hi, self.hi - other.lo)


@dataclass(frozen=True, slots=True)
class FuzzyVal:
    """Trapezoidal fixed-point fuzzy quantity ``<supp_lo, core_lo, core_hi, supp_hi>``."""

    supp_lo: int
    core_lo: int
    core_hi: int
    supp_hi: int
    label: str = "crisp"

    def is_well_formed(self) -> bool:
        """Return ``True`` iff ``supp_lo <= core_lo <= core_hi <= supp_hi``."""
        return self.supp_lo <= self.core_lo <= self.core_hi <= self.supp_hi

    @classmethod
    def crisp(cls, value: int, label: str = "crisp") -> FuzzyVal:
        """Construct a crisp trapezoidal quantity ``<v, v, v, v>``."""
        return cls(value, value, value, value, label=label)

    @classmethod
    def with_tol(cls, nominal: int, tol: int, label: str = "tol") -> FuzzyVal:
        """Construct a symmetric tolerance trapezoid ``<v - t, v, v, v + t>``."""
        t = max(0, tol)
        return cls(nominal - t, nominal, nominal, nominal + t, label=label)

    def core_interval(self) -> IntervalInt:
        """Return the ``1``-cut core ``[core_lo, core_hi]``."""
        return IntervalInt(self.core_lo, self.core_hi)

    def support_interval(self) -> IntervalInt:
        """Return the ``0``-cut support ``[supp_lo, supp_hi]``."""
        return IntervalInt(self.supp_lo, self.supp_hi)

    def defuzz_core(self) -> int:
        """Return canonical midpoint ``(core_lo + core_hi) // 2``."""
        return (self.core_lo + self.core_hi) // 2

    def alpha_cut(self, alpha_permille: int) -> IntervalInt:
        """Compute outward-rounded permille ``alpha``-cut matching ``FuzzyVal.alphaCut``."""
        if alpha_permille < 0:
            raise ValueError(f"alpha_permille must be >= 0, got {alpha_permille}")
        clamped = min(alpha_permille, 1000)
        lo = self.supp_lo + ((self.core_lo - self.supp_lo) * clamped) // 1000
        hi = self.supp_hi - ((self.supp_hi - self.core_hi) * clamped) // 1000
        return IntervalInt(lo, hi)

    def clamp_to_core(self) -> FuzzyVal:
        """Collapse ``0``-cut support tails onto ``[core_lo, core_hi]``."""
        return FuzzyVal(
            supp_lo=self.core_lo,
            core_lo=self.core_lo,
            core_hi=self.core_hi,
            supp_hi=self.core_hi,
            label=f"{self.label}[core]",
        )

    def to_lean_dsl(self) -> str:
        """Render as a ``dil_fqty`` token inside ``plate_protocol``."""
        if self.supp_lo == self.core_lo == self.core_hi == self.supp_hi:
            return f"crisp({self.core_lo})"
        if (
            self.core_lo == self.core_hi
            and (self.core_lo - self.supp_lo) == (self.supp_hi - self.core_hi)
            and self.label == "tol"
        ):
            tol = self.core_lo - self.supp_lo
            return f"tol({self.core_lo} +- {tol})"
        safe_lbl = self.label.replace("\\", "\\\\").replace('"', '\\"')
        return f'trap({self.supp_lo}, {self.core_lo}, {self.core_hi}, {self.supp_hi}; "{safe_lbl}")'


def moved_solute_interval(
    src_mass_fmol: IntervalInt, src_vol_nl: IntervalInt, eff_vol_nl: IntervalInt
) -> IntervalInt:
    """Mirror ``LabFillLean.movedSoluteInterval`` outward-rounded solute transfer (``fmol``)."""
    if src_vol_nl.lo <= 0 or src_vol_nl.hi <= 0:
        return IntervalInt(0, 0)
    lo = (max(0, src_mass_fmol.lo) * max(0, eff_vol_nl.lo)) // src_vol_nl.hi
    hi = (max(0, src_mass_fmol.hi) * max(0, eff_vol_nl.hi) + src_vol_nl.lo - 1) // src_vol_nl.lo
    return IntervalInt(lo, hi)


@dataclass(frozen=True, slots=True)
class FuzzyDilutionWellSpec:
    """Initial well volume (``nL``) and dissolved solute mass (``fmol``) specification."""

    well_id: int
    name: str
    init_vol_nl: int
    init_solute_fmol: int = 0
    dead_vol_nl: int = 10_000
    cap_vol_nl: int = 360_000


@dataclass(frozen=True, slots=True)
class FuzzyDilutionWellState:
    """Abstract ``alpha``-cut volume and compounding solute-mass envelope for one well."""

    vol_nl: IntervalInt
    solute_fmol: IntervalInt
    dead_vol_nl: int
    cap_vol_nl: int

    def concentration_um_bounds(self) -> tuple[float, float]:
        """Return conservative micromolar (``uM = fmol / nL``) concentration bounds ``(lo, hi)``.

        Note ``1 fmol / 1 nL = 10^-15 mol / 10^-9 L = 10^-6 mol/L = 1 uM``.
        """
        if self.vol_nl.hi <= 0:
            return (0.0, 0.0)
        conc_lo = float(self.solute_fmol.lo) / float(self.vol_nl.hi)
        conc_hi = (
            float(self.solute_fmol.hi) / float(self.vol_nl.lo)
            if self.vol_nl.lo > 0
            else float("inf")
        )
        return (conc_lo, conc_hi)


@dataclass(frozen=True, slots=True)
class FuzzyDilutionStage:
    """Microplate fill & serial-dilution stage matching ``LabFillLean.FuzzyDilutionStage``."""

    kind: DilutionStageKind
    src: int
    dst: int = 0
    dsts: tuple[int, ...] = ()
    vol_nl: FuzzyVal = FuzzyVal(0, 0, 0, 0)
    pip_tol_nl: int = 0
    mix_cycles: int = 5

    @classmethod
    def diluent_prefill(
        cls,
        src: int,
        dsts: tuple[int, ...] | list[int],
        vol_nl: FuzzyVal,
        *,
        pip_tol_nl: int = 0,
    ) -> FuzzyDilutionStage:
        """Prefill multiple assay wells with diluent from ``src``."""
        return cls(
            kind="diluent_prefill",
            src=src,
            dsts=tuple(dsts),
            vol_nl=vol_nl,
            pip_tol_nl=pip_tol_nl,
        )

    @classmethod
    def stock_spike(
        cls, src: int, dst: int, vol_nl: FuzzyVal, *, pip_tol_nl: int = 0
    ) -> FuzzyDilutionStage:
        """Spike concentrated stock reagent from ``src`` into head dilution well ``dst``."""
        return cls(
            kind="stock_spike",
            src=src,
            dst=dst,
            vol_nl=vol_nl,
            pip_tol_nl=pip_tol_nl,
        )

    @classmethod
    def serial_transfer(
        cls,
        src: int,
        dst: int,
        vol_nl: FuzzyVal,
        *,
        pip_tol_nl: int = 0,
        mix_cycles: int = 5,
    ) -> FuzzyDilutionStage:
        """Transfer and homogenize one serial-dilution stage ``src -> dst``."""
        return cls(
            kind="serial_transfer",
            src=src,
            dst=dst,
            vol_nl=vol_nl,
            pip_tol_nl=pip_tol_nl,
            mix_cycles=mix_cycles,
        )

    @classmethod
    def multichannel_fill(
        cls,
        src: int,
        col_wells: tuple[int, ...] | list[int],
        vol_nl: FuzzyVal,
        *,
        pip_tol_nl: int = 0,
    ) -> FuzzyDilutionStage:
        """Dispense reagent across an 8-channel column or target well group."""
        return cls(
            kind="multichannel_fill",
            src=src,
            dsts=tuple(col_wells),
            vol_nl=vol_nl,
            pip_tol_nl=pip_tol_nl,
        )

    def narrow_to_core(self) -> FuzzyDilutionStage:
        """Clamp fuzzy volume trapezoid to its ``1``-cut core while retaining ``pip_tol_nl``."""
        return FuzzyDilutionStage(
            kind=self.kind,
            src=self.src,
            dst=self.dst,
            dsts=self.dsts,
            vol_nl=self.vol_nl.clamp_to_core(),
            pip_tol_nl=self.pip_tol_nl,
            mix_cycles=self.mix_cycles,
        )

    def to_lean_dsl(self) -> str:
        """Render as a ``dil_fstage`` clause inside ``plate_protocol``."""
        v_dsl = self.vol_nl.to_lean_dsl()
        if self.kind == "diluent_prefill":
            ds = ", ".join(str(d) for d in self.dsts)
            return f"prefill_diluent {self.src} to [{ds}] vol {v_dsl} pipTol {self.pip_tol_nl}"
        if self.kind == "stock_spike":
            return f"spike_stock {self.src} -> {self.dst} vol {v_dsl} pipTol {self.pip_tol_nl}"
        if self.kind == "serial_transfer":
            return (
                f"serial_dilute {self.src} -> {self.dst} vol {v_dsl} "
                f"pipTol {self.pip_tol_nl} mix {self.mix_cycles}"
            )
        cs = ", ".join(str(c) for c in self.dsts)
        return f"multichannel_fill {self.src} col [{cs}] vol {v_dsl} pipTol {self.pip_tol_nl}"


@dataclass(frozen=True, slots=True)
class FuzzyDilutionProgram:
    """Complete multi-stage microplate serial-dilution & fill program."""

    name: str
    wells: tuple[FuzzyDilutionWellSpec, ...]
    stages: tuple[FuzzyDilutionStage, ...]


@dataclass(frozen=True, slots=True)
class FuzzyDilutionCompileResult:
    """Output of ``compile_fuzzy_dilution_ir`` dual ``Pi / N`` verification."""

    status: DilutionVerdictStatus
    diagnostic: str = ""
    final_state: dict[int, FuzzyDilutionWellState] | None = None
    narrowed_program: FuzzyDilutionProgram | None = None


def eval_fuzzy_dilution_pair(
    alpha_permille: int,
    ws_src: FuzzyDilutionWellState,
    ws_dst: FuzzyDilutionWellState,
    src: int,
    dst: int,
    vol_nl: FuzzyVal,
    pip_tol_nl: int,
) -> tuple[tuple[FuzzyDilutionWellState, FuzzyDilutionWellState] | None, str | None]:
    """Mirror ``LabFillLean.evalFuzzyDilutionPair`` pairwise volume & solute transformer."""
    if not vol_nl.is_well_formed():
        return None, f"malformed fuzzy trapezoid on dilution transfer({src}->{dst})"
    if src == dst:
        return None, f"self-dilution transfer disallowed on well {src}"
    if ws_src.solute_fmol.lo < 0 or ws_src.solute_fmol.hi < ws_src.solute_fmol.lo:
        return None, f"invalid source solute interval on well {src}"

    tol = max(0, pip_tol_nl)
    base_iv = vol_nl.alpha_cut(alpha_permille)
    eff_vol = IntervalInt(base_iv.lo - tol, base_iv.hi + tol)
    if eff_vol.lo <= 0:
        return None, f"non-positive dilution transfer lower bound {eff_vol.lo} nL ({vol_nl.label})"
    if ws_src.vol_nl.lo < eff_vol.hi or ws_src.vol_nl.hi < ws_src.vol_nl.lo:
        return (
            None,
            f"source well {src} insufficient volume {ws_src.vol_nl.lo} nL "
            f"for max aliquot {eff_vol.hi} nL",
        )

    new_src_vol = ws_src.vol_nl.sub(eff_vol)
    new_dst_vol = ws_dst.vol_nl.add(eff_vol)
    if new_src_vol.lo < ws_src.dead_vol_nl:
        return (
            None,
            f"source well {src} dead-volume underflow at alpha={alpha_permille} permille: "
            f"min remaining {new_src_vol.lo} nL < deadVol {ws_src.dead_vol_nl} nL",
        )
    if new_dst_vol.hi > ws_dst.cap_vol_nl:
        return (
            None,
            f"dest well {dst} capacity overflow at alpha={alpha_permille} permille: "
            f"max {new_dst_vol.hi} nL > cap {ws_dst.cap_vol_nl} nL",
        )

    moved_mass = moved_solute_interval(ws_src.solute_fmol, ws_src.vol_nl, eff_vol)
    raw_src_mass = ws_src.solute_fmol.sub(moved_mass)
    new_src_mass = IntervalInt(max(0, raw_src_mass.lo), max(0, raw_src_mass.hi))
    new_dst_mass = ws_dst.solute_fmol.add(moved_mass)
    return (
        FuzzyDilutionWellState(new_src_vol, new_src_mass, ws_src.dead_vol_nl, ws_src.cap_vol_nl),
        FuzzyDilutionWellState(new_dst_vol, new_dst_mass, ws_dst.dead_vol_nl, ws_dst.cap_vol_nl),
    ), None


def step_fuzzy_dilution_at_alpha(
    alpha_permille: int,
    state: dict[int, FuzzyDilutionWellState],
    stage: FuzzyDilutionStage,
) -> tuple[dict[int, FuzzyDilutionWellState] | None, str | None]:
    """Execute one ``FuzzyDilutionStage`` at confidence ``alpha_permille``."""
    next_st = dict(state)
    if stage.kind in ("diluent_prefill", "multichannel_fill"):
        if not stage.dsts:
            return None, f"{stage.kind}(src={stage.src}) requires non-empty destination list"
        targets = stage.dsts
    elif stage.kind == "serial_transfer":
        if stage.mix_cycles < 3:
            return (
                None,
                f"serialTransfer({stage.src}->{stage.dst}) requires >= 3 mix cycles "
                f"(got {stage.mix_cycles})",
            )
        targets = (stage.dst,)
    else:
        targets = (stage.dst,)

    for dst in targets:
        ws_src = next_st.get(stage.src)
        ws_dst = next_st.get(dst)
        if ws_src is None:
            return None, f"undeclared source well {stage.src}"
        if ws_dst is None:
            return None, f"undeclared destination well {dst}"
        pair, err = eval_fuzzy_dilution_pair(
            alpha_permille, ws_src, ws_dst, stage.src, dst, stage.vol_nl, stage.pip_tol_nl
        )
        if err is not None or pair is None:
            return None, err
        next_st[stage.src], next_st[dst] = pair

    return next_st, None


def run_fuzzy_dilution_at_alpha(
    alpha_permille: int, prog: FuzzyDilutionProgram
) -> tuple[dict[int, FuzzyDilutionWellState] | None, str | None]:
    """Run an entire ``FuzzyDilutionProgram`` at confidence ``alpha_permille``."""
    state: dict[int, FuzzyDilutionWellState] = {}
    for w in prog.wells:
        if not (
            0 <= w.dead_vol_nl <= w.cap_vol_nl
            and 0 <= w.init_vol_nl <= w.cap_vol_nl
            and w.init_solute_fmol >= 0
        ):
            return None, f"invalid initial well bounds on {w.name}"
        state[w.well_id] = FuzzyDilutionWellState(
            vol_nl=IntervalInt(w.init_vol_nl, w.init_vol_nl),
            solute_fmol=IntervalInt(w.init_solute_fmol, w.init_solute_fmol),
            dead_vol_nl=w.dead_vol_nl,
            cap_vol_nl=w.cap_vol_nl,
        )
    for stage in prog.stages:
        next_st, err = step_fuzzy_dilution_at_alpha(alpha_permille, state, stage)
        if err is not None or next_st is None:
            return None, err
        state = next_st
    return state, None


def narrow_dilution_program_to_core(prog: FuzzyDilutionProgram) -> FuzzyDilutionProgram:
    """Mirror ``LabFillLean.narrowDilutionProgramToCore``."""
    return FuzzyDilutionProgram(
        name=f"{prog.name} [Core-Narrowed]",
        wells=prog.wells,
        stages=tuple(st.narrow_to_core() for st in prog.stages),
    )


def compile_fuzzy_dilution_ir(prog: FuzzyDilutionProgram) -> FuzzyDilutionCompileResult:
    """Verify ``prog`` under dual ``Pi / N`` logic matching ``compileFuzzyDilutionIR``."""
    st0, err0 = run_fuzzy_dilution_at_alpha(0, prog)
    if err0 is None and st0 is not None:
        return FuzzyDilutionCompileResult(status="necessarily_safe", final_state=st0)
    narrowed = narrow_dilution_program_to_core(prog)
    st_nar, err_nar = run_fuzzy_dilution_at_alpha(0, narrowed)
    if err_nar is None and st_nar is not None:
        return FuzzyDilutionCompileResult(
            status="core_safe_needs_narrowing",
            diagnostic=err0 or "0-cut tail hazard",
            final_state=st_nar,
            narrowed_program=narrowed,
        )
    return FuzzyDilutionCompileResult(
        status="necessarily_unsafe",
        diagnostic=err_nar or err0 or "1-cut core hazard",
    )


def build_fuzzy_serial_dilution_program(
    *,
    name: str = "Serial_Dilution_96Well",
    row: str = "A",
    num_cols: int = 8,
    prefill_ul: float = 100.0,
    transfer_ul: float = 100.0,
    stock_conc_um: float = 10.0,
    rel_pipette_tol: float = 0.015,
    well_dead_vol_ul: float = 15.0,
    well_cap_ul: float = 300.0,
    mix_cycles: int = 5,
) -> FuzzyDilutionProgram:
    """Construct a k-column 96-well serial-dilution ``FuzzyDilutionProgram`` along ``row``."""
    if not (2 <= num_cols <= 12):
        raise ValueError(f"num_cols must be in 2..12, got {num_cols}")
    row_clean = row.strip().upper()
    well_ids = [index_of_well(f"{row_clean}{col}") for col in range(1, num_cols + 1)]

    prefill_nl = ul_to_nl(prefill_ul)
    xfer_nl = ul_to_nl(transfer_ul)
    dead_nl = ul_to_nl(well_dead_vol_ul)
    cap_nl = ul_to_nl(well_cap_ul)
    tol_prefill_nl = max(0, round(prefill_nl * rel_pipette_tol))
    tol_xfer_nl = max(0, round(xfer_nl * rel_pipette_tol))

    diluent_init_nl = max(5_000_000, prefill_nl * num_cols * 3)
    stock_init_nl = max(2_000_000, xfer_nl * 5)
    # 1 uM = 1 fmol / nL => total fmol = stock_init_nl * stock_conc_um
    stock_init_fmol = round(stock_init_nl * float(stock_conc_um))

    wells: list[FuzzyDilutionWellSpec] = [
        FuzzyDilutionWellSpec(
            well_id=96,
            name="diluent_trough",
            init_vol_nl=diluent_init_nl,
            init_solute_fmol=0,
            dead_vol_nl=100_000,
            cap_vol_nl=diluent_init_nl * 2,
        ),
        FuzzyDilutionWellSpec(
            well_id=97,
            name="stock_reagent",
            init_vol_nl=stock_init_nl,
            init_solute_fmol=stock_init_fmol,
            dead_vol_nl=50_000,
            cap_vol_nl=stock_init_nl * 2,
        ),
    ]
    for wid in well_ids:
        wells.append(
            FuzzyDilutionWellSpec(
                well_id=wid,
                name=well_of_index(wid),
                init_vol_nl=0,
                init_solute_fmol=0,
                dead_vol_nl=dead_nl,
                cap_vol_nl=cap_nl,
            )
        )

    stages: list[FuzzyDilutionStage] = [
        FuzzyDilutionStage.diluent_prefill(
            96, well_ids, FuzzyVal.crisp(prefill_nl), pip_tol_nl=tol_prefill_nl
        ),
        FuzzyDilutionStage.stock_spike(
            97, well_ids[0], FuzzyVal.crisp(xfer_nl), pip_tol_nl=tol_xfer_nl
        ),
    ]
    for idx in range(len(well_ids) - 1):
        stages.append(
            FuzzyDilutionStage.serial_transfer(
                well_ids[idx],
                well_ids[idx + 1],
                FuzzyVal.crisp(xfer_nl),
                pip_tol_nl=tol_xfer_nl,
                mix_cycles=mix_cycles,
            )
        )

    return FuzzyDilutionProgram(name=name, wells=tuple(wells), stages=tuple(stages))


def protocol_batch_lane_to_fuzzy_dilution_ir(
    init_state: LabStateBatch,
    protocols: ProtocolBatch,
    *,
    lane: int = 0,
    stock_container: int = 97,
    stock_conc_um: float = 10.0,
    rel_pipette_tol: float = 0.01,
    plate_dead_vol_nl: int = 5_000,
    plate_cap_nl: int = 360_000,
    name: str | None = None,
) -> FuzzyDilutionProgram:
    """Lift one ``labfill`` ``(LabStateBatch, ProtocolBatch)`` plate lane into ``FuzzyDilutionIR``."""
    b, c = init_state.volume.shape
    if not (0 <= lane < b):
        raise ValueError(f"lane {lane} out of batch range 0..{b - 1}")

    init_vols = [int(v) for v in init_state.volume[lane].detach().cpu().tolist()]
    ops = [int(v) for v in protocols.op[lane].detach().cpu().tolist()]
    srcs = [int(v) for v in protocols.src[lane].detach().cpu().tolist()]
    dsts = [int(v) for v in protocols.dst[lane].detach().cpu().tolist()]
    vols = [int(v) for v in protocols.vol[lane].detach().cpu().tolist()]
    pads = [bool(v) for v in protocols.pad_mask[lane].detach().cpu().tolist()]

    touched: set[int] = set()
    stages: list[FuzzyDilutionStage] = []
    for t in range(protocols.max_steps):
        if pads[t] or ops[t] != OP_TRANSFER:
            continue
        s_idx = srcs[t]
        d_idx = dsts[t]
        if not (0 <= s_idx < c and 0 <= d_idx < c):
            continue
        touched.add(s_idx)
        touched.add(d_idx)
        vol_nl = tenths_ul_to_nl(vols[t])
        tol_nl = max(0, round(vol_nl * rel_pipette_tol))
        if s_idx == stock_container:
            stages.append(
                FuzzyDilutionStage.stock_spike(
                    s_idx, d_idx, FuzzyVal.crisp(vol_nl), pip_tol_nl=tol_nl
                )
            )
        elif s_idx >= NUM_WELLS_96:
            stages.append(
                FuzzyDilutionStage.diluent_prefill(
                    s_idx, (d_idx,), FuzzyVal.crisp(vol_nl), pip_tol_nl=tol_nl
                )
            )
        else:
            stages.append(
                FuzzyDilutionStage.serial_transfer(
                    s_idx, d_idx, FuzzyVal.crisp(vol_nl), pip_tol_nl=tol_nl, mix_cycles=5
                )
            )

    well_specs: list[FuzzyDilutionWellSpec] = []
    for cid in sorted(touched):
        v_nl = tenths_ul_to_nl(init_vols[cid])
        w_name = well_of_index(cid) if cid < NUM_WELLS_96 else f"reservoir_{cid}"
        is_ext = cid >= NUM_WELLS_96
        sol_fmol = round(v_nl * float(stock_conc_um)) if cid == stock_container else 0
        cap = max(v_nl * 2, 10_000_000) if is_ext else max(plate_cap_nl, v_nl * 2)
        dead = min(v_nl // 10, 50_000) if is_ext else plate_dead_vol_nl
        well_specs.append(
            FuzzyDilutionWellSpec(
                well_id=cid,
                name=w_name,
                init_vol_nl=v_nl,
                init_solute_fmol=sol_fmol,
                dead_vol_nl=dead,
                cap_vol_nl=cap,
            )
        )

    return FuzzyDilutionProgram(
        name=name or f"LabFill_Batch_Lane_{lane}",
        wells=tuple(well_specs),
        stages=tuple(stages),
    )


def _sanitize_lean_ident(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", raw.strip())
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"plate_{cleaned}"
    return cleaned


def emit_labfill_lean_module(
    prog: FuzzyDilutionProgram,
    *,
    def_name: str | None = None,
    include_guard: bool = True,
) -> str:
    """Emit a standalone Lean 4 module authoring ``prog`` via ``plate_protocol``."""
    ident = _sanitize_lean_ident(def_name or prog.name)
    safe_name = prog.name.replace("\\", "\\\\").replace('"', '\\"')

    well_lines: list[str] = []
    for w in prog.wells:
        w_name = w.name.replace("\\", "\\\\").replace('"', '\\"')
        well_lines.append(
            f'      {{ wellId := {w.well_id}, name := "{w_name}", '
            f"initVolNl := {w.init_vol_nl}, initSoluteFmol := {w.init_solute_fmol}, "
            f"deadVolNl := {w.dead_vol_nl}, capVolNl := {w.cap_vol_nl} }}"
        )

    stage_lines = [f"      {st.to_lean_dsl()}" for st in prog.stages]
    lines = [
        "import LabFillLean",
        "",
        "open LabFillLean",
        "",
        f"def {ident} : FuzzyDilutionProgram :=",
        f'  plate_protocol "{safe_name}"',
        "    with_wells [",
        ",\n".join(well_lines),
        "    ]",
        "    do_stages [",
        ",\n".join(stage_lines),
        "    ]",
    ]

    if include_guard:
        res = compile_fuzzy_dilution_ir(prog)
        lines.append("")
        if res.status == "necessarily_safe":
            lines.append(
                f"#guard match compileFuzzyDilutionIR {ident} with"
                " | .necessarilySafe _ => true | _ => false"
            )
        elif res.status == "core_safe_needs_narrowing":
            lines.append(
                f"#guard match compileFuzzyDilutionIR {ident} with"
                " | .coreSafeNeedsNarrowing _ _ => true | _ => false"
            )
        else:
            lines.append(
                f"#guard match compileFuzzyDilutionIR {ident} with"
                " | .necessarilyUnsafe _ => true | _ => false"
            )

    lines.append("")
    return "\n".join(lines)
