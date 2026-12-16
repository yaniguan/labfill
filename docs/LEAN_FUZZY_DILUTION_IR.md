# Lean 4 Fuzzy Serial-Dilution & Plate-Fill IR (`FuzzyDilutionIR`)

`labfill` (Layer L3) formalizes compounding `alpha`-cut volume and dissolved-solute error propagation across $k$-step microplate serial dilutions and multichannel column fills in [`lean/LabFillLean.lean`](../lean/LabFillLean.lean), paired with a Python analyzer, `ProtocolBatch` bridge, and `.lean` emitter in [`labfill/fuzzy_lean_ir.py`](../labfill/fuzzy_lean_ir.py).

## 1. Compounding `alpha`-Cut Volume (`nL`) & Solute (`fmol`) Semantics

In a $k$-stage serial dilution (`A1 -> A2 -> ... -> Ak`), each stage transfers a fuzzy aliquot `effVol = [vLo, vHi]` (`[vol]_alpha` widened by hardware pipette inaccuracy `+-pipTolNl`) out of a source well whose pre-transfer volume `[sVolLo, sVolHi]` and dissolved solute mass `[mLo, mHi]` (`fmol = 10^-3 pmol`) are already intervals from stage $(j-1)$.

`FuzzyDilutionIR` avoids floating-point drift by computing exact outward-rounded integer solute-transfer bounds (`movedSoluteInterval`):

- `movedLo = (max 0 mLo * max 0 vLo) / sVolHi` (Euclidean floor),
- `movedHi = (max 0 mHi * max 0 vHi + sVolLo - 1) / sVolLo` (exact integer ceiling),

updating source volume/solute (`wsSrc.volNl.sub effVol`, `wsSrc.soluteFmol.sub movedMass` clamped at `0`) and destination volume/solute (`wsDst.volNl.add effVol`, `wsDst.soluteFmol.add movedMass`).

## 2. Machine-Checked Theorems in `LabFillLean.lean` (`0 sorry`, No User Axioms)

| Theorem | Formal Guarantee |
| :--- | :--- |
| `alphaCut_antitone` | Higher confidence `alpha1 <= alpha2` yields nested interval enclosure `[q]_{alpha2} <= [q]_{alpha1}`. |
| `fuzzy_dilution_step_encloses_concrete` | For *any* concrete source volume `sVol in wsSrc.volNl`, concrete solute `sMass in wsSrc.soluteFmol`, concrete destination state `(dVol, dMass)`, nominal aliquot `vNom in [volNl]_alpha`, and pipette error `abs(deltaPip) <= pipTolNl`, concrete post-step volumes and concrete transferred solute `movedAct = (sMass * vAct) / sVol` are conservatively enclosed inside `(wsSrc', wsDst')` while respecting `deadVolNl` and `capVolNl`. |
| `narrowed_dilution_safe` | Both `necessarilySafe` (`N = 1`) and `coreSafeNeedsNarrowing` (`Pi = 1, N < 1` auto-narrowed to `1`-cut core while preserving `+-pipTolNl`) guarantee full `0`-cut verification. |

## 3. Native Lean 4 `plate_protocol` DSL

```lean
def sampleTwoFoldSerialDilution : FuzzyDilutionProgram :=
  plate_protocol "TwoFold_3Col_Serial_Dilution"
    with_wells [
      { wellId := 96, name := "diluent_trough", initVolNl := 5000000, initSoluteFmol := 0,
        deadVolNl := 100000, capVolNl := 15000000 },
      { wellId := 97, name := "stock_10uM", initVolNl := 2000000, initSoluteFmol := 20000000,
        deadVolNl := 50000, capVolNl := 5000000 },
      { wellId := 0, name := "A1", initVolNl := 0, initSoluteFmol := 0, deadVolNl := 15000, capVolNl := 300000 },
      { wellId := 1, name := "A2", initVolNl := 0, initSoluteFmol := 0, deadVolNl := 15000, capVolNl := 300000 }
    ]
    do_stages [
      prefill_diluent 96 to [0, 1] vol crisp(100000) pipTol 1500,
      spike_stock 97 -> 0 vol crisp(100000) pipTol 1500,
      serial_dilute 0 -> 1 vol crisp(100000) pipTol 1500 mix 5
    ]
```

## 4. Python API (`labfill.fuzzy_lean_ir`)

```python
from labfill import (
    build_fuzzy_serial_dilution_program,
    compile_fuzzy_dilution_ir,
    emit_labfill_lean_module,
)

prog = build_fuzzy_serial_dilution_program(row="A", num_cols=8, stock_conc_um=10.0)
verdict = compile_fuzzy_dilution_ir(prog)
lean_module = emit_labfill_lean_module(prog)
```
