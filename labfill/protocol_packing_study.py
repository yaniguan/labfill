"""All-Protocols Naive Padding vs Protocol-Boundary Sequence Packing Training Study.

Compares six batching and sequence-packing arms across all seven protocol suites in `labfill`:
  Corpora / Suites:
    1. `wlp`                    : Wet Lab Protocols (`data/open_corpora/wlp.jsonl`)
    2. `opentrons_shared_data`  : Opentrons OT-2 / Flex JSON robot liquid-handling protocols
    3. `bioplanner`             : BioPlanner / BioProt structured biological procedures
    4. `ord`                    : Open Reaction Database (ORD) synthesis & workup procedures
    5. `smolinstruct`           : SMolInstruct forward/retrosynthesis chemistry procedures
    6. `synthetic_error_twins`  : Variable-length 8-class corrupted protocol error twins
    7. `all_open_protocols_mix` : Pooled heterogeneous split across all 5 real open corpora

  Batching / Packing Arms:
    1. `naive_global_pad`       : Fixed `max_seq_len=1024` padding on every batch
    2. `naive_dynamic_pad`      : Random micro-batch dynamic padding (`pad_to_batch_max`)
    3. `length_bucketed_pad`    : Length-sorted micro-batch dynamic padding
    4. `naive_concat_unmasked`  : Concatenate protocols into `pack_seq_len=1024` WITHOUT
                                  protocol-boundary attention mask or `position_ids` reset
    5. `protocol_pack_tok_norm` : OBFD protocol-boundary packing (`pack_seq_len=1024`, never
                                  splitting mid-step unless > `1024`) + `position_ids` reset +
                                  zero cross-protocol attention + token-averaged cross-entropy
    6. `protocol_pack_seq_norm` : Same OBFD protocol-boundary packing + `position_ids` reset +
                                  zero cross-protocol attention + per-protocol equal-weight loss
                                  `L = (1/M) * sum_{m=1}^M (1/|T_m|) * sum_{t in T_m} ell_{m,t}`
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from labfill.fast_packer import build_csr_cu_seqlens_and_position_ids
from labfill.fill_gpu import (
    _FLASH_ATTN_VARLEN_FUNC,
    _TORCH_VARLEN_ATTN,
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    IGNORE_LABEL,
    NUM_ERROR_CLASSES,
    PAD_TOKEN_ID,
    SEP_TOKEN_ID,
    TransformerBlock,
    build_block_diag_mask,
    detect_gpu_peak_flops,
    pack_lengths_obfd,
    packed_sequence_ce_loss,
)
from labfill.open_corpora import CORPORA_NAMES, load_cached_open_corpora
from labfill.protocol import default_device

STUDY_VOCAB_SIZE = 1024
STEP_SEP_ID = SEP_TOKEN_ID  # 3: explicit protocol step delimiter
SHORT_PROTOCOL_MAX_TOKENS = 256

STUDY_ARMS: tuple[str, ...] = (
    "naive_global_pad",
    "naive_dynamic_pad",
    "length_bucketed_pad",
    "naive_concat_unmasked",
    "protocol_pack_tok_norm",
    "protocol_pack_seq_norm",
)

# Length-power loss sweep (#47): `protocol_pack_alpha_<a>` weights each packed protocol's summed token
# loss by `len ** (a - 1)` (`a=1` is tok_norm, `a=0` is seq_norm); `protocol_pack_const_norm` divides
# the summed token loss by a fixed token budget (`pack_seq_len * target_rows_per_step`), Dr. GRPO style.
LENGTH_POWER_ALPHAS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
LOSS_SWEEP_ARMS: tuple[str, ...] = tuple(
    f"protocol_pack_alpha_{str(a).replace('.', 'p').rstrip('0').rstrip('p') or '0'}" for a in LENGTH_POWER_ALPHAS
) + ("protocol_pack_const_norm",)
ALL_STUDY_ARMS: tuple[str, ...] = STUDY_ARMS + LOSS_SWEEP_ARMS
PACKED_ARMS: frozenset[str] = frozenset(("protocol_pack_tok_norm", "protocol_pack_seq_norm") + LOSS_SWEEP_ARMS)


def arm_loss_config(arm: str, *, pack_seq_len: int, target_rows_per_step: int) -> tuple[str, float, float | None]:
    """Return `(loss_reduction, length_alpha, fixed_denom)` for a study arm."""
    if arm == "protocol_pack_seq_norm":
        return "sequence_mean", 0.0, None
    if arm == "protocol_pack_const_norm":
        return "fixed_horizon", 1.0, float(pack_seq_len * max(1, target_rows_per_step))
    if arm.startswith("protocol_pack_alpha_"):
        if arm not in LOSS_SWEEP_ARMS:
            raise ValueError(f"Unknown length-power arm {arm!r}; expected one of {LOSS_SWEEP_ARMS}")
        return "length_power", LENGTH_POWER_ALPHAS[LOSS_SWEEP_ARMS.index(arm)], None
    if arm not in STUDY_ARMS:
        raise ValueError(f"Unknown study arm {arm!r}; expected one of {ALL_STUDY_ARMS}")
    return "token_mean", 1.0, None


STUDY_CORPORA: tuple[str, ...] = (
    "wlp",
    "opentrons_shared_data",
    "bioplanner",
    "ord",
    "smolinstruct",
    "synthetic_error_twins",
    "all_open_protocols_mix",
)

_SUBWORD_RE = re.compile(r"[A-Za-z_]+|\d+|[^\sA-Za-z0-9_]")

_DOMAIN_LEXICON: tuple[str, ...] = (
    # Opentrons & liquid-handling primitives
    "Opentrons", "commandType", "params", "pipetteId", "labwareId", "wellName", "volume",
    "flowRate", "offset", "x", "y", "z", "pickUpTip", "pickUpTipInPlace", "dropTip",
    "dropTipInPlace", "aspirate", "dispense", "blowout", "touchTip", "moveToWell",
    "loadPipette", "loadLabware", "loadModule", "mount", "left", "right", "magneticModule",
    "temperatureModule", "thermocycler", "heaterShaker", "targetTemperature", "celsius",
    "waitForTemperature", "WaitForDuration", "seconds", "minutes",
    # Wet-lab & BioPlanner verbs / nouns
    "Protocol", "PCR", "DNA", "RNA", "plasmid", "buffer", "enzyme", "primer", "master",
    "mix", "Mix", "incubate", "Incubate", "centrifuge", "Centrifuge", "spin", "Spin",
    "thaw", "Thaw", "seal", "Seal", "unseal", "vortex", "resuspend", "aliquot", "pipette",
    "transfer", "Transfer", "add", "Add", "pellet", "supernatant", "wash", "elute",
    "column", "tube", "plate", "well", "wells", "sample", "samples", "ice", "water",
    "ethanol", "Tris", "EDTA", "NaCl", "MgCl2", "dNTP", "polymerase", "cells", "culture",
    # Units & physical quantities
    "uL", "ul", "mL", "ml", "L", "mg", "ug", "ng", "mM", "uM", "M", "rpm", "RPM", "xg",
    "min", "sec", "hr", "C", "degC", "pH",
    # Chemistry (ORD & SMolInstruct)
    "Task", "Reactants", "Prompt", "Procedure", "Product", "forward_synthesis",
    "retrosynthesis", "Reaction", "ord", "reaction", "type", "index", "solution", "stir",
    "heat", "cool", "quench", "extract", "filter", "concentrate", "purify", "yield",
    "mmol", "equiv", "mol", "atmosphere", "nitrogen", "argon", "solvent", "DCM", "THF",
    "DMF", "DMSO", "MeOH", "EtOH", "EtOAc", "hexane", "toluene", "water", "acid", "base",
    # Common wells & synthetic op markers
    "A1", "A2", "A3", "A4", "A5", "A6", "B1", "B2", "C1", "D1", "E1", "F1", "G1", "H1", "H12",
    "PICK", "DROP", "XFER", "INC", "THAW", "SEAL", "SPIN", "P2", "P20", "P200", "P1000",
    # Seeded-error diagnostic tokens (used identically across all 6 arms)
    "OVERFLOW_CAP", "WRONG_PIPETTE_SCALE", "NO_TIP_MOUNTED", "UNTHAWED_CRYOVIAL",
    "SEALED_FOIL_BLOCKED", "THERMAL_RPM_ERR", "STEP_ORDER_SWAP",
)


def _build_vocab_map() -> dict[str, int]:
    mapping: dict[str, int] = {}
    # 4..99: printable ASCII single characters (32..126 -> 95 slots) + \t
    idx = 4
    for code in range(32, 127):
        mapping[chr(code)] = idx
        idx += 1
    mapping["\t"] = idx
    idx += 1
    for tok in _DOMAIN_LEXICON:
        if tok not in mapping and idx < 512:
            mapping[tok] = idx
            idx += 1
    return mapping


_LEXICON_MAP: dict[str, int] = _build_vocab_map()


def tokenize_subword_piece(piece: str) -> list[int]:
    """Map one regex piece into deterministic `STUDY_VOCAB_SIZE=1024` IDs without `<unk>` collapse."""
    direct = _LEXICON_MAP.get(piece)
    if direct is not None:
        return [direct]
    # Preserve exact digit sequences digit-by-digit when >2 chars so numeric quantities are readable
    if piece.isdigit() and len(piece) <= 6:
        return [_LEXICON_MAP[ch] for ch in piece]
    digest = hashlib.blake2b(piece.encode("utf-8"), digest_size=2).digest()
    bucket = 512 + (int.from_bytes(digest, "little") % (STUDY_VOCAB_SIZE - 512))
    return [bucket]


def tokenize_step_clause(step_text: str) -> list[int]:
    """Tokenize a single protocol step and terminate with explicit `STEP_SEP_ID` (`3`)."""
    out: list[int] = []
    for piece in _SUBWORD_RE.findall(step_text):
        out.extend(tokenize_subword_piece(piece))
    if not out:
        out.append(_LEXICON_MAP.get(".", 4))
    out.append(STEP_SEP_ID)
    return out


def split_protocol_into_steps(text: str, commands: Sequence[dict[str, Any]] | None = None) -> list[str]:
    """Split a protocol record into ordered step strings without losing content."""
    if isinstance(commands, list) and commands:
        header = text.splitlines()[0].strip() if text.strip() else "Opentrons protocol"
        steps = [header] if header else []
        for cmd in commands:
            ctype = str(cmd.get("commandType", "op"))
            params_str = json.dumps(cmd.get("params", {}), separators=(",", ":"), sort_keys=True)
            steps.append(f"{ctype}({params_str})")
        return steps

    raw_lines = [ln.strip() for ln in re.split(r"[\r\n]+", text.strip()) if ln.strip()]
    steps: list[str] = []
    for ln in raw_lines:
        # Further split long multi-sentence paragraphs on semicolons or sentence boundaries
        clauses = [c.strip() for c in re.split(r";\s+|(?<!\d)\.\s+(?=[A-Z0-9(\[])", ln) if c.strip()]
        steps.extend(clauses if clauses else [ln])
    return steps if steps else [text.strip() or "empty_step"]


def canonical_document_fingerprint(corpus: str, rec: dict[str, Any]) -> str:
    """Compute a normalized content fingerprint to guarantee zero cross-split body overlap."""
    cmds = rec.get("commands")
    if corpus == "opentrons_shared_data" and isinstance(cmds, list) and cmds:
        norm_cmds = [
            {"op": str(c.get("commandType", "")), "p": c.get("params", {})}
            for c in cmds
        ]
        payload = json.dumps(norm_cmds, sort_keys=True, separators=(",", ":"))
    else:
        raw_txt = str(rec.get("text", "")).strip()
        if corpus == "opentrons_shared_data" and "\n" in raw_txt:
            raw_txt = "\n".join(raw_txt.splitlines()[1:]).strip()
        payload = re.sub(r"\s+", " ", raw_txt.lower())
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=16).hexdigest()


def inject_seeded_step_corruption(
    steps: Sequence[str],
    err_class: int,
    rng: np.random.Generator,
) -> tuple[list[str], int]:
    """Deterministically corrupt one step in `steps` with typed wet-lab/protocol error `1..7`."""
    if not (1 <= err_class <= 7):
        raise ValueError(f"err_class must be in 1..7, got {err_class}")
    mutated = list(steps) if steps else ["Transfer 25 uL buffer to A1"]
    n = len(mutated)
    # Prefer body steps over title/header step 0 when n >= 2
    target_idx = int(rng.integers(1 if n >= 2 else 0, n))
    orig = mutated[target_idx]

    if err_class == 1:  # overflow volume
        mutated[target_idx] = f"{orig} [aspirate 98500 uL dispense well A1 volume 98500 uL OVERFLOW_CAP]"
    elif err_class == 2:  # wrong pipette / scale mismatch
        mutated[target_idx] = f"{orig} [pipette P2 transfer 4500 mL scale mismatch WRONG_PIPETTE_SCALE]"
    elif err_class == 3:  # missing tip prerequisite
        mutated[target_idx] = f"[NO_TIP_MOUNTED aspirate 50 uL without pickUpTip] {orig}"
    elif err_class == 4:  # skip thaw on frozen stock
        mutated[target_idx] = f"[aspirate frozen -80 C stock without thaw UNTHAWED_CRYOVIAL] {orig}"
    elif err_class == 5:  # operation on sealed container
        mutated[target_idx] = f"{orig} [dispense 40 uL into sealed plate A1 SEALED_FOIL_BLOCKED]"
    elif err_class == 6:  # out-of-range temperature / centrifuge speed
        mutated[target_idx] = f"{orig} [incubate 195 degC centrifuge 85000 rpm THERMAL_RPM_ERR]"
    elif err_class == 7:  # swapped causal step order
        partner = target_idx - 1 if target_idx > 0 else min(target_idx + 1, n - 1)
        if partner != target_idx:
            mutated[target_idx], mutated[partner] = mutated[partner], mutated[target_idx]
        mutated[target_idx] = f"[STEP_ORDER_SWAP dropTip before aspirate] {mutated[target_idx]}"

    return mutated, target_idx


@dataclass
class StudySequenceItem:
    doc_id: str
    fingerprint: str
    corpus: str
    tokens: list[int]
    lm_labels: list[int]
    err_labels: list[int]
    is_corrupted: bool
    err_class: int
    orig_doc_tokens: int

    @property
    def is_short_protocol(self) -> bool:
        return self.orig_doc_tokens <= SHORT_PROTOCOL_MAX_TOKENS


@dataclass
class CorpusSplitSuite:
    corpus: str
    source: str
    train: list[StudySequenceItem]
    val: list[StudySequenceItem]
    test: list[StudySequenceItem]
    num_unique_docs: int
    split_doc_counts: tuple[int, int, int]
    raw_doc_min_tokens: int
    raw_doc_median_tokens: float
    raw_doc_p95_tokens: int
    raw_doc_max_tokens: int
    length_skew_max_over_median: float


def window_steps_to_sequences(
    *,
    doc_id: str,
    fingerprint: str,
    corpus: str,
    steps: Sequence[str],
    corrupted_step_idx: int,
    err_class: int,
    orig_doc_tokens: int,
    pack_seq_len: int = 1024,
) -> list[StudySequenceItem]:
    """Convert step strings into `<= pack_seq_len` sequences without splitting mid-step unless a step > `pack_seq_len`."""
    if pack_seq_len < 8:
        raise ValueError(f"pack_seq_len must be >= 8, got {pack_seq_len}")
    max_body = pack_seq_len - 2  # reserve BOS and EOS

    step_tok_chunks: list[tuple[list[int], list[int]]] = []
    for s_idx, step_str in enumerate(steps):
        st_toks = tokenize_step_clause(step_str)
        lbl_val = int(err_class) if s_idx == corrupted_step_idx else 0
        if len(st_toks) <= max_body:
            st_errs = [IGNORE_LABEL] * (len(st_toks) - 1) + [lbl_val]
            step_tok_chunks.append((st_toks, st_errs))
        else:
            # Single step exceeds pack_seq_len - 2: slice only this oversized step cleanly
            for start in range(0, len(st_toks), max_body):
                sub = st_toks[start : start + max_body]
                if sub[-1] != STEP_SEP_ID and len(sub) < max_body:
                    sub = sub + [STEP_SEP_ID]
                sub_errs = [IGNORE_LABEL] * (len(sub) - 1) + [lbl_val]
                step_tok_chunks.append((sub, sub_errs))

    windows: list[tuple[list[int], list[int]]] = []
    cur_toks: list[int] = []
    cur_errs: list[int] = []
    for st_toks, st_errs in step_tok_chunks:
        if cur_toks and len(cur_toks) + len(st_toks) > max_body:
            windows.append((cur_toks, cur_errs))
            cur_toks = []
            cur_errs = []
        cur_toks.extend(st_toks)
        cur_errs.extend(st_errs)
    if cur_toks:
        windows.append((cur_toks, cur_errs))

    out: list[StudySequenceItem] = []
    is_corr_doc = err_class > 0
    for w_idx, (body_t, body_e) in enumerate(windows):
        full_toks = [BOS_TOKEN_ID] + body_t + [EOS_TOKEN_ID]
        full_errs = [IGNORE_LABEL] + body_e + [IGNORE_LABEL]
        ln = len(full_toks)
        # Mark tokens inside any corrupted step (`lbl > 0` at its trailing STEP_SEP_ID) so LM skips corrupted tokens
        in_corrupt_step = [False] * ln
        step_begin = 1
        for pos in range(1, ln - 1):
            if full_errs[pos] != IGNORE_LABEL:
                if full_errs[pos] > 0:
                    for k in range(step_begin, pos + 1):
                        in_corrupt_step[k] = True
                step_begin = pos + 1

        lm_lbls = [IGNORE_LABEL] * ln
        for pos in range(ln - 1):
            # Predict next token only when next token is uncorrupted clean protocol content
            if not in_corrupt_step[pos + 1]:
                lm_lbls[pos] = full_toks[pos + 1]
        win_has_err = any(e > 0 for e in full_errs)
        # Keep clean windows of clean docs marked is_corrupted=False; mark twin windows True
        out.append(
            StudySequenceItem(
                doc_id=f"{doc_id}#w{w_idx}" if len(windows) > 1 else doc_id,
                fingerprint=fingerprint,
                corpus=corpus,
                tokens=full_toks,
                lm_labels=lm_lbls,
                err_labels=full_errs,
                is_corrupted=is_corr_doc,
                err_class=int(err_class) if win_has_err else 0,
                orig_doc_tokens=orig_doc_tokens,
            )
        )
    return out


def verify_zero_split_overlap(suite: CorpusSplitSuite) -> None:
    """Verify strict document-ID and canonical-fingerprint disjointness across train/val/test."""
    tr_fp = {it.fingerprint for it in suite.train}
    va_fp = {it.fingerprint for it in suite.val}
    te_fp = {it.fingerprint for it in suite.test}
    if (tr_fp & va_fp) or (tr_fp & te_fp) or (va_fp & te_fp):
        raise AssertionError(f"Document fingerprint leakage detected in {suite.corpus!r}")

    tr_base = {it.doc_id.split("#")[0].split("::")[0] for it in suite.train}
    va_base = {it.doc_id.split("#")[0].split("::")[0] for it in suite.val}
    te_base = {it.doc_id.split("#")[0].split("::")[0] for it in suite.test}
    if (tr_base & va_base) or (tr_base & te_base) or (va_base & te_base):
        raise AssertionError(f"Base document ID leakage detected in {suite.corpus!r}")


def build_real_corpus_suite(
    corpus_name: str,
    source_desc: str,
    records: Sequence[dict[str, Any]],
    *,
    pack_seq_len: int = 1024,
    split_seed: int = 42,
) -> CorpusSplitSuite:
    """Deduplicate canonical protocol bodies and build deterministic 70/15/15 disjoint splits + seeded twins."""
    seen_fp: set[str] = set()
    unique_docs: list[tuple[str, str, list[str], int]] = []

    for idx, rec in enumerate(records):
        text = str(rec.get("text", "")).strip()
        if not text:
            continue
        fp = canonical_document_fingerprint(corpus_name, rec)
        if fp in seen_fp:
            continue
        seen_fp.add(fp)
        doc_id = str(rec.get("id", f"{corpus_name}_{idx:04d}"))
        steps = split_protocol_into_steps(text, commands=rec.get("commands"))
        raw_tok_len = 2 + sum(len(tokenize_step_clause(s)) for s in steps)
        unique_docs.append((doc_id, fp, steps, raw_tok_len))

    n_docs = len(unique_docs)
    if n_docs < 6:
        raise ValueError(f"Corpus {corpus_name!r} needs >= 6 unique docs for 70/15/15 split, got {n_docs}")

    corpus_hash = int.from_bytes(hashlib.blake2b(corpus_name.encode("utf-8"), digest_size=4).digest(), "little")
    rng = np.random.default_rng(split_seed + corpus_hash)
    perm = rng.permutation(n_docs).tolist()
    shuffled = [unique_docs[i] for i in perm]

    n_val = max(2, int(round(0.15 * n_docs)))
    n_test = max(2, int(round(0.15 * n_docs)))
    n_train = n_docs - n_val - n_test
    if n_train < 2:
        raise ValueError(f"Insufficient training docs ({n_train}) after 70/15/15 split in {corpus_name!r}")

    train_docs = shuffled[:n_train]
    val_docs = shuffled[n_train : n_train + n_val]
    test_docs = shuffled[n_train + n_val :]

    # Choose twin multiplicity so small corpora cover all 7 error classes in train/val/test
    def _expand_split(
        split_docs: list[tuple[str, str, list[str], int]],
        twins_per_doc: int,
        split_tag: str,
    ) -> list[StudySequenceItem]:
        split_rng = np.random.default_rng(
            split_seed + corpus_hash + (11 if split_tag == "train" else 23 if split_tag == "val" else 37)
        )
        items: list[StudySequenceItem] = []
        err_cursor = 0
        for doc_id, fp, steps, orig_len in split_docs:
            # 1. Clean protocol
            items.extend(
                window_steps_to_sequences(
                    doc_id=doc_id,
                    fingerprint=fp,
                    corpus=corpus_name,
                    steps=steps,
                    corrupted_step_idx=-1,
                    err_class=0,
                    orig_doc_tokens=orig_len,
                    pack_seq_len=pack_seq_len,
                )
            )
            # 2. Seeded-corruption twins strictly within the same split
            for t_k in range(twins_per_doc):
                err_cls = (err_cursor % (NUM_ERROR_CLASSES - 1)) + 1
                err_cursor += 1
                corr_steps, corr_idx = inject_seeded_step_corruption(steps, err_cls, split_rng)
                items.extend(
                    window_steps_to_sequences(
                        doc_id=f"{doc_id}::twin{t_k}_e{err_cls}",
                        fingerprint=fp,
                        corpus=corpus_name,
                        steps=corr_steps,
                        corrupted_step_idx=corr_idx,
                        err_class=err_cls,
                        orig_doc_tokens=orig_len,
                        pack_seq_len=pack_seq_len,
                    )
                )
        return items

    train_twins = 4 if n_train < 20 else (2 if n_train < 90 else 1)
    eval_twins = max(1, math.ceil(7 / max(min(n_val, n_test), 1)))
    eval_twins = max(eval_twins, 2 if min(n_val, n_test) < 15 else 1)

    train_items = _expand_split(train_docs, twins_per_doc=train_twins, split_tag="train")
    val_items = _expand_split(val_docs, twins_per_doc=eval_twins, split_tag="val")
    test_items = _expand_split(test_docs, twins_per_doc=eval_twins, split_tag="test")

    raw_lens = sorted(d[3] for d in unique_docs)
    med_l = float(statistics.median(raw_lens))
    p95_l = raw_lens[min(len(raw_lens) - 1, max(0, int(math.ceil(0.95 * len(raw_lens))) - 1))]
    suite = CorpusSplitSuite(
        corpus=corpus_name,
        source=source_desc,
        train=train_items,
        val=val_items,
        test=test_items,
        num_unique_docs=n_docs,
        split_doc_counts=(n_train, n_val, n_test),
        raw_doc_min_tokens=raw_lens[0],
        raw_doc_median_tokens=round(med_l, 1),
        raw_doc_p95_tokens=p95_l,
        raw_doc_max_tokens=raw_lens[-1],
        length_skew_max_over_median=round(raw_lens[-1] / max(med_l, 1.0), 2),
    )
    verify_zero_split_overlap(suite)
    return suite


def build_synthetic_error_twins_suite(
    *,
    num_templates: int = 240,
    min_steps: int = 3,
    max_steps: int = 95,
    pack_seq_len: int = 1024,
    split_seed: int = 42,
) -> CorpusSplitSuite:
    """Build variable-length 8-class synthetic protocol suite (16..980 tokens) with 70/15/15 disjoint templates."""
    rng = np.random.default_rng(split_seed + 777)
    raw_step_counts = rng.lognormal(mean=2.35, sigma=0.95, size=num_templates)
    step_counts = np.clip(np.round(raw_step_counts).astype(int), min_steps, max_steps)

    pipettes = ("P20", "P200", "P1000")
    wells = ("A1", "A2", "A3", "A4", "B1", "B2", "C1", "D1", "E1", "F1", "G1", "H12")
    reagents = ("buffer", "enzyme", "primer", "sample", "water", "ethanol", "MgCl2", "dNTP")

    records: list[dict[str, Any]] = []
    for idx in range(num_templates):
        n_st = int(step_counts[idx])
        reag_a = reagents[idx % len(reagents)]
        reag_b = reagents[(idx * 3 + 1) % len(reagents)]
        well_dst = wells[idx % len(wells)]
        pip = pipettes[idx % len(pipettes)]
        base_vol = 10 + ((idx * 15) % 190)
        base_temp = 25 + ((idx * 7) % 50)
        steps: list[str] = [
            f"Protocol synth_{idx:04d} reagent {reag_a} {reag_b} target {well_dst}",
            f"Thaw {reag_a} tube on ice for {(idx % 5) + 2} min",
        ]
        for s_k in range(max(1, n_st - 2)):
            src_w = wells[(idx + s_k) % len(wells)]
            dst_w = wells[(idx + s_k * 2 + 1) % len(wells)]
            vol = base_vol + (s_k * 5) % 80
            mode = s_k % 4
            if mode == 0:
                steps.append(f"pickUpTip pipette {pip} aspirate {vol} uL {reag_a} from {src_w} dispense {dst_w} dropTip")
            elif mode == 1:
                steps.append(f"pickUpTip pipette {pip} mix {min(vol, 100)} uL in {dst_w} Vortex 10 sec dropTip")
            elif mode == 2:
                steps.append(f"Incubate plate well {dst_w} at {base_temp} degC for {30 + (s_k * 10) % 120} sec")
            else:
                steps.append(f"Seal plate {dst_w} Centrifuge balanced at {2000 + (s_k * 250) % 3000} rpm for 60 sec")
        records.append(
            {
                "id": f"synth_proto_{idx:04d}",
                "source": "labfill.generate_protocol_sequences (8-class variable-length twins)",
                "text": "\n".join(steps),
            }
        )

    return build_real_corpus_suite(
        "synthetic_error_twins",
        "labfill synthetic variable-length 8-class protocol twins",
        records,
        pack_seq_len=pack_seq_len,
        split_seed=split_seed,
    )


def build_all_open_protocols_mix_suite(
    real_suites: dict[str, CorpusSplitSuite],
) -> CorpusSplitSuite:
    """Pool train/val/test splits across all 5 real open corpora while enforcing zero cross-corpus overlap."""
    ordered_names = ("wlp", "opentrons_shared_data", "bioplanner", "ord", "smolinstruct")
    missing = [c for c in ordered_names if c not in real_suites]
    if missing:
        raise ValueError(f"Missing real open corpora for pooled mix: {missing}")

    # Guard against any accidental cross-corpus fingerprint collision across splits
    owner_split: dict[str, str] = {}
    train_pool: list[StudySequenceItem] = []
    val_pool: list[StudySequenceItem] = []
    test_pool: list[StudySequenceItem] = []

    for cname in ordered_names:
        s = real_suites[cname]
        for split_name, src_list, dst_list in (
            ("train", s.train, train_pool),
            ("val", s.val, val_pool),
            ("test", s.test, test_pool),
        ):
            for it in src_list:
                prev = owner_split.get(it.fingerprint)
                if prev is not None and prev != split_name:
                    continue
                owner_split[it.fingerprint] = split_name
                dst_list.append(it)

    all_clean_lens = sorted(
        it.orig_doc_tokens
        for cname in ordered_names
        for split_items in (real_suites[cname].train, real_suites[cname].val, real_suites[cname].test)
        for it in split_items
        if not it.is_corrupted and ("#w" not in it.doc_id or it.doc_id.endswith("#w0"))
    )
    if not all_clean_lens:
        all_clean_lens = [len(it.tokens) for it in train_pool]
    med_l = float(statistics.median(all_clean_lens))
    p95_l = all_clean_lens[min(len(all_clean_lens) - 1, max(0, int(math.ceil(0.95 * len(all_clean_lens))) - 1))]
    n_tr = sum(real_suites[c].split_doc_counts[0] for c in ordered_names)
    n_va = sum(real_suites[c].split_doc_counts[1] for c in ordered_names)
    n_te = sum(real_suites[c].split_doc_counts[2] for c in ordered_names)

    mix_suite = CorpusSplitSuite(
        corpus="all_open_protocols_mix",
        source="Pooled 5-corpus heterogeneous mix (WLP + Opentrons + BioPlanner + ORD + SMolInstruct)",
        train=train_pool,
        val=val_pool,
        test=test_pool,
        num_unique_docs=n_tr + n_va + n_te,
        split_doc_counts=(n_tr, n_va, n_te),
        raw_doc_min_tokens=all_clean_lens[0],
        raw_doc_median_tokens=round(med_l, 1),
        raw_doc_p95_tokens=p95_l,
        raw_doc_max_tokens=all_clean_lens[-1],
        length_skew_max_over_median=round(all_clean_lens[-1] / max(med_l, 1.0), 2),
    )
    verify_zero_split_overlap(mix_suite)
    return mix_suite


def load_all_study_suites(
    data_dir: str | Path,
    *,
    pack_seq_len: int = 1024,
    split_seed: int = 42,
    synthetic_templates: int = 240,
) -> dict[str, CorpusSplitSuite]:
    """Load all 7 protocol suites (5 cached open corpora + synthetic twins + pooled heterogeneous mix)."""
    cached = load_cached_open_corpora(data_dir)
    missing = [c for c in CORPORA_NAMES if c not in cached]
    if missing:
        raise FileNotFoundError(
            f"Missing cached open corpora {missing} in {data_dir}; run `python scripts/fetch_open_corpora.py` first."
        )

    suites: dict[str, CorpusSplitSuite] = {}
    for cname in ("wlp", "opentrons_shared_data", "bioplanner", "ord", "smolinstruct"):
        src_desc, recs = cached[cname]
        suites[cname] = build_real_corpus_suite(
            cname,
            src_desc,
            recs,
            pack_seq_len=pack_seq_len,
            split_seed=split_seed,
        )

    suites["synthetic_error_twins"] = build_synthetic_error_twins_suite(
        num_templates=synthetic_templates,
        pack_seq_len=pack_seq_len,
        split_seed=split_seed,
    )
    suites["all_open_protocols_mix"] = build_all_open_protocols_mix_suite(suites)
    return suites


# ---------------------------------------------------------------------------
# Batching & Packing Collation Across the 6 Study Arms
# ---------------------------------------------------------------------------


@dataclass
class StudyPreparedBatch:
    mode: str                         # 'padded_causal', 'concat_unmasked', 'packed_dense', 'packed_varlen'
    input_ids: Tensor                 # (B, S) or (T_real,)
    position_ids: Tensor              # (B, S) or (T_real,)
    lm_labels: Tensor                 # (B, S) or (T_real,)
    err_labels: Tensor                # (B, S) or (T_real,)
    seq_id: Tensor | None = None      # (B, S) for packed_dense
    cu_seqlens: Tensor | None = None  # (M + 1,) for packed_varlen
    max_seqlen: int = 0
    seq_lens: list[int] = field(default_factory=list)
    real_tokens: int = 0
    allocated_tokens: int = 0
    bin_capacity_tokens: int = 0

    def to(self, device: torch.device, non_blocking: bool = False) -> "StudyPreparedBatch":
        cu_out: Tensor | None = None
        if self.cu_seqlens is not None:
            target_dt = torch.int32 if device.type == "cuda" else self.cu_seqlens.dtype
            cu_out = self.cu_seqlens.to(device=device, dtype=target_dt, non_blocking=non_blocking)
        return StudyPreparedBatch(
            mode=self.mode,
            input_ids=self.input_ids.to(device, non_blocking=non_blocking),
            position_ids=self.position_ids.to(device, non_blocking=non_blocking),
            lm_labels=self.lm_labels.to(device, non_blocking=non_blocking),
            err_labels=self.err_labels.to(device, non_blocking=non_blocking),
            seq_id=self.seq_id.to(device, non_blocking=non_blocking) if self.seq_id is not None else None,
            cu_seqlens=cu_out,
            max_seqlen=self.max_seqlen,
            seq_lens=self.seq_lens,
            real_tokens=self.real_tokens,
            allocated_tokens=self.allocated_tokens,
            bin_capacity_tokens=self.bin_capacity_tokens,
        )


def collate_study_padded(
    items: Sequence[StudySequenceItem],
    *,
    fixed_seq_len: int | None = None,
) -> StudyPreparedBatch:
    """Right-pad protocol items to `fixed_seq_len` (global pad) or `max(lens)` (dynamic/bucketed pad)."""
    if not items:
        raise ValueError("items must be non-empty")
    b = len(items)
    lens = [len(it.tokens) for it in items]
    max_l = max(lens)
    target_s = fixed_seq_len if fixed_seq_len is not None else max_l
    if target_s < max_l:
        raise ValueError(f"fixed_seq_len={target_s} < max sequence length {max_l}")

    input_ids = torch.full((b, target_s), PAD_TOKEN_ID, dtype=torch.int64)
    position_ids = torch.zeros((b, target_s), dtype=torch.int64)
    lm_labels = torch.full((b, target_s), IGNORE_LABEL, dtype=torch.int64)
    err_labels = torch.full((b, target_s), IGNORE_LABEL, dtype=torch.int64)

    for i, it in enumerate(items):
        n = lens[i]
        input_ids[i, :n] = torch.tensor(it.tokens, dtype=torch.int64)
        position_ids[i, :n] = torch.arange(n, dtype=torch.int64)
        lm_labels[i, :n] = torch.tensor(it.lm_labels, dtype=torch.int64)
        err_labels[i, :n] = torch.tensor(it.err_labels, dtype=torch.int64)

    real_toks = sum(lens)
    alloc_toks = b * target_s
    return StudyPreparedBatch(
        mode="padded_causal",
        input_ids=input_ids,
        position_ids=position_ids,
        lm_labels=lm_labels,
        err_labels=err_labels,
        max_seqlen=max_l,
        seq_lens=lens,
        real_tokens=real_toks,
        allocated_tokens=alloc_toks,
        bin_capacity_tokens=alloc_toks,
    )


def collate_naive_concat_unmasked_rows(
    items: Sequence[StudySequenceItem],
    *,
    pack_seq_len: int = 1024,
) -> list[tuple[Tensor, Tensor, Tensor, list[int], int]]:
    """Concatenate protocols stream-wise into `pack_seq_len` rows WITHOUT boundary masks or position_ids reset."""
    flat_toks: list[int] = []
    flat_lm: list[int] = []
    flat_err: list[int] = []
    for it in items:
        flat_toks.extend(it.tokens)
        flat_lm.extend(it.lm_labels)
        flat_err.extend(it.err_labels)

    rows: list[tuple[Tensor, Tensor, Tensor, list[int], int]] = []
    total = len(flat_toks)
    for start in range(0, total, pack_seq_len):
        end = min(start + pack_seq_len, total)
        n = end - start
        r_tok = torch.full((pack_seq_len,), PAD_TOKEN_ID, dtype=torch.int64)
        r_lm = torch.full((pack_seq_len,), IGNORE_LABEL, dtype=torch.int64)
        r_err = torch.full((pack_seq_len,), IGNORE_LABEL, dtype=torch.int64)
        r_tok[:n] = torch.tensor(flat_toks[start:end], dtype=torch.int64)
        r_lm[:n] = torch.tensor(flat_lm[start:end], dtype=torch.int64)
        r_err[:n] = torch.tensor(flat_err[start:end], dtype=torch.int64)
        # If chunk split mid-protocol, last token in row cannot predict next row's token
        if end < total:
            r_lm[n - 1] = IGNORE_LABEL
        rows.append((r_tok, r_lm, r_err, [n], n))
    return rows


def materialize_obfd_bin_group(
    bin_group: Sequence[Sequence[StudySequenceItem]],
    *,
    pack_seq_len: int = 1024,
    use_varlen: bool = True,
) -> StudyPreparedBatch:
    """Materialize a group of OBFD protocol bins with `position_ids` reset and strict boundary isolation."""
    flat_items = [it for b_list in bin_group for it in b_list]
    flat_lens = [len(it.tokens) for it in flat_items]
    real_toks = sum(flat_lens)
    bin_cap_toks = len(bin_group) * pack_seq_len

    if use_varlen:
        toks_1d = torch.tensor([tok for it in flat_items for tok in it.tokens], dtype=torch.int64)
        lm_1d = torch.tensor([lbl for it in flat_items for lbl in it.lm_labels], dtype=torch.int64)
        err_1d = torch.tensor([err for it in flat_items for err in it.err_labels], dtype=torch.int64)
        cu_i32, pos_i32, max_s = build_csr_cu_seqlens_and_position_ids(flat_lens)
        pos_1d = torch.from_numpy(pos_i32).to(dtype=torch.int64)
        cu_seq = torch.from_numpy(cu_i32).to(dtype=torch.int64)
        return StudyPreparedBatch(
            mode="packed_varlen",
            input_ids=toks_1d,
            position_ids=pos_1d,
            lm_labels=lm_1d,
            err_labels=err_1d,
            cu_seqlens=cu_seq,
            max_seqlen=max_s,
            seq_lens=flat_lens,
            real_tokens=real_toks,
            allocated_tokens=real_toks,
            bin_capacity_tokens=bin_cap_toks,
        )

    r_cnt = len(bin_group)
    chunk_tok = torch.full((r_cnt, pack_seq_len), PAD_TOKEN_ID, dtype=torch.int64)
    chunk_pos = torch.zeros((r_cnt, pack_seq_len), dtype=torch.int64)
    chunk_lm = torch.full((r_cnt, pack_seq_len), IGNORE_LABEL, dtype=torch.int64)
    chunk_err = torch.full((r_cnt, pack_seq_len), IGNORE_LABEL, dtype=torch.int64)
    chunk_sid = torch.zeros((r_cnt, pack_seq_len), dtype=torch.int64)
    arange_row = torch.arange(pack_seq_len, dtype=torch.int64)

    for r_idx, b_list in enumerate(bin_group):
        cursor = 0
        for sid_idx, it in enumerate(b_list, start=1):
            n = len(it.tokens)
            chunk_tok[r_idx, cursor : cursor + n] = torch.tensor(it.tokens, dtype=torch.int64)
            chunk_pos[r_idx, cursor : cursor + n] = arange_row[:n]
            chunk_lm[r_idx, cursor : cursor + n] = torch.tensor(it.lm_labels, dtype=torch.int64)
            chunk_err[r_idx, cursor : cursor + n] = torch.tensor(it.err_labels, dtype=torch.int64)
            chunk_sid[r_idx, cursor : cursor + n] = sid_idx
            cursor += n

    return StudyPreparedBatch(
        mode="packed_dense",
        input_ids=chunk_tok,
        position_ids=chunk_pos,
        lm_labels=chunk_lm,
        err_labels=chunk_err,
        seq_id=chunk_sid,
        max_seqlen=max(flat_lens, default=0),
        seq_lens=flat_lens,
        real_tokens=real_toks,
        allocated_tokens=bin_cap_toks,
        bin_capacity_tokens=bin_cap_toks,
    )


def _partition_into_k_groups(seq: Sequence[Any], k: int) -> list[list[Any]]:
    n = len(seq)
    k_eff = max(1, min(k, n))
    groups: list[list[Any]] = []
    for i in range(k_eff):
        start = (i * n) // k_eff
        end = ((i + 1) * n) // k_eff
        if end > start:
            groups.append(list(seq[start:end]))
    return groups


def build_arm_epoch_steps(
    items: Sequence[StudySequenceItem],
    arm: str,
    *,
    pack_seq_len: int = 1024,
    target_rows_per_step: int = 4,
    max_padded_microbatch: int = 8,
    use_varlen_for_packed: bool = True,
    seed: int = 0,
    epoch: int = 0,
) -> list[list[StudyPreparedBatch]]:
    """Build matched-step-count optimizer batches for one training epoch of `arm`."""
    if arm not in ALL_STUDY_ARMS:
        raise ValueError(f"Unknown study arm {arm!r}; expected one of {ALL_STUDY_ARMS}")
    if not items:
        raise ValueError("items must be non-empty")

    rng = np.random.default_rng(seed * 10007 + epoch * 97 + 13)
    n_items = len(items)

    # Canonical OBFD bin count determines matched optimizer steps per epoch across all 6 arms
    perm_obfd_ties = rng.permutation(n_items).tolist()
    shuffled_for_obfd = [items[i] for i in perm_obfd_ties]
    obfd_lens = [len(it.tokens) for it in shuffled_for_obfd]
    obfd_slices = pack_lengths_obfd(obfd_lens, bin_cap=pack_seq_len)
    num_obfd_bins = len(obfd_slices)

    # Ensure >= 8 optimizer steps/epoch on smaller corpora and <= ~64 steps/epoch on pooled mix
    if num_obfd_bins < 8 * target_rows_per_step:
        eff_rows = max(1, num_obfd_bins // 10)
    elif num_obfd_bins > 80 * target_rows_per_step:
        eff_rows = max(target_rows_per_step, math.ceil(num_obfd_bins / 64))
    else:
        eff_rows = target_rows_per_step
    num_opt_steps = max(1, min(math.ceil(num_obfd_bins / eff_rows), n_items))

    if arm in PACKED_ARMS:
        bins_items = [[shuffled_for_obfd[orig_idx] for orig_idx, _off, _ln in b_sl] for b_sl in obfd_slices]
        bin_order = rng.permutation(len(bins_items)).tolist()
        ordered_bins = [bins_items[i] for i in bin_order]
        bin_groups = _partition_into_k_groups(ordered_bins, num_opt_steps)
        return [
            [materialize_obfd_bin_group(bg, pack_seq_len=pack_seq_len, use_varlen=use_varlen_for_packed)]
            for bg in bin_groups
        ]

    if arm == "naive_concat_unmasked":
        perm = rng.permutation(n_items).tolist()
        shuf_items = [items[i] for i in perm]
        concat_rows = collate_naive_concat_unmasked_rows(shuf_items, pack_seq_len=pack_seq_len)
        row_groups = _partition_into_k_groups(concat_rows, num_opt_steps)
        steps_out: list[list[StudyPreparedBatch]] = []
        for rg in row_groups:
            r_cnt = len(rg)
            tok_2d = torch.stack([r[0] for r in rg], dim=0)
            lm_2d = torch.stack([r[1] for r in rg], dim=0)
            err_2d = torch.stack([r[2] for r in rg], dim=0)
            # Explicit NO position_ids reset: monotonic 0..pack_seq_len-1 across every concatenated row
            pos_2d = torch.arange(pack_seq_len, dtype=torch.int64).unsqueeze(0).expand(r_cnt, pack_seq_len).contiguous()
            r_lens = [ln for r in rg for ln in r[3]]
            real_t = sum(r[4] for r in rg)
            alloc_t = r_cnt * pack_seq_len
            steps_out.append(
                [
                    StudyPreparedBatch(
                        mode="concat_unmasked",
                        input_ids=tok_2d,
                        position_ids=pos_2d,
                        lm_labels=lm_2d,
                        err_labels=err_2d,
                        max_seqlen=pack_seq_len,
                        seq_lens=r_lens,
                        real_tokens=real_t,
                        allocated_tokens=alloc_t,
                        bin_capacity_tokens=alloc_t,
                    )
                ]
            )
        return steps_out

    # Arms 1, 2, 3: padded sequence batching with matched optimizer step count
    if arm == "length_bucketed_pad":
        jitter = rng.random(n_items)
        order = sorted(range(n_items), key=lambda i: (len(items[i].tokens), float(jitter[i])))
        sorted_items = [items[i] for i in order]
        raw_groups = _partition_into_k_groups(sorted_items, num_opt_steps)
        group_order = rng.permutation(len(raw_groups)).tolist()
        step_item_groups = [raw_groups[i] for i in group_order]
    else:
        perm = rng.permutation(n_items).tolist()
        shuf_items = [items[i] for i in perm]
        step_item_groups = _partition_into_k_groups(shuf_items, num_opt_steps)

    fixed_len = pack_seq_len if arm == "naive_global_pad" else None
    padded_steps: list[list[StudyPreparedBatch]] = []
    for grp in step_item_groups:
        mbs: list[StudyPreparedBatch] = []
        for start in range(0, len(grp), max_padded_microbatch):
            sub = grp[start : start + max_padded_microbatch]
            mbs.append(collate_study_padded(sub, fixed_seq_len=fixed_len))
        padded_steps.append(mbs)
    return padded_steps


# ---------------------------------------------------------------------------
# Dual-Head Causal Protocol Transformer & Hardware Capability Probes
# ---------------------------------------------------------------------------


def _build_sinusoidal_position_table(max_seq_len: int, d_model: int, scale: float = 0.20) -> Tensor:
    """Build non-parametric sinusoidal position encodings (`0` trainable lookup weights -> zero position memorization)."""
    pe = torch.zeros(max_seq_len, d_model, dtype=torch.float32)
    position = torch.arange(0, max_seq_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / float(d_model)))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
    return pe * scale


class DualHeadProtocolTransformer(nn.Module):
    """Causal Protocol Transformer (`4–6` layers) with weight-tied next-token LM + 8-class step-error head."""

    def __init__(
        self,
        vocab_size: int = STUDY_VOCAB_SIZE,
        max_seq_len: int = 1024,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 1024,
        num_error_classes: int = NUM_ERROR_CLASSES,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.num_error_classes = num_error_classes

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding.from_pretrained(
            _build_sinusoidal_position_table(max_seq_len, d_model),
            freeze=True,
        )
        self.emb_drop = nn.Dropout(dropout)
        self.layer_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    causal=True,
                )
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying stabilizes small-corpus perplexity
        self.err_head = nn.Linear(d_model, num_error_classes)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                if mod.weight.requires_grad:
                    nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None and mod.bias.requires_grad:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                if mod.weight.requires_grad:
                    nn.init.normal_(mod.weight, mean=0.0, std=0.02)
            elif isinstance(mod, nn.LayerNorm):
                nn.init.ones_(mod.weight)
                nn.init.zeros_(mod.bias)

    def forward(self, batch: StudyPreparedBatch) -> tuple[Tensor, Tensor]:
        x = self.emb_drop(self.tok_emb(batch.input_ids) + self.pos_emb(batch.position_ids))
        if batch.mode == "packed_varlen":
            if batch.cu_seqlens is None:
                raise ValueError("cu_seqlens required for mode='packed_varlen'")
            for blk in self.blocks:
                x = self.layer_drop(blk.forward_varlen(x, batch.cu_seqlens, max_seqlen=batch.max_seqlen))
        elif batch.mode == "packed_dense":
            if batch.seq_id is None:
                raise ValueError("seq_id required for mode='packed_dense'")
            attn_mask = build_block_diag_mask(batch.seq_id, causal=True)
            for blk in self.blocks:
                x = self.layer_drop(blk.forward_dense(x, attn_mask=attn_mask))
        elif batch.mode in ("padded_causal", "concat_unmasked"):
            # Right-padded single-protocol causal rows & unmasked concat rows use native Flash/Cutlass causal SDPA
            for blk in self.blocks:
                x = self.layer_drop(blk.forward_dense(x, attn_mask=None))
        else:
            raise ValueError(f"Unsupported StudyPreparedBatch mode={batch.mode!r}")

        h = self.ln_f(x)
        return self.lm_head(h), self.err_head(h)


def select_amp_and_varlen_support(device: torch.device) -> tuple[torch.dtype | None, bool, bool, str]:
    """Return `(amp_dtype, needs_grad_scaler, use_varlen_pack, precision_tag)` for `device`."""
    if device.type != "cuda":
        return None, False, True, "fp32"

    major, _minor = torch.cuda.get_device_capability(device)
    bf16_hw = major >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if bf16_hw else torch.float16
    needs_scaler = amp_dtype == torch.float16
    prec_tag = "bf16" if bf16_hw else "fp16"

    # Probe whether varlen FlashAttention-2 (flash_attn or torch varlen_attn) runs forward+backward on this GPU
    use_varlen = False
    if _FLASH_ATTN_VARLEN_FUNC is not None or _TORCH_VARLEN_ATTN is not None:
        try:
            q = torch.randn(16, 4, 64, device=device, dtype=amp_dtype, requires_grad=True)
            cu = torch.tensor([0, 7, 16], device=device, dtype=torch.int32)
            if _FLASH_ATTN_VARLEN_FUNC is not None:
                out = _FLASH_ATTN_VARLEN_FUNC(q, q, q, cu, cu, 9, 9, causal=True)
            else:
                out = _TORCH_VARLEN_ATTN(q, q, q, cu, cu, 9, 9, window_size=(-1, 0))
            out.sum().backward()
            torch.cuda.synchronize(device)
            use_varlen = True
        except Exception:
            use_varlen = False

    return amp_dtype, needs_scaler, use_varlen, prec_tag


def count_dual_head_batch_flops(
    model: DualHeadProtocolTransformer,
    batch: StudyPreparedBatch,
) -> tuple[float, float]:
    """Return `(useful_flops, executed_flops)` for 1 forward+backward step (`3x` fwd, PaLM Appendix B)."""
    n_l = model.n_layers
    d = model.d_model
    f = model.d_ff
    c_total = model.vocab_size + model.num_error_classes

    linear_fwd_per_tok = float(n_l * (8 * d * d + 4 * d * f) + 2 * d * c_total)
    real_toks = float(batch.real_tokens)
    attn_pairs_real = float(sum(0.5 * s * (s + 1) for s in batch.seq_lens))
    useful_fwd = linear_fwd_per_tok * real_toks + float(4 * n_l * d) * attn_pairs_real

    if batch.mode == "packed_varlen":
        exec_fwd = useful_fwd
    else:
        b_rows, s_len = batch.input_ids.shape
        if batch.mode in ("padded_causal", "concat_unmasked"):
            attn_pairs_exec = 0.5 * float(b_rows) * float(s_len) * float(s_len + 1)
        else:
            attn_pairs_exec = float(b_rows * s_len * s_len)
        exec_fwd = linear_fwd_per_tok * float(batch.allocated_tokens) + float(4 * n_l * d) * attn_pairs_exec

    return 3.0 * useful_fwd, 3.0 * exec_fwd


def compute_dual_head_loss(
    lm_logits: Tensor,
    err_logits: Tensor,
    batch: StudyPreparedBatch,
    *,
    loss_reduction: str = "token_mean",
    aux_err_weight: float = 1.0,
    err_class_weights: Tensor | None = None,
    length_alpha: float = 1.0,
    fixed_denom: float | None = None,
) -> tuple[Tensor, int, int]:
    """Compute combined causal LM + step-corruption loss under `token_mean` or per-protocol `sequence_mean`."""
    if loss_reduction == "length_power" and float(length_alpha) == 0.0:
        # alpha=0 is sequence_mean by definition; share its code path so both arms train bit-identically
        loss_reduction = "sequence_mean"
    lm_active_cnt = int((batch.lm_labels != IGNORE_LABEL).sum().item())
    err_active_cnt = int((batch.err_labels != IGNORE_LABEL).sum().item())

    lm_loss = packed_sequence_ce_loss(
        lm_logits,
        batch.lm_labels,
        loss_reduction=loss_reduction,
        seq_id=batch.seq_id,
        cu_seqlens=batch.cu_seqlens,
        fixed_denom=fixed_denom,
        length_alpha=length_alpha,
        ignore_index=IGNORE_LABEL,
    )

    err_f32 = err_logits.float()
    active_err = batch.err_labels != IGNORE_LABEL
    active_err_f = active_err.to(torch.float32)
    raw_err_loss = F.cross_entropy(
        err_f32.reshape(-1, err_f32.shape[-1]),
        batch.err_labels.reshape(-1),
        weight=err_class_weights,
        ignore_index=IGNORE_LABEL,
        reduction="none",
    ).reshape(batch.err_labels.shape)

    if loss_reduction == "token_mean":
        denom = active_err_f.sum().clamp(min=1.0)
        err_loss = (raw_err_loss * active_err_f).sum() / denom
    elif loss_reduction == "sequence_mean":
        # Exact L = (1/M) * sum_{m=1}^M (1/|T_m|) * sum_{t in T_m} ell_{m,t}
        from labfill.fill_gpu import _per_sequence_inv_len_weights

        tok_inv_len, k_seqs = _per_sequence_inv_len_weights(
            batch.err_labels,
            active_err,
            seq_id=batch.seq_id,
            cu_seqlens=batch.cu_seqlens,
        )
        err_loss = torch.where(
            k_seqs > 0,
            (raw_err_loss * tok_inv_len).sum() / k_seqs.clamp(min=1.0),
            err_f32.sum() * 0.0,
        )
    elif loss_reduction == "length_power":
        from labfill.fill_gpu import length_power_token_weights

        w_err = length_power_token_weights(
            batch.err_labels, active_err, length_alpha, seq_id=batch.seq_id, cu_seqlens=batch.cu_seqlens
        )
        denom = w_err.sum()
        err_loss = torch.where(denom > 0, (raw_err_loss * w_err).sum() / denom.clamp(min=1e-12), err_f32.sum() * 0.0)
    elif loss_reduction == "fixed_horizon":
        if fixed_denom is None or fixed_denom <= 0:
            raise ValueError("fixed_horizon needs fixed_denom > 0")
        err_loss = (raw_err_loss * active_err_f).sum() / float(fixed_denom)
    else:
        raise ValueError(f"Unsupported loss_reduction={loss_reduction!r}")

    return lm_loss + aux_err_weight * err_loss, lm_active_cnt, err_active_cnt


# ---------------------------------------------------------------------------
# Held-Out Evaluation (LM Perplexity, Accuracy, Stratified NLL & Step Macro-F1)
# ---------------------------------------------------------------------------


def _macro_f1_from_counts(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int = 8) -> float:
    """Compute unweighted Macro-F1 across all classes present in `y_true` (or `0..num_classes-1`)."""
    tp = [0] * num_classes
    fp = [0] * num_classes
    fn = [0] * num_classes
    support = [0] * num_classes
    for yt, yp in zip(y_true, y_pred, strict=True):
        if 0 <= yt < num_classes:
            support[yt] += 1
            if yp == yt:
                tp[yt] += 1
            else:
                fn[yt] += 1
                if 0 <= yp < num_classes:
                    fp[yp] += 1

    f1s: list[float] = []
    for c in range(num_classes):
        if support[c] == 0:
            continue
        denom = 2 * tp[c] + fp[c] + fn[c]
        f1s.append((2.0 * tp[c] / denom) if denom > 0 else 0.0)
    return float(sum(f1s) / len(f1s)) if f1s else 0.0


def _binary_corrupt_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    tp = sum(1 for yt, yp in zip(y_true, y_pred, strict=True) if yt > 0 and yp > 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred, strict=True) if yt == 0 and yp > 0)
    fn = sum(1 for yt, yp in zip(y_true, y_pred, strict=True) if yt > 0 and yp == 0)
    denom = 2 * tp + fp + fn
    return float(2.0 * tp / denom) if denom > 0 else 0.0


@dataclass
class SplitEvalMetrics:
    lm_nll: float
    lm_seq_nll: float
    lm_ppl: float
    lm_seq_ppl: float
    next_token_acc: float
    step_macro_f1: float
    binary_corrupt_f1: float
    short_protocol_nll: float | None
    long_protocol_nll: float | None
    # Per clean protocol `(mean_token_nll, active_token_count)`, used for length-power checkpoint selection
    seq_nll_terms: tuple[tuple[float, int], ...] = field(default=(), repr=False)

    def length_power_nll(self, alpha: float) -> float:
        """Validation NLL weighted per protocol by `len ** alpha`, matching the `length_power` training loss.

        `alpha=0` returns `lm_seq_nll` (protocol mean) and `alpha=1` returns `lm_nll` (token mean) exactly.
        """
        a = float(alpha)
        if a == 0.0:
            return self.lm_seq_nll
        if a == 1.0 or not self.seq_nll_terms:
            return self.lm_nll
        num = sum(float(cnt) ** a * nll for nll, cnt in self.seq_nll_terms)
        den = sum(float(cnt) ** a for _, cnt in self.seq_nll_terms)
        return num / den if den > 0 else self.lm_nll


def val_selection_score(v: SplitEvalMetrics, loss_reduction: str, length_alpha: float = 1.0) -> float:
    """Checkpoint selection score: validation NLL under the arm's own length weighting + step error.

    `sequence_mean` arms use the protocol-mean NLL, `length_power` arms the `len ** alpha` weighted NLL
    (so `protocol_pack_alpha_0` selects exactly like `protocol_pack_seq_norm`), all others the token NLL.
    """
    if loss_reduction == "sequence_mean":
        primary_nll = v.lm_seq_nll
    elif loss_reduction == "length_power":
        primary_nll = v.length_power_nll(length_alpha)
    else:
        primary_nll = v.lm_nll
    return primary_nll + 0.35 * (1.0 - v.step_macro_f1)


@torch.no_grad()
def evaluate_study_split(
    model: DualHeadProtocolTransformer,
    items: Sequence[StudySequenceItem],
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    eval_batch_size: int = 16,
) -> SplitEvalMetrics:
    """Evaluate standalone protocol NLL/PPL, next-token top-1 accuracy, stratified NLL & 8-class step Macro-F1."""
    was_training = model.training
    model.eval()
    amp_enabled = device.type == "cuda" and amp_dtype is not None

    total_lm_loss = 0.0
    total_lm_toks = 0
    total_lm_correct = 0
    seq_nlls: list[float] = []
    seq_nll_terms: list[tuple[float, int]] = []
    short_nlls: list[float] = []
    long_nlls: list[float] = []

    step_y_true: list[int] = []
    step_y_pred: list[int] = []

    for start in range(0, len(items), eval_batch_size):
        sub = items[start : start + eval_batch_size]
        batch = collate_study_padded(sub, fixed_seq_len=None).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype or torch.float32, enabled=amp_enabled):
            lm_logits, err_logits = model(batch)

        lm_f32 = lm_logits.float()
        err_f32 = err_logits.float()
        tok_ce = F.cross_entropy(
            lm_f32.reshape(-1, lm_f32.shape[-1]),
            batch.lm_labels.reshape(-1),
            ignore_index=IGNORE_LABEL,
            reduction="none",
        ).reshape(batch.lm_labels.shape)
        lm_preds = lm_f32.argmax(dim=-1)

        tok_ce_cpu = tok_ce.cpu()
        lm_lbl_cpu = batch.lm_labels.cpu()
        lm_pred_cpu = lm_preds.cpu()
        err_log_cpu = err_f32.cpu()

        for row_i, it in enumerate(sub):
            n = len(it.tokens)
            # 1. Clean protocol causal LM evaluation (unbiased by injected error tokens)
            if not it.is_corrupted:
                row_lbl = lm_lbl_cpu[row_i, :n]
                act = row_lbl != IGNORE_LABEL
                cnt = int(act.sum().item())
                if cnt > 0:
                    s_loss = float(tok_ce_cpu[row_i, :n][act].sum().item())
                    mean_nll = s_loss / cnt
                    total_lm_loss += s_loss
                    total_lm_toks += cnt
                    total_lm_correct += int((lm_pred_cpu[row_i, :n][act] == row_lbl[act]).sum().item())
                    seq_nlls.append(mean_nll)
                    seq_nll_terms.append((mean_nll, cnt))
                    if it.is_short_protocol:
                        short_nlls.append(mean_nll)
                    else:
                        long_nlls.append(mean_nll)

            # 2. Causal step-delimiter (`STEP_SEP_ID`) 8-class corrupted-step readout
            for pos in range(1, n - 1):
                lbl_s = int(it.err_labels[pos])
                if lbl_s != IGNORE_LABEL:
                    pred_s = int(err_log_cpu[row_i, pos].argmax().item())
                    step_y_true.append(lbl_s)
                    step_y_pred.append(pred_s)

    # Fallback if a synthetic subset contains only twins without uncorrupted items
    if total_lm_toks == 0:
        for start in range(0, len(items), eval_batch_size):
            sub = items[start : start + eval_batch_size]
            batch = collate_study_padded(sub, fixed_seq_len=None).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype or torch.float32, enabled=amp_enabled):
                lm_logits, _ = model(batch)
            lm_f32 = lm_logits.float()
            tok_ce = F.cross_entropy(
                lm_f32.reshape(-1, lm_f32.shape[-1]),
                batch.lm_labels.reshape(-1),
                ignore_index=IGNORE_LABEL,
                reduction="none",
            ).reshape(batch.lm_labels.shape)
            act = batch.lm_labels != IGNORE_LABEL
            cnt = int(act.sum().item())
            if cnt > 0:
                total_lm_loss += float(tok_ce[act].sum().item())
                total_lm_toks += cnt
                total_lm_correct += int((lm_f32.argmax(dim=-1)[act] == batch.lm_labels[act]).sum().item())

    if was_training:
        model.train()

    lm_nll = total_lm_loss / max(total_lm_toks, 1)
    lm_seq_nll = float(sum(seq_nlls) / len(seq_nlls)) if seq_nlls else lm_nll
    lm_ppl = float(math.exp(min(lm_nll, 20.0)))
    lm_seq_ppl = float(math.exp(min(lm_seq_nll, 20.0)))
    acc = total_lm_correct / max(total_lm_toks, 1)
    macro_f1 = _macro_f1_from_counts(step_y_true, step_y_pred, num_classes=NUM_ERROR_CLASSES)
    bin_f1 = _binary_corrupt_f1(step_y_true, step_y_pred)

    return SplitEvalMetrics(
        lm_nll=lm_nll,
        lm_seq_nll=lm_seq_nll,
        lm_ppl=lm_ppl,
        lm_seq_ppl=lm_seq_ppl,
        next_token_acc=acc,
        step_macro_f1=macro_f1,
        binary_corrupt_f1=bin_f1,
        short_protocol_nll=float(sum(short_nlls) / len(short_nlls)) if short_nlls else None,
        long_protocol_nll=float(sum(long_nlls) / len(long_nlls)) if long_nlls else None,
        seq_nll_terms=tuple(seq_nll_terms),
    )


# ---------------------------------------------------------------------------
# Single-Seed & Multi-Seed Training Loop (Iso-Epoch + Matched Iso-Time)
# ---------------------------------------------------------------------------


@dataclass
class SeedArmRunResult:
    corpus: str
    arm: str
    seed: int
    epochs: int
    real_tokens_seen: int
    allocated_tokens_seen: int
    bin_capacity_tokens_seen: int
    optimizer_steps_iso_epoch: int
    padding_waste_pct: float
    obfd_bin_waste_pct: float
    train_wall_sec: float
    real_tok_per_sec: float
    step_latency_ms: float
    peak_vram_mb: float
    useful_tflops_per_sec: float
    mfu_pct: float | None
    iso_epoch_val_nll: float
    iso_epoch_test_nll: float
    iso_epoch_test_seq_nll: float
    iso_epoch_test_ppl: float
    iso_epoch_test_seq_ppl: float
    iso_epoch_test_acc: float
    iso_epoch_test_macro_f1: float
    iso_epoch_test_binary_f1: float
    iso_epoch_short_nll: float | None
    iso_epoch_long_nll: float | None
    iso_time_budget_sec: float
    iso_time_actual_sec: float
    iso_time_epochs_completed: float
    iso_time_test_nll: float
    iso_time_test_ppl: float
    iso_time_test_acc: float
    iso_time_test_macro_f1: float


def _mean_std(vals: Sequence[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0}
    m = float(statistics.mean(vals))
    s = float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0
    return {"mean": round(m, 4), "std": round(s, 4)}


def _compute_balanced_err_weights(items: Sequence[StudySequenceItem], device: torch.device) -> Tensor:
    counts = [0] * NUM_ERROR_CLASSES
    for it in items:
        for lbl in it.err_labels:
            if 0 <= lbl < NUM_ERROR_CLASSES:
                counts[lbl] += 1
    present = max(1, sum(1 for c in counts if c > 0))
    total = max(1, sum(counts))
    raw = [
        (float(total) / float(present * c)) if c > 0 else 0.0
        for c in counts
    ]
    mean_w = sum(raw) / max(len(raw), 1)
    norm_w = [w / max(mean_w, 1e-6) for w in raw]
    return torch.tensor(norm_w, dtype=torch.float32, device=device)


def train_single_arm_seed(
    suite: CorpusSplitSuite,
    arm: str,
    *,
    init_state: dict[str, Tensor],
    seed: int,
    epochs: int = 20,
    pack_seq_len: int = 1024,
    lr: float = 1e-3,
    d_model: int = 256,
    n_heads: int = 4,
    n_layers: int = 4,
    d_ff: int = 1024,
    target_rows_per_step: int = 4,
    max_padded_microbatch: int = 8,
    iso_time_budget_sec: float | None = None,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    needs_scaler: bool,
    use_varlen_pack: bool,
    peak_flops_per_sec: float | None,
) -> SeedArmRunResult:
    """Train one `(corpus, arm, seed)` from `init_state`, recording both Iso-Epoch and Iso-Time metrics."""
    torch.manual_seed(seed + 1000)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed + 1000)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model = DualHeadProtocolTransformer(
        vocab_size=STUDY_VOCAB_SIZE,
        max_seq_len=pack_seq_len,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
    ).to(device)
    model.load_state_dict(init_state)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and needs_scaler))
    amp_enabled = device.type == "cuda" and amp_dtype is not None

    loss_reduction, length_alpha, fixed_denom = arm_loss_config(
        arm, pack_seq_len=pack_seq_len, target_rows_per_step=target_rows_per_step
    )
    err_weights = _compute_balanced_err_weights(suite.train, device)

    # Pre-build deterministic epoch step lists on CPU so host collation never pollutes GPU step timing
    epoch_step_lists = [
        build_arm_epoch_steps(
            suite.train,
            arm,
            pack_seq_len=pack_seq_len,
            target_rows_per_step=target_rows_per_step,
            max_padded_microbatch=max_padded_microbatch,
            use_varlen_for_packed=use_varlen_pack,
            seed=seed,
            epoch=ep,
        )
        for ep in range(epochs)
    ]

    total_iso_epoch_steps = sum(len(s) for s in epoch_step_lists)
    warmup_steps = max(2, int(0.10 * total_iso_epoch_steps))

    #Untimed 1-step kernel warmup on a clone if CUDA so cuBLAS/FlashAttention JIT doesn't skew arm 1
    if device.type == "cuda":
        first_mb = epoch_step_lists[0][0][0].to(device)
        with torch.no_grad(), torch.amp.autocast(
            device_type="cuda", dtype=amp_dtype or torch.float32, enabled=amp_enabled
        ):
            _ = model(first_mb)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    cum_train_sec = 0.0
    global_step = 0
    real_toks_seen = 0
    alloc_toks_seen = 0
    bin_cap_toks_seen = 0
    useful_flops_seen = 0.0

    iso_time_eval: SplitEvalMetrics | None = None
    iso_time_recorded_sec = 0.0
    iso_time_recorded_epochs = 0.0

    best_val_score_ep = float("inf")
    best_state_ep: dict[str, Tensor] | None = None
    best_val_score_time = float("inf")
    best_state_time: dict[str, Tensor] | None = None

    def _val_selection_score(v: SplitEvalMetrics) -> float:
        return val_selection_score(v, loss_reduction, length_alpha)

    def _run_one_opt_step(mbs_cpu: list[StudyPreparedBatch], cur_step: int) -> tuple[float, int, int, int, float]:
        # Linear warmup (10%) followed by smooth cosine decay to 0.15 * lr floor
        if cur_step < warmup_steps:
            lr_scale = float(cur_step + 1) / float(warmup_steps)
        else:
            prog = min(1.0, float(cur_step - warmup_steps) / float(max(total_iso_epoch_steps - warmup_steps, 1)))
            lr_scale = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr * lr_scale

        mbs_dev = [mb.to(device, non_blocking=(device.type == "cuda")) for mb in mbs_cpu]
        step_lm_toks = max(1, sum(int((mb.lm_labels != IGNORE_LABEL).sum().item()) for mb in mbs_dev))
        step_real = sum(mb.real_tokens for mb in mbs_dev)
        step_alloc = sum(mb.allocated_tokens for mb in mbs_dev)
        step_bincap = sum(mb.bin_capacity_tokens for mb in mbs_dev)
        step_u_flops = sum(count_dual_head_batch_flops(model, mb)[0] for mb in mbs_dev)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        for mb in mbs_dev:
            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype or torch.float32, enabled=amp_enabled
            ):
                lm_logits, err_logits = model(mb)
                mb_loss, mb_lm_cnt, _ = compute_dual_head_loss(
                    lm_logits,
                    err_logits,
                    mb,
                    loss_reduction=loss_reduction,
                    err_class_weights=err_weights,
                    length_alpha=length_alpha,
                    fixed_denom=fixed_denom,
                )
                weight = (float(mb_lm_cnt) / float(step_lm_toks)) if len(mbs_dev) > 1 else 1.0
                scaled_loss = mb_loss * weight
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_sec = max(time.perf_counter() - t0, 1e-9)
        return dt_sec, step_real, step_alloc, step_bincap, step_u_flops

    for ep_idx, step_list in enumerate(epoch_step_lists):
        n_ep_steps = len(step_list)
        for s_idx, mbs_cpu in enumerate(step_list):
            dt_s, sr, sa, sb, suf = _run_one_opt_step(mbs_cpu, global_step)
            cum_train_sec += dt_s
            global_step += 1
            real_toks_seen += sr
            alloc_toks_seen += sa
            bin_cap_toks_seen += sb
            useful_flops_seen += suf

            if (
                iso_time_budget_sec is not None
                and iso_time_eval is None
                and cum_train_sec >= iso_time_budget_sec
            ):
                cur_v = evaluate_study_split(model, suite.val, device=device, amp_dtype=amp_dtype)
                if _val_selection_score(cur_v) < best_val_score_time:
                    best_val_score_time = _val_selection_score(cur_v)
                    best_state_time = {k: v.detach().clone() for k, v in model.state_dict().items()}
                live_snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}
                if best_state_time is not None:
                    model.load_state_dict(best_state_time)
                iso_time_eval = evaluate_study_split(
                    model, suite.test, device=device, amp_dtype=amp_dtype
                )
                model.load_state_dict(live_snapshot)
                model.train()
                iso_time_recorded_sec = cum_train_sec
                iso_time_recorded_epochs = float(ep_idx) + float(s_idx + 1) / float(max(n_ep_steps, 1))

        # End-of-epoch validation checkpoint tracking (strictly excluded from cum_train_sec)
        ep_val = evaluate_study_split(model, suite.val, device=device, amp_dtype=amp_dtype)
        ep_score = _val_selection_score(ep_val)
        if ep_score < best_val_score_ep:
            best_val_score_ep = ep_score
            best_state_ep = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if iso_time_eval is None and ep_score < best_val_score_time:
            best_val_score_time = ep_score
            best_state_time = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # Iso-Epoch evaluation at exact `epochs` completion (using best validation checkpoint across 1..epochs)
    iso_epoch_train_sec = cum_train_sec
    live_post_ep20 = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state_ep is not None:
        model.load_state_dict(best_state_ep)
    iso_epoch_val = evaluate_study_split(model, suite.val, device=device, amp_dtype=amp_dtype)
    iso_epoch_test = evaluate_study_split(model, suite.test, device=device, amp_dtype=amp_dtype)
    model.load_state_dict(live_post_ep20)
    model.train()

    if device.type == "cuda":
        peak_vram_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    else:
        peak_vram_mb = 0.0

    # If this arm is the budget reference (iso_time_budget_sec is None) or finished 20 epochs faster than budget:
    if iso_time_budget_sec is None:
        eff_budget = iso_epoch_train_sec
        iso_time_eval = iso_epoch_test
        iso_time_recorded_sec = iso_epoch_train_sec
        iso_time_recorded_epochs = float(epochs)
    else:
        eff_budget = iso_time_budget_sec
        if iso_time_eval is None:
            # Arm finished 20 epochs faster than `iso_time_budget_sec`: continue training up to budget!
            extra_ep = epochs
            while cum_train_sec < iso_time_budget_sec and extra_ep < epochs + 40:
                extra_steps = build_arm_epoch_steps(
                    suite.train,
                    arm,
                    pack_seq_len=pack_seq_len,
                    target_rows_per_step=target_rows_per_step,
                    max_padded_microbatch=max_padded_microbatch,
                    use_varlen_for_packed=use_varlen_pack,
                    seed=seed,
                    epoch=extra_ep,
                )
                n_ex = len(extra_steps)
                for s_idx, mbs_cpu in enumerate(extra_steps):
                    dt_s, _sr, _sa, _sb, _suf = _run_one_opt_step(mbs_cpu, global_step)
                    cum_train_sec += dt_s
                    global_step += 1
                    if cum_train_sec >= iso_time_budget_sec:
                        iso_time_recorded_epochs = float(extra_ep) + float(s_idx + 1) / float(max(n_ex, 1))
                        break
                else:
                    iso_time_recorded_epochs = float(extra_ep + 1)
                ex_v = evaluate_study_split(model, suite.val, device=device, amp_dtype=amp_dtype)
                if _val_selection_score(ex_v) < best_val_score_time:
                    best_val_score_time = _val_selection_score(ex_v)
                    best_state_time = {k: v.detach().clone() for k, v in model.state_dict().items()}
                extra_ep += 1
            if best_state_time is not None:
                model.load_state_dict(best_state_time)
            iso_time_eval = evaluate_study_split(model, suite.test, device=device, amp_dtype=amp_dtype)
            iso_time_recorded_sec = cum_train_sec

    pad_waste_pct = 100.0 * float(alloc_toks_seen - real_toks_seen) / float(max(alloc_toks_seen, 1))
    bin_waste_pct = 100.0 * float(bin_cap_toks_seen - real_toks_seen) / float(max(bin_cap_toks_seen, 1))
    tok_per_sec = float(real_toks_seen) / max(iso_epoch_train_sec, 1e-9)
    step_ms = 1000.0 * iso_epoch_train_sec / float(max(total_iso_epoch_steps, 1))
    u_tflops = (useful_flops_seen / max(iso_epoch_train_sec, 1e-9)) / 1e12
    mfu_pct = (
        round(100.0 * (useful_flops_seen / max(iso_epoch_train_sec, 1e-9)) / peak_flops_per_sec, 2)
        if peak_flops_per_sec is not None and peak_flops_per_sec > 0
        else None
    )

    assert iso_time_eval is not None
    return SeedArmRunResult(
        corpus=suite.corpus,
        arm=arm,
        seed=seed,
        epochs=epochs,
        real_tokens_seen=real_toks_seen,
        allocated_tokens_seen=alloc_toks_seen,
        bin_capacity_tokens_seen=bin_cap_toks_seen,
        optimizer_steps_iso_epoch=total_iso_epoch_steps,
        padding_waste_pct=round(pad_waste_pct, 2),
        obfd_bin_waste_pct=round(bin_waste_pct, 2),
        train_wall_sec=round(iso_epoch_train_sec, 4),
        real_tok_per_sec=round(tok_per_sec, 1),
        step_latency_ms=round(step_ms, 3),
        peak_vram_mb=round(peak_vram_mb, 2),
        useful_tflops_per_sec=round(u_tflops, 4),
        mfu_pct=mfu_pct,
        iso_epoch_val_nll=round(iso_epoch_val.lm_nll, 4),
        iso_epoch_test_nll=round(iso_epoch_test.lm_nll, 4),
        iso_epoch_test_seq_nll=round(iso_epoch_test.lm_seq_nll, 4),
        iso_epoch_test_ppl=round(iso_epoch_test.lm_ppl, 3),
        iso_epoch_test_seq_ppl=round(iso_epoch_test.lm_seq_ppl, 3),
        iso_epoch_test_acc=round(iso_epoch_test.next_token_acc, 4),
        iso_epoch_test_macro_f1=round(iso_epoch_test.step_macro_f1, 4),
        iso_epoch_test_binary_f1=round(iso_epoch_test.binary_corrupt_f1, 4),
        iso_epoch_short_nll=(
            round(iso_epoch_test.short_protocol_nll, 4)
            if iso_epoch_test.short_protocol_nll is not None
            else None
        ),
        iso_epoch_long_nll=(
            round(iso_epoch_test.long_protocol_nll, 4)
            if iso_epoch_test.long_protocol_nll is not None
            else None
        ),
        iso_time_budget_sec=round(eff_budget, 4),
        iso_time_actual_sec=round(iso_time_recorded_sec, 4),
        iso_time_epochs_completed=round(iso_time_recorded_epochs, 2),
        iso_time_test_nll=round(iso_time_eval.lm_nll, 4),
        iso_time_test_ppl=round(iso_time_eval.lm_ppl, 3),
        iso_time_test_acc=round(iso_time_eval.next_token_acc, 4),
        iso_time_test_macro_f1=round(iso_time_eval.step_macro_f1, 4),
    )


def aggregate_arm_runs(runs: Sequence[SeedArmRunResult]) -> dict[str, Any]:
    """Aggregate 3-seed `SeedArmRunResult` entries into `mean +- std` summary dictionaries."""
    if not runs:
        raise ValueError("runs must be non-empty")
    r0 = runs[0]
    short_vals = [r.iso_epoch_short_nll for r in runs if r.iso_epoch_short_nll is not None]
    long_vals = [r.iso_epoch_long_nll for r in runs if r.iso_epoch_long_nll is not None]
    mfu_vals = [r.mfu_pct for r in runs if r.mfu_pct is not None]

    return {
        "corpus": r0.corpus,
        "arm": r0.arm,
        "num_seeds": len(runs),
        "epochs": r0.epochs,
        "real_tokens_seen": r0.real_tokens_seen,
        "optimizer_steps_iso_epoch": r0.optimizer_steps_iso_epoch,
        # Systems efficiency
        "padding_waste_pct": _mean_std([r.padding_waste_pct for r in runs]),
        "obfd_bin_waste_pct": _mean_std([r.obfd_bin_waste_pct for r in runs]),
        "real_tok_per_sec": _mean_std([r.real_tok_per_sec for r in runs]),
        "step_latency_ms": _mean_std([r.step_latency_ms for r in runs]),
        "train_wall_sec": _mean_std([r.train_wall_sec for r in runs]),
        "peak_vram_mb": _mean_std([r.peak_vram_mb for r in runs]),
        "mfu_pct": _mean_std(mfu_vals) if mfu_vals else None,
        # Iso-Epoch quality
        "iso_epoch_val_nll": _mean_std([r.iso_epoch_val_nll for r in runs]),
        "iso_epoch_test_nll": _mean_std([r.iso_epoch_test_nll for r in runs]),
        "iso_epoch_test_seq_nll": _mean_std([r.iso_epoch_test_seq_nll for r in runs]),
        "iso_epoch_test_ppl": _mean_std([r.iso_epoch_test_ppl for r in runs]),
        "iso_epoch_test_seq_ppl": _mean_std([r.iso_epoch_test_seq_ppl for r in runs]),
        "iso_epoch_test_acc": _mean_std([r.iso_epoch_test_acc for r in runs]),
        "iso_epoch_test_macro_f1": _mean_std([r.iso_epoch_test_macro_f1 for r in runs]),
        "iso_epoch_test_binary_f1": _mean_std([r.iso_epoch_test_binary_f1 for r in runs]),
        "iso_epoch_short_nll": _mean_std(short_vals) if short_vals else None,
        "iso_epoch_long_nll": _mean_std(long_vals) if long_vals else None,
        # Iso-Time quality (matched GPU wall-clock budget)
        "iso_time_budget_sec": _mean_std([r.iso_time_budget_sec for r in runs]),
        "iso_time_epochs_completed": _mean_std([r.iso_time_epochs_completed for r in runs]),
        "iso_time_test_nll": _mean_std([r.iso_time_test_nll for r in runs]),
        "iso_time_test_ppl": _mean_std([r.iso_time_test_ppl for r in runs]),
        "iso_time_test_acc": _mean_std([r.iso_time_test_acc for r in runs]),
        "iso_time_test_macro_f1": _mean_std([r.iso_time_test_macro_f1 for r in runs]),
        "per_seed": [asdict(r) for r in runs],
    }


def run_corpus_packing_study(
    suite: CorpusSplitSuite,
    *,
    seeds: Sequence[int] = (0, 1, 2),
    arms: Sequence[str] = STUDY_ARMS,
    epochs: int = 20,
    pack_seq_len: int = 1024,
    lr: float = 1e-3,
    d_model: int = 256,
    n_heads: int = 4,
    n_layers: int = 4,
    d_ff: int = 1024,
    target_rows_per_step: int = 4,
    max_padded_microbatch: int = 8,
    device: str | torch.device | None = None,
    peak_tflops_override: float | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the packing/padding `arms` across `seeds` on one `CorpusSplitSuite`.

    The iso-time budget comes from `protocol_pack_seq_norm` when it is in `arms` (else the last arm);
    the study CLI always includes it so every arm set shares the published table's time budget.
    """
    verify_zero_split_overlap(suite)
    dev = default_device(device)
    amp_dtype, needs_scaler, use_varlen_pack, prec_tag = select_amp_and_varlen_support(dev)
    gpu_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    peak_flops, peak_desc = detect_gpu_peak_flops(
        gpu_name if dev.type == "cuda" else None,
        precision=prec_tag,
        override_tflops=peak_tflops_override,
    )

    runs_by_arm: dict[str, list[SeedArmRunResult]] = {a: [] for a in arms}
    ref_arm = "protocol_pack_seq_norm" if "protocol_pack_seq_norm" in arms else arms[-1]
    ordered_execution = [ref_arm] + [a for a in arms if a != ref_arm]

    for seed in seeds:
        # Build identical initial weights per (corpus, seed) across all 6 arms
        torch.manual_seed(10_000 + seed)
        base_model = DualHeadProtocolTransformer(
            vocab_size=STUDY_VOCAB_SIZE,
            max_seq_len=pack_seq_len,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
        )
        init_state = copy.deepcopy(base_model.state_dict())
        del base_model

        seed_budget_sec: float | None = None
        for arm in ordered_execution:
            res = train_single_arm_seed(
                suite,
                arm,
                init_state=init_state,
                seed=seed,
                epochs=epochs,
                pack_seq_len=pack_seq_len,
                lr=lr,
                d_model=d_model,
                n_heads=n_heads,
                n_layers=n_layers,
                d_ff=d_ff,
                target_rows_per_step=target_rows_per_step,
                max_padded_microbatch=max_padded_microbatch,
                iso_time_budget_sec=seed_budget_sec,
                device=dev,
                amp_dtype=amp_dtype,
                needs_scaler=needs_scaler,
                use_varlen_pack=use_varlen_pack,
                peak_flops_per_sec=peak_flops,
            )
            if arm == ref_arm:
                seed_budget_sec = res.train_wall_sec
            runs_by_arm[arm].append(res)
            if verbose:
                print(
                    f"    [{suite.corpus} | seed={seed} | {arm:24s}] "
                    f"waste={res.padding_waste_pct:5.1f}% tok/s={res.real_tok_per_sec:9,.1f} "
                    f"isoEp(PPL={res.iso_epoch_test_ppl:6.2f}, acc={res.iso_epoch_test_acc*100:5.1f}%, "
                    f"F1={res.iso_epoch_test_macro_f1:.3f}) "
                    f"isoTime@{res.iso_time_budget_sec:.2f}s(ep={res.iso_time_epochs_completed:4.1f}, "
                    f"PPL={res.iso_time_test_ppl:6.2f}, F1={res.iso_time_test_macro_f1:.3f})",
                    flush=True,
                )

    arm_summaries = [aggregate_arm_runs(runs_by_arm[a]) for a in arms]
    # Add speedup vs naive_global_pad when present
    base_tps = next(
        (row["real_tok_per_sec"]["mean"] for row in arm_summaries if row["arm"] == "naive_global_pad"),
        arm_summaries[0]["real_tok_per_sec"]["mean"],
    )
    for row in arm_summaries:
        row["speedup_vs_global_pad"] = round(row["real_tok_per_sec"]["mean"] / max(base_tps, 1e-9), 2)

    return {
        "corpus": suite.corpus,
        "source": suite.source,
        "num_unique_docs": suite.num_unique_docs,
        "split_doc_counts": {
            "train": suite.split_doc_counts[0],
            "val": suite.split_doc_counts[1],
            "test": suite.split_doc_counts[2],
        },
        "sequence_counts": {
            "train": len(suite.train),
            "val": len(suite.val),
            "test": len(suite.test),
        },
        "raw_doc_token_stats": {
            "min": suite.raw_doc_min_tokens,
            "median": suite.raw_doc_median_tokens,
            "p95": suite.raw_doc_p95_tokens,
            "max": suite.raw_doc_max_tokens,
            "max_to_median_skew": suite.length_skew_max_over_median,
        },
        "zero_train_val_test_overlap": True,
        "precision": prec_tag,
        "packed_varlen_kernel_used": use_varlen_pack,
        "peak_flops_desc": peak_desc,
        "arms": arm_summaries,
    }


def format_packing_study_markdown(report: dict[str, Any]) -> str:
    """Render full Markdown report for `protocol_packing_vs_padding_gpu.md`."""
    m = report["machine"]
    cfg = report["study_config"]
    lines: list[str] = [
        "# All-Protocols Naive Padding vs Protocol-Boundary Sequence Packing — GPU Training Study\n",
        f"- **Hardware**: `{m.get('gpu_name', 'CPU')}` (CC `{m.get('gpu_compute_capability', 'N/A')}`, "
        f"`{m.get('gpu_vram_mb', 0)} MB` VRAM), `{m.get('cpu_model', 'CPU')}`, "
        f"Python `{m.get('python_version')}`, PyTorch `{m.get('torch_version')}`, CUDA `{m.get('cuda_version')}`",
        f"- **Model & Split Protocol**: `{cfg['n_layers']}`-layer `d_model={cfg['d_model']}` (`n_heads={cfg['n_heads']}`, "
        f"`d_ff={cfg['d_ff']}`, `vocab_size={cfg['vocab_size']}`, `pack_seq_len={cfg['pack_seq_len']}`) causal "
        "`DualHeadProtocolTransformer` (weight-tied next-token LM + 8-class step-corruption auxiliary head), "
        f"`{cfg['epochs']}` epochs x `{len(cfg['seeds'])}` seeds (`{cfg['seeds']}`), canonical-body deduplicated "
        "`70/15/15` protocol-disjoint `train/val/test` splits (`zero_train_val_test_overlap = True`).\n",
    ]

    # Macro summary across all 7 suites
    if "cross_corpus_macro_summary" in report:
        lines.append("## Cross-Corpus Macro Summary Across All 7 Protocol Suites (`mean` of 7 suite means)\n")
        lines.append(
            "| Batching / Packing Arm | Pad Waste % | Real `tok/s` | Speedup | Iso-Epoch Test PPL | "
            "Iso-Epoch Top-1 Acc | Iso-Epoch Step F1 | Iso-Time Test PPL | Iso-Time Step F1 |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in report["cross_corpus_macro_summary"]:
            lines.append(
                f"| `{row['arm']}` | {row['mean_padding_waste_pct']:.1f}% | {row['mean_real_tok_per_sec']:,.1f} | "
                f"{row['mean_speedup_vs_global_pad']:.2f}x | {row['mean_iso_epoch_test_ppl']:.2f} | "
                f"{row['mean_iso_epoch_test_acc'] * 100:.1f}% | {row['mean_iso_epoch_test_macro_f1']:.3f} | "
                f"{row['mean_iso_time_test_ppl']:.2f} | {row['mean_iso_time_test_macro_f1']:.3f} |"
            )
        lines.append("")

    for c_rep in report["corpora"]:
        cname = c_rep["corpus"]
        st = c_rep["raw_doc_token_stats"]
        sp = c_rep["split_doc_counts"]
        lines.append(
            f"## Suite: `{cname}` (`{c_rep['num_unique_docs']}` unique docs -> "
            f"`{sp['train']}/{sp['val']}/{sp['test']}` train/val/test; "
            f"tokens min/med/p95/max `{st['min']}/{st['median']:.0f}/{st['p95']}/{st['max']}`, skew `{st['max_to_median_skew']:.2f}x`)\n"
        )
        lines.append(
            "| Arm | Pad Waste % (`bin%`) | Real `tok/s` | Step (ms) | Peak VRAM (MB) | MFU % | "
            "Iso-Epoch Test PPL | Next-Tok Acc | Step Macro-F1 | Iso-Time Ep | Iso-Time PPL | Iso-Time F1 |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for a in c_rep["arms"]:
            mfu_s = f"{a['mfu_pct']['mean']:.2f}%" if a["mfu_pct"] is not None else "N/A"
            lines.append(
                f"| `{a['arm']}` | {a['padding_waste_pct']['mean']:.1f}% ({a['obfd_bin_waste_pct']['mean']:.1f}%) | "
                f"{a['real_tok_per_sec']['mean']:,.1f} +- {a['real_tok_per_sec']['std']:,.1f} | "
                f"{a['step_latency_ms']['mean']:.2f} | {a['peak_vram_mb']['mean']:.1f} | {mfu_s} | "
                f"{a['iso_epoch_test_ppl']['mean']:.2f} +- {a['iso_epoch_test_ppl']['std']:.2f} | "
                f"{a['iso_epoch_test_acc']['mean'] * 100:.1f}% +- {a['iso_epoch_test_acc']['std'] * 100:.1f}% | "
                f"{a['iso_epoch_test_macro_f1']['mean']:.3f} +- {a['iso_epoch_test_macro_f1']['std']:.3f} | "
                f"{a['iso_time_epochs_completed']['mean']:.1f} | "
                f"{a['iso_time_test_ppl']['mean']:.2f} +- {a['iso_time_test_ppl']['std']:.2f} | "
                f"{a['iso_time_test_macro_f1']['mean']:.3f} +- {a['iso_time_test_macro_f1']['std']:.3f} |"
            )
        lines.append("")

        if cname == "all_open_protocols_mix":
            lines.append(
                f"### Short (`<= {SHORT_PROTOCOL_MAX_TOKENS}` tok) vs Long (`> {SHORT_PROTOCOL_MAX_TOKENS}` tok) "
                "Stratified Test NLL on `all_open_protocols_mix`\n"
            )
            lines.append(
                "| Arm | Token-Weighted Test NLL | Per-Protocol Seq NLL | Short-Protocol Test NLL | Long-Protocol Test NLL |"
            )
            lines.append("|---|---:|---:|---:|---:|")
            for a in c_rep["arms"]:
                sh = a["iso_epoch_short_nll"]
                lg = a["iso_epoch_long_nll"]
                sh_s = f"{sh['mean']:.4f} +- {sh['std']:.4f}" if sh else "N/A"
                lg_s = f"{lg['mean']:.4f} +- {lg['std']:.4f}" if lg else "N/A"
                lines.append(
                    f"| `{a['arm']}` | {a['iso_epoch_test_nll']['mean']:.4f} +- {a['iso_epoch_test_nll']['std']:.4f} | "
                    f"{a['iso_epoch_test_seq_nll']['mean']:.4f} +- {a['iso_epoch_test_seq_nll']['std']:.4f} | "
                    f"{sh_s} | {lg_s} |"
                )
            lines.append("")

    return "\n".join(lines)


def build_cross_corpus_macro_summary(corpora_reports: Sequence[dict[str, Any]], arms: Sequence[str] = STUDY_ARMS) -> list[dict[str, Any]]:
    """Compute cross-suite macro averages for each arm across all evaluated protocol suites."""
    out: list[dict[str, Any]] = []
    for arm in arms:
        rows = [
            ar
            for c_rep in corpora_reports
            for ar in c_rep["arms"]
            if ar["arm"] == arm
        ]
        if not rows:
            continue
        out.append(
            {
                "arm": arm,
                "num_corpora": len(rows),
                "mean_padding_waste_pct": round(statistics.mean(r["padding_waste_pct"]["mean"] for r in rows), 2),
                "mean_obfd_bin_waste_pct": round(statistics.mean(r["obfd_bin_waste_pct"]["mean"] for r in rows), 2),
                "mean_real_tok_per_sec": round(statistics.mean(r["real_tok_per_sec"]["mean"] for r in rows), 1),
                "mean_speedup_vs_global_pad": round(statistics.mean(r["speedup_vs_global_pad"] for r in rows), 2),
                "mean_iso_epoch_test_nll": round(statistics.mean(r["iso_epoch_test_nll"]["mean"] for r in rows), 4),
                "mean_iso_epoch_test_seq_nll": round(statistics.mean(r["iso_epoch_test_seq_nll"]["mean"] for r in rows), 4),
                "mean_iso_epoch_test_ppl": round(statistics.mean(r["iso_epoch_test_ppl"]["mean"] for r in rows), 2),
                "mean_iso_epoch_test_acc": round(statistics.mean(r["iso_epoch_test_acc"]["mean"] for r in rows), 4),
                "mean_iso_epoch_test_macro_f1": round(statistics.mean(r["iso_epoch_test_macro_f1"]["mean"] for r in rows), 4),
                "mean_iso_time_epochs_completed": round(statistics.mean(r["iso_time_epochs_completed"]["mean"] for r in rows), 2),
                "mean_iso_time_test_ppl": round(statistics.mean(r["iso_time_test_ppl"]["mean"] for r in rows), 2),
                "mean_iso_time_test_acc": round(statistics.mean(r["iso_time_test_acc"]["mean"] for r in rows), 4),
                "mean_iso_time_test_macro_f1": round(statistics.mean(r["iso_time_test_macro_f1"]["mean"] for r in rows), 4),
            }
        )
    return out
