"""Unified CodeVideo-Eval v4 Explicit Verifier Registry (100% coverage audit across all 162 tasks)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from .verifiers_ab import build_verifiers_ab
from .verifiers_cd import build_verifiers_cd
from .verifiers_ef import build_verifiers_ef
from .verifiers_ghj import build_verifiers_ghj

VerifierFn = Callable[[dict[str, Any], dict[str, Any]], Any]


def build_full_registry() -> dict[tuple[str, str], VerifierFn]:
    reg: dict[tuple[str, str], VerifierFn] = {}
    for sub in (build_verifiers_ab(), build_verifiers_cd(), build_verifiers_ef(), build_verifiers_ghj()):
        for k, fn in sub.items():
            if k in reg:
                raise ValueError(f"Duplicate verifier registration for {k}")
            reg[k] = fn
    return reg


# Calibrated clause-role overrides from Dev 27 Null Control Calibration + 162-task audit (METRICS_V4_PROPOSAL §2.1):
# These 9 clauses express preservation/non-corruption guards that were mis-tagged as 'user_goal' in blueprint/tasks_162.jsonl,
# which caused unmodified/frozen null controls to leak non-zero A scores.
ROLE_OVERRIDES_V4: dict[tuple[str, str], str] = {
    ("B03", "R3"): "preservation_guard",
    ("B04", "R3"): "preservation_guard",
    ("B06", "R1"): "preservation_guard",
    ("B13", "R3"): "preservation_guard",
    ("D07", "R3"): "preservation_guard",
    ("D13", "R2"): "preservation_guard",
    ("D15", "R3"): "preservation_guard",
    ("D16", "R3"): "preservation_guard",
    ("E08", "R2"): "preservation_guard",
}

# Clauses migrated from L2_Audio_Judge -> deterministic P-channel per §8.3 Judge Defect Stress Test
# (Qwen2.5-Omni-7B exhibited 100% false-positive rate on clean audio clipping/negation checks):
MIGRATED_V_TO_P_V4: set[tuple[str, str]] = {
    ("F10", "R4"),  # Clean 48 kHz stereo acoustics without clipping -> deterministic DSP check
    ("H16", "R4"),  # Strictly zero voiceover speech + clean room ambience -> faster-whisper + DSP
    ("H17", "R5"),  # Strictly zero voiceover/speech + clean arc -> faster-whisper + DSP
}


# DAG parent dependency gating overrides from Dev 27 Calibration (§3.4):
# D02 R1/R2 visual removal claims are strictly gated on R4 (P-channel >=80% blue-block pixel drop),
# preventing turntable self-occlusion in unmodified null_copy_source from fooling VLMs.
DAG_PARENTS_V4: dict[tuple[str, str], list[str]] = {
    ("D02", "R1"): ["R4"],
    ("D02", "R2"): ["R4"],
}


def load_tasks_162(v3_root: Path) -> dict[str, dict[str, Any]]:
    p = v3_root / "blueprint/tasks_162.jsonl"
    out = {}
    for ln in p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            t = json.loads(ln)
            tid = t["id"]
            for r in t.get("requirements") or []:
                k = (tid, r["cid"])
                if k in ROLE_OVERRIDES_V4:
                    r["original_clause_role"] = r.get("clause_role")
                    r["clause_role"] = ROLE_OVERRIDES_V4[k]
                if k in MIGRATED_V_TO_P_V4:
                    r["migrated_from_tier"] = r.get("evidence_tier")
                    r["evidence_tier"] = "L1_Directly_Verifiable"
                if k in DAG_PARENTS_V4:
                    r["parents"] = list(dict.fromkeys(list(r.get("parents") or []) + DAG_PARENTS_V4[k]))
            out[tid] = t
    return out


def audit_registry_coverage(tasks: dict[str, dict[str, Any]], reg: dict[tuple[str, str], VerifierFn]) -> dict[str, Any]:
    """Assert every L1_Directly_Verifiable & L1_Proxy clause across all 162 tasks has an explicit verifier."""
    covered, missing, extra = [], [], []
    expected_keys = set()
    for tid, t in sorted(tasks.items()):
        for r in t["requirements"]:
            if r["evidence_tier"] in ("L1_Directly_Verifiable", "L1_Proxy"):
                k = (tid, r["cid"])
                expected_keys.add(k)
                if k in reg:
                    covered.append(k)
                else:
                    missing.append((tid, r["cid"], r["evidence_tier"], r["text"][:80]))
    for k in sorted(reg):
        if k not in expected_keys:
            extra.append(k)
    return {
        "total_l1_clauses": len(expected_keys),
        "covered": len(covered),
        "missing_count": len(missing),
        "missing": missing,
        "extra_count": len(extra),
        "extra": extra,
    }
