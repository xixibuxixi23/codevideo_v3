#!/usr/bin/env python3
"""Unit tests for CodeVideo-Eval v4 core math (CVS, DAG gating, craft checks, strict consensus, registry)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

V3_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(V3_ROOT))

from eval_v41.craft_checks import evaluate_universal_craft_checks
from eval_v41.judges import has_evidence_citation, strict_dual_consensus
from eval_v41.registry import audit_registry_coverage, build_full_registry, load_tasks_162
from eval_v41.schema import (
    CheckResult,
    aggregate_model_summaries,
    compute_task_summary,
    paired_diff_summaries,
    ramp_higher_better,
    ramp_lower_better,
)


def main() -> int:
    # 1. Registry 100% coverage audit
    tasks = load_tasks_162(V3_ROOT)
    reg = build_full_registry()
    cov = audit_registry_coverage(tasks, reg)
    assert cov["missing_count"] == 0 and cov["extra_count"] == 0, f"Coverage failed: {cov}"
    print(f"[PASS] Registry 100% coverage: {cov['covered']}/{cov['total_l1_clauses']} L1/Proxy clauses")

    # 2. R1..R5 CVS math invariants
    # R1: Gate-0 fails -> CVS=0, Delivered=0, Resolved=0
    c_all1 = {
        "R1": CheckResult("R1", "goal", "core", "P", "R1", 1.0, "L1", "t"),
        "R2": CheckResult("R2", "guard", "core", "P", "R2", 1.0, "L1", "t"),
        "C1": CheckResult("C1", "guard", "core", "P", "CRAFT", 1.0, "L1", "t"),
    }
    s_g0 = compute_task_summary(False, c_all1)
    assert s_g0["cvs_lo"] == 0.0 and s_g0["delivered"] == 0 and s_g0["resolved_lo"] == 0
    print("[PASS] R1: Gate-0 failure zeroes CVS and Delivered/Resolved")

    # R2: No-op (goals fail, guards pass) -> A=0, CVS=0 (fixes G09/G13 70-80pt bug!)
    c_noop = {
        "R1": CheckResult("R1", "goal", "core", "P", "R1", 0.0, "L1", "t"),
        "R2": CheckResult("R2", "guard", "core", "P", "R2", 1.0, "L1", "t"),
        "C1": CheckResult("C1", "guard", "core", "P", "CRAFT", 1.0, "L1", "t"),
    }
    s_noop = compute_task_summary(True, c_noop)
    assert s_noop["cvs_lo"] == 0.0 and s_noop["A_lo"] == 0.0 and s_noop["P_lo"] == 1.0 and s_noop["resolved_lo"] == 0
    print("[PASS] R2: No-op yields CVS=0.0 even when all guards pass")

    # R3: Reference passes everything -> CVS=100, Resolved=1
    s_ref = compute_task_summary(True, c_all1)
    assert s_ref["cvs_lo"] == 100.0 and s_ref["resolved_lo"] == 1
    print("[PASS] R3: Reference passes all -> CVS=100.0, Resolved=1")

    # R4: Goal passes but guard fails -> CVS penalized & Resolved=0
    c_broken_guard = {
        "R1": CheckResult("R1", "goal", "core", "P", "R1", 1.0, "L1", "t"),
        "R2": CheckResult("R2", "guard", "core", "P", "R2", 0.0, "L1", "t"),
        "C1": CheckResult("C1", "guard", "core", "P", "CRAFT", 1.0, "L1", "t"),
    }
    s_bg = compute_task_summary(True, c_broken_guard)
    assert abs(s_bg["cvs_lo"] - 50.0) < 0.01 and s_bg["resolved_lo"] == 0
    print("[PASS] R4: Guard violation halves CVS (50.0) and prevents Resolved")

    # R5: Monotone ramp
    z0 = ramp_lower_better(10.0, 10.0, 2.0)
    z_mid = ramp_lower_better(6.0, 10.0, 2.0)
    z1 = ramp_lower_better(2.0, 10.0, 2.0)
    assert z0 == 0.0 and abs(z_mid - 0.5) < 1e-6 and z1 == 1.0
    assert ramp_higher_better(20.0, 20.0, 40.0) == 0.0 and ramp_higher_better(30.0, 20.0, 40.0) == 0.5
    print("[PASS] R5: Tolerance ramp monotonic in [0, 1]")

    # Budget-splitting anti-inflation invariant: splitting one goal into 4 sub-checks keeps same weight vs unsplit goal
    c_split = {
        "G1a": CheckResult("G1a", "goal", "core", "P", "G1", 1.0, "L1", "t"),
        "G1b": CheckResult("G1b", "goal", "core", "P", "G1", 1.0, "L1", "t"),
        "G1c": CheckResult("G1c", "goal", "core", "P", "G1", 1.0, "L1", "t"),
        "G1d": CheckResult("G1d", "goal", "core", "P", "G1", 1.0, "L1", "t"),
        "G2": CheckResult("G2", "goal", "core", "P", "G2", 0.0, "L1", "t"),
        "C1": CheckResult("C1", "guard", "core", "P", "CRAFT", 1.0, "L1", "t"),
    }
    s_sp = compute_task_summary(True, c_split)
    assert abs(s_sp["A_lo"] - 0.5) < 1e-6, f"Budget split failed: {s_sp}"
    print("[PASS] Requirement budget splitting prevents clause-count inflation")

    # DAG dependency gating
    c_dag = {
        "R1": CheckResult("R1", "goal", "core", "P", "R1", 0.0, "L1", "t"),
        "R2": CheckResult("R2", "goal", "core", "P", "R2", 1.0, "L1", "t", parents=["R1"]),
        "C1": CheckResult("C1", "guard", "core", "P", "CRAFT", 1.0, "L1", "t"),
    }
    s_dag = compute_task_summary(True, c_dag)
    assert s_dag["cvs_lo"] == 0.0 and c_dag["R2"].z_gated == 0.0
    print("[PASS] DAG dependency gating zeroes child when parent fails")

    # Strict dual-judge consensus + citation enforcement
    assert has_evidence_citation("Visible at f=12 and f=48")
    assert not has_evidence_citation("Looks good")
    assert strict_dual_consensus("PASS", "ok at f=10", "PASS", "ok at 2.0s")[0] == 1.0
    assert strict_dual_consensus("PASS", "looks fine", "PASS", "ok at 2.0s")[0] == "U"  # missing citation -> U!
    assert strict_dual_consensus("PASS", "ok f=1", "FAIL", "bad f=1")[0] == "U"
    assert strict_dual_consensus("FAIL", "bad f=1", "FAIL", "bad f=2")[0] == 0.0
    print("[PASS] Strict dual-family consensus & mandatory citation enforcement")

    # Synthetic craft checks: black vs frozen vs flicker vs active smooth + clean hard cut
    task_silent = {"id": "A01", "output_spec": {"has_audio": False}}
    h, w = 120, 160
    # Black frames -> CRAFT_NOT_FROZEN == 0
    blk = [np.zeros((h, w, 3), dtype=np.uint8) for _ in range(20)]
    ck_blk = evaluate_universal_craft_checks(task_silent, Path("/dev/null"), blk, 24.0)
    assert ck_blk["CRAFT_NOT_FROZEN"].z == 0.0
    # Moving bright box -> passes both NOT_FROZEN and NO_SEVERE_FLICKER
    smooth = []
    for i in range(24):
        im = np.full((h, w, 3), 40, dtype=np.uint8)
        im[30:70, 10 + i * 4: 40 + i * 4] = (220, 180, 60)
        smooth.append(im)
    ck_sm = evaluate_universal_craft_checks(task_silent, Path("/dev/null"), smooth, 24.0)
    assert ck_sm["CRAFT_NOT_FROZEN"].z == 1.0 and ck_sm["CRAFT_NO_SEVERE_FLICKER"].z == 1.0
    # Inject single-frame white flash spike -> NO_SEVERE_FLICKER == 0!
    flick = [im.copy() for im in smooth]
    flick[10] = np.full((h, w, 3), 255, dtype=np.uint8)
    ck_fl = evaluate_universal_craft_checks(task_silent, Path("/dev/null"), flick, 24.0)
    assert ck_fl["CRAFT_NO_SEVERE_FLICKER"].z == 0.0
    # Legitimate hard cut (frames 0..11 dark-blue scene, frames 12..23 bright-warm scene) -> NO_SEVERE_FLICKER == 1!
    cut = [np.full((h, w, 3), (30, 50, 180), dtype=np.uint8) for _ in range(12)] + [np.full((h, w, 3), (220, 180, 40), dtype=np.uint8) for _ in range(12)]
    for i in range(24):
        cut[i][10:30, 5 + i * 3: 25 + i * 3] = 255 - cut[i][10:30, 5 + i * 3: 25 + i * 3]
    ck_cut = evaluate_universal_craft_checks(task_silent, Path("/dev/null"), cut, 24.0)
    assert ck_cut["CRAFT_NO_SEVERE_FLICKER"].z == 1.0
    print("[PASS] Universal Craft Checks (black, smooth, isolated flash spike, legitimate hard cut)")

    print("\n=== ALL EVAL-V4 UNIT TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
