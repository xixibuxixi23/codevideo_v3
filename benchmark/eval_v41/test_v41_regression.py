#!/usr/bin/env python3
"""Targeted regression test suite verifying all 8 CodeVideo-Eval v4.1 P0 fixes."""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

V351 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(V351))

from eval_v41.judges import CRAFT_VISUAL_CLAUSE, _extract_event_indices, _fit_letterbox
from eval_v41.media_utils import ciede2000_rgb
from eval_v41.schema import CheckResult, aggregate_model_summaries, compute_task_summary, pack_check
from eval_v41.verifiers_ghj import _turn_mp4, verify_g3_code_surgery


def test_event_extraction_and_letterbox():
    task = {
        "instruction_en": "Render a storm with a bright forked lightning bolt at frame 43 (1.79s) and thunder at 2.43s.",
        "requirements": [{"cid": "R1", "text": "Lightning appears around 1.79s (frame 43)"}],
    }
    idxs = _extract_event_indices(task, fps=24.0, total_frames=120)
    assert 43 in idxs, f"Expected frame 43 in {idxs}"
    assert 58 in idxs, f"Expected frame 58 (2.43s) in {idxs}"
    portrait = np.zeros((1280, 720, 3), dtype=np.uint8)
    portrait[:, :] = [200, 100, 50]
    lb = _fit_letterbox(portrait, 420, 236)
    assert lb.size == (420, 236)
    arr = np.array(lb)
    # Leftmost pixels must be letterbox border, center must be portrait color!
    assert tuple(arr[118, 5]) == (14, 14, 18)
    assert tuple(arr[118, 210]) == (200, 100, 50)
    print("[PASS] event_extraction + portrait_letterbox")


def test_scoring_semantics_and_macro_average():
    # Verify CRAFT_VISUAL_INTEGRITY (aux) does NOT block Strict Resolved, while CRAFT_NOT_FROZEN (guard) DOES!
    checks = {
        "R1": pack_check({"cid": "R1", "clause_role": "user_goal", "is_core": True}, "P", "t", 1.0),
        "CRAFT_NOT_FROZEN": pack_check({"cid": "CRAFT_NOT_FROZEN", "clause_role": "preservation_guard", "is_core": True}, "P", "t", 1.0, req_group="CRAFT"),
        "CRAFT_VISUAL_INTEGRITY": pack_check(CRAFT_VISUAL_CLAUSE, "V", "dual_v", "U", req_group="CRAFT_AUX"),
    }
    s = compute_task_summary(True, checks)
    assert s["resolved_lo"] == 1 and s["resolved_hi"] == 1, f"Aux U should not block Strict Resolved: {s}"
    assert s["cvs_lo"] == 100.0 and s["aux_lo"] == 0.0 and s["aux_hi"] == 1.0

    # Now fail CRAFT_NOT_FROZEN -> MUST block Strict Resolved!
    checks["CRAFT_NOT_FROZEN"].z = 0.0
    s2 = compute_task_summary(True, checks)
    assert s2["resolved_lo"] == 0 and s2["resolved_hi"] == 0, f"Frozen MUST block Strict Resolved: {s2}"

    # Verify true equal-group macro-average vs unequal micro-average
    entries = [
        {"task_id": "A01", "group": "A", "summary": {"delivered": 1, "resolved_lo": 1, "resolved_hi": 1, "cvs_lo": 100.0, "cvs_hi": 100.0, "cvs_lo_w11": 100.0, "cvs_hi_w11": 100.0, "cvs_lo_w31": 100.0, "cvs_hi_w31": 100.0, "A_lo": 1.0, "P_lo": 1.0, "u_rate": 0.0}},
        {"task_id": "A02", "group": "A", "summary": {"delivered": 1, "resolved_lo": 1, "resolved_hi": 1, "cvs_lo": 100.0, "cvs_hi": 100.0, "cvs_lo_w11": 100.0, "cvs_hi_w11": 100.0, "cvs_lo_w31": 100.0, "cvs_hi_w31": 100.0, "A_lo": 1.0, "P_lo": 1.0, "u_rate": 0.0}},
        {"task_id": "A03", "group": "A", "summary": {"delivered": 1, "resolved_lo": 1, "resolved_hi": 1, "cvs_lo": 100.0, "cvs_hi": 100.0, "cvs_lo_w11": 100.0, "cvs_hi_w11": 100.0, "cvs_lo_w31": 100.0, "cvs_hi_w31": 100.0, "A_lo": 1.0, "P_lo": 1.0, "u_rate": 0.0}},
        {"task_id": "B01", "group": "B", "summary": {"delivered": 1, "resolved_lo": 0, "resolved_hi": 0, "cvs_lo": 0.0, "cvs_hi": 0.0, "cvs_lo_w11": 0.0, "cvs_hi_w11": 0.0, "cvs_lo_w31": 0.0, "cvs_hi_w31": 0.0, "A_lo": 0.0, "P_lo": 0.0, "u_rate": 0.0}},
    ]
    agg = aggregate_model_summaries(entries)
    assert agg["resolved_lo_pct"] == 75.0 and agg["macro_resolved_lo_pct"] == 50.0, f"Bad macro avg: {agg}"
    print("[PASS] scoring_semantics + equal_group_macro_average")


def test_strict_turn_isolation_and_g18_snell():
    with tempfile.TemporaryDirectory() as td:
        rdir = Path(td)
        out = rdir / "output.mp4"
        out.write_bytes(b"\x00" * 4096)
        ctx = {"task": {"id": "G08", "num_turns": 3}, "run_dir": rdir, "mp4": out, "is_control_video": False}
        assert _turn_mp4(ctx, 1) is None, "Missing turn1.mp4 MUST return None!"
        assert _turn_mp4(ctx, 3) == out, "Final turn may resolve to output.mp4"

        # G18 exact starter JSON schema check (snell_lateral_shift_y_m = 0.076752)
        (rdir / "beam_trace.json").write_text(json.dumps({
            "mirror2_angle_deg": 60.0,
            "glass_ior": 1.52,
            "slab_rot_deg": 28.0,
            "slab_thickness_x": 0.42,
            "snell_lateral_shift_y_m": 0.076752,
        }))
        ctx18 = {"task": {"id": "G18", "num_turns": 3}, "run_dir": rdir, "mp4": out, "v3_root": V351}
        res = verify_g3_code_surgery(ctx18, {"cid": "T3.G1", "turn_id": 3, "clause_role": "user_goal", "is_core": True, "evidence_tier": "L1_Directly_Verifiable"})
        assert res.z == 1.0, f"G18 exact Snell should pass: {res}"
    print("[PASS] strict_turn_isolation + G18_exact_snell")


def test_ciede2000():
    a = np.full((32, 32, 3), [120, 140, 160], dtype=np.uint8)
    b = np.full((32, 32, 3), [120, 140, 160], dtype=np.uint8)
    c = np.full((32, 32, 3), [220, 40, 40], dtype=np.uint8)
    assert ciede2000_rgb(a, b) < 1e-6
    assert ciede2000_rgb(a, c) > 30.0
    print("[PASS] ciede2000_rgb")


if __name__ == "__main__":
    test_event_extraction_and_letterbox()
    test_scoring_semantics_and_macro_average()
    test_strict_turn_isolation_and_g18_snell()
    test_ciede2000()
    print("ALL EVAL_V4.1 REGRESSION TESTS PASSED!")
