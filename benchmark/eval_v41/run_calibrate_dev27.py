#!/usr/bin/env python3
"""CodeVideo-Eval v4 Step 1: Dev 27 Null & Positive Control Calibration (METRICS_V4_PROPOSAL §2.1, §8.1)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

V3_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(V3_ROOT))

from eval_v41.controls import build_null_control, locate_positive_control
from eval_v41.engine import evaluate_task_phase_a_deterministic, run_batched_gpu_judges_v4
from eval_v41.media_utils import atomic_write_json
from eval_v41.registry import audit_registry_coverage, build_full_registry, load_tasks_162


def main() -> int:
    ap = argparse.ArgumentParser(description="CodeVideo-Eval v4 Dev-27 Null & Positive Control Calibration")
    ap.add_argument("--v3-root", type=Path, default=V3_ROOT)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--tasks", default="dev", help="'dev' (27 tasks) or comma-separated TIDs")
    ap.add_argument("--with-judges", action="store_true", help="Run Dual-Family Vision + Native Audio judges on GPU")
    ap.add_argument("--vision-judges", default="Qwen/Qwen3-VL-32B-Instruct,zai-org/GLM-4.6V-Flash")
    ap.add_argument("--audio-judge", default="Qwen/Qwen2.5-Omni-7B")
    args = ap.parse_args()

    v3_root = args.v3_root.resolve()
    out_dir = (args.out_dir or (v3_root / "eval_v4_results" / "calibration_dev27")).resolve()
    ctrl_dir = out_dir / "controls"
    cache_dir = v3_root / "eval_v4_results" / "judge_cache"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = load_tasks_162(v3_root)
    reg = build_full_registry()
    cov = audit_registry_coverage(tasks, reg)
    print(f"=== [REGISTRY COVERAGE] {cov['covered']}/{cov['total_l1_clauses']} (missing={cov['missing_count']}) ===", flush=True)
    assert cov["missing_count"] == 0, f"Unregistered L1 clauses: {cov['missing'][:10]}"

    if args.tasks.strip().lower() == "dev":
        tids = sorted(tid for tid, t in tasks.items() if t.get("split") == "dev")
    else:
        tids = [x.strip().upper() for x in args.tasks.split(",") if x.strip()]

    shared_cache: dict[str, Any] = {}
    null_entries: dict[str, dict[str, Any]] = {}
    pos_entries: dict[str, dict[str, Any]] = {}
    all_gpu_entries: list[dict[str, Any]] = []

    print(f"\n=== [PHASE A: CPU NULL + POSITIVE CONTROLS ON {len(tids)} TASKS] ===", flush=True)
    for tid in tids:
        task = tasks[tid]
        # 1. Null control
        t0 = time.time()
        null_mp4, null_tag = build_null_control(task, v3_root, ctrl_dir / "null")
        # For multi-turn G2/G13 null controls, pass ctrl_dir/null/TID as run_dir so turn1..turnK are read!
        null_rdir = (ctrl_dir / "null" / tid) if int(task.get("num_turns") or 1) > 1 else None
        ne = evaluate_task_phase_a_deterministic(
            task, null_mp4, null_rdir, v3_root, reg,
            shared_cache=shared_cache, is_control_video=True, is_positive_control=False,
        )
        ne["control_tag"] = null_tag
        null_entries[tid] = ne
        all_gpu_entries.append(ne)

        # 2. Positive control
        pos_mp4, pos_rdir, pos_tag = locate_positive_control(task, v3_root, ctrl_dir / "pos")
        if pos_mp4 is not None and pos_mp4.is_file():
            is_gt = pos_tag.startswith("gt_heldout")
            pe = evaluate_task_phase_a_deterministic(
                task, pos_mp4, pos_rdir, v3_root, reg,
                shared_cache=shared_cache,
                is_control_video=is_gt,
                is_positive_control=True,
            )
            pe["control_tag"] = pos_tag
            pos_entries[tid] = pe
            all_gpu_entries.append(pe)
        else:
            pos_entries[tid] = {"task_id": tid, "control_tag": pos_tag, "missing": True}

        ns = ne["summary"]
        ps = pos_entries[tid].get("summary")
        p_str = f"CVS_lo={ps['cvs_lo']:5.1f} A={ps['A_lo']:.2f} P={ps['P_lo']:.2f} G={ps['delivered']}" if ps else "MISSING"
        print(
            f"  [{tid}] ({time.time()-t0:4.1f}s) NULL({null_tag[:22]:22s}): G={ns['delivered']} CVS_lo={ns['cvs_lo']:5.1f} A={ns['A_lo']:.2f} P={ns['P_lo']:.2f} "
            f"| POS({pos_tag[:24]:24s}): {p_str}",
            flush=True,
        )

    judge_stats = None
    if args.with_judges:
        v_models = [x.strip() for x in args.vision_judges.split(",") if x.strip()]
        a_model = args.audio_judge.strip() or None
        print(f"\n=== [PHASE B/C: GPU JUDGES ({v_models} + {a_model}) ON {len(all_gpu_entries)} CONTROLS] ===", flush=True)
        judge_stats = run_batched_gpu_judges_v4(all_gpu_entries, tasks, v3_root, v_models, a_model, cache_dir)

    # Diagnostic audit: find every check violating §2.1 / §8.1
    null_violations = []
    pos_violations = []
    for tid in tids:
        ne = null_entries[tid]
        ns = ne["summary"]
        bad_goals = [
            (cid, ck["z_gated"], ck["actual_backend"], ck["note"])
            for cid, ck in ne["checks"].items()
            if ck["role"] == "goal" and isinstance(ck["z_gated"], (int, float)) and float(ck["z_gated"]) > 0.05
        ]
        if ns["cvs_lo"] > 0.0 or bad_goals:
            null_violations.append({"tid": tid, "null_tag": ne["control_tag"], "cvs_lo": ns["cvs_lo"], "cvs_hi": ns["cvs_hi"], "leaking_goals": bad_goals})

        pe = pos_entries[tid]
        if pe.get("missing"):
            pos_violations.append({"tid": tid, "pos_tag": pe["control_tag"], "reason": "missing_positive_control"})
        else:
            ps = pe["summary"]
            failed_cks = [
                (cid, ck["role"], ck["channel"], ck["z_gated"], ck["actual_backend"], ck["note"])
                for cid, ck in pe["checks"].items()
                if (isinstance(ck["z_gated"], (int, float)) and float(ck["z_gated"]) < 0.99) or (args.with_judges and ck["z_gated"] == "U")
            ]
            # Check strict >=95 when judges ran; in CPU-only mode check deterministic S/P checks pass (CVS_hi >= 95!)
            target_cvs = ps["cvs_lo"] if args.with_judges else ps["cvs_hi"]
            if target_cvs < 95.0 or (failed_cks and any(c[2] in ("S", "P") for c in failed_cks)):
                pos_violations.append({
                    "tid": tid, "pos_tag": pe["control_tag"], "gate0": pe["gate0"]["flags"],
                    "cvs_lo": ps["cvs_lo"], "cvs_hi": ps["cvs_hi"], "failed_checks": failed_cks,
                })

    report = {
        "schema_version": "codevideo-eval-v4-calibration",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "with_judges": bool(args.with_judges),
        "judge_stats": judge_stats,
        "registry_audit": cov,
        "n_tasks": len(tids),
        "null_zero_pass_count": sum(1 for t in tids if null_entries[t]["summary"]["cvs_lo"] == 0.0),
        "pos_pass95_count": sum(1 for t in tids if not pos_entries[t].get("missing") and (pos_entries[t]["summary"]["cvs_lo"] if args.with_judges else pos_entries[t]["summary"]["cvs_hi"]) >= 95.0),
        "null_violations": null_violations,
        "pos_violations": pos_violations,
        "null_results": null_entries,
        "pos_results": pos_entries,
    }
    atomic_write_json(out_dir / "dev27_calibration_report.json", report)

    # Write Markdown summary
    md = [
        f"# CodeVideo-Eval v4 · Dev 27 Null & Positive Control Calibration",
        f"",
        f"- Mode: `{'FULL (S+P+DualVLM+Audio)' if args.with_judges else 'PHASE-A DETERMINISTIC (S+P)'}`",
        f"- Null controls strictly at `CVS_lo == 0.0`: **{report['null_zero_pass_count']} / {len(tids)}**",
        f"- Positive controls `>= 95.0` (`{'CVS_lo' if args.with_judges else 'CVS_hi (S/P)'}`): **{report['pos_pass95_count']} / {len(tids)}**",
        f"",
        f"| Task | Null Control | Null G | Null CVS_lo [hi] | Pos Control | Pos G | Pos CVS_lo [hi] | Status |",
        f"| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :--- |",
    ]
    for tid in tids:
        ne = null_entries[tid]
        ns = ne["summary"]
        pe = pos_entries[tid]
        if pe.get("missing"):
            p_g, p_cvs = "-", "MISSING"
        else:
            ps = pe["summary"]
            p_g = str(ps["delivered"])
            p_cvs = f"{ps['cvs_lo']:.1f} [{ps['cvs_hi']:.1f}]"
        st = "OK"
        if any(v["tid"] == tid for v in null_violations):
            st = "NULL_LEAK"
        if any(v["tid"] == tid for v in pos_violations):
            st = (st + "+POS_FAIL") if st != "OK" else "POS_FAIL"
        md.append(f"| `{tid}` | `{ne['control_tag']}` | {ns['delivered']} | {ns['cvs_lo']:.1f} [{ns['cvs_hi']:.1f}] | `{pe['control_tag']}` | {p_g} | {p_cvs} | **{st}** |")

    if null_violations:
        md += ["", "## Null Control Violations (Leaking Goal Checks)"]
        for v in null_violations:
            md.append(f"- **`{v['tid']}`** (`{v['null_tag']}`, CVS_lo={v['cvs_lo']}, hi={v['cvs_hi']}): `{v['leaking_goals']}`")
    if pos_violations:
        md += ["", "## Positive Control Failures / Diagnostics"]
        for v in pos_violations:
            md.append(f"- **`{v['tid']}`** (`{v['pos_tag']}`, gate0={v.get('gate0')}, CVS_lo={v.get('cvs_lo')}, hi={v.get('cvs_hi')}): `{v.get('failed_checks', v.get('reason'))}`")

    (out_dir / "DEV27_CALIBRATION_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n=== SAVED CALIBRATION REPORT -> {out_dir / 'DEV27_CALIBRATION_REPORT.md'} ===", flush=True)
    print(f"NULL_ZERO={report['null_zero_pass_count']}/{len(tids)} | POS_GE95={report['pos_pass95_count']}/{len(tids)} | null_viol={len(null_violations)} | pos_viol={len(pos_violations)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
