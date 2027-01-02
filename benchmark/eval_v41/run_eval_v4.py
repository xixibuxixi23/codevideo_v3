#!/usr/bin/env python3
"""CodeVideo-Eval v4 Full Benchmark Evaluator (Dev 27 + Test 135, k=1, CVS = 100*G*A*P + Delivered/Resolved)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

V3_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(V3_ROOT))

from eval_v41.engine import evaluate_task_phase_a_deterministic, run_batched_gpu_judges_v4
from eval_v41.media_utils import atomic_write_json
from eval_v41.registry import audit_registry_coverage, build_full_registry, load_tasks_162
from eval_v41.schema import aggregate_model_summaries, paired_diff_summaries


def main() -> int:
    ap = argparse.ArgumentParser(description="CodeVideo-Eval v4.1 Full Benchmark Runner")
    ap.add_argument("--v3-root", type=Path, default=V3_ROOT)
    ap.add_argument("--runs-root", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--models", default="claude-opus-5.6,gpt-6.3-astra")
    ap.add_argument("--split", default="all", choices=["dev", "test", "all"])
    ap.add_argument("--tasks", default="all", help="'all' or comma-separated TIDs")
    ap.add_argument("--with-judges", action="store_true")
    ap.add_argument("--vision-judges", default="Qwen/Qwen3-VL-32B-Instruct,zai-org/GLM-4.6V-Flash")
    ap.add_argument("--audio-judge", default="human_pending")
    ap.add_argument("--tag", default="v351_eval_v41")
    ap.add_argument("--resume-phase-a", default="", help="Comma-separated Phase-A checkpoint JSON(s) to load directly, skipping CPU Phase-A on GPU nodes")
    args = ap.parse_args()

    v3_root = args.v3_root.resolve()
    runs_root = (args.runs_root or (v3_root / "runs/v351_full")).resolve()
    out_dir = (args.out_dir or (v3_root / "eval_v41_results" / args.tag)).resolve()
    cache_dir = v3_root / "eval_v41_results" / "judge_cache_v41"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = load_tasks_162(v3_root)
    reg = build_full_registry()
    cov = audit_registry_coverage(tasks, reg)
    print(f"=== [CODEVIDEO-EVAL V4] Registry coverage={cov['covered']}/{cov['total_l1_clauses']} (missing={cov['missing_count']}) ===", flush=True)
    assert cov["missing_count"] == 0, f"Unregistered L1 clauses: {cov['missing'][:10]}"

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.tasks.strip().lower() == "all":
        tids = sorted(tid for tid, t in tasks.items() if args.split == "all" or t["split"] == args.split)
    else:
        tids = [x.strip().upper() for x in args.tasks.split(",") if x.strip()]

    shared_cache: dict[str, Any] = {}
    results: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in models}
    all_gpu_entries: list[dict[str, Any]] = []
    not_yet_run: dict[str, list[str]] = {m: [] for m in models}

    if args.resume_phase_a.strip():
        ckpt_paths = [Path(x.strip()) for x in args.resume_phase_a.split(",") if x.strip()]
        print(f"\n=== [PHASE A: RESUMED FROM {len(ckpt_paths)} CHECKPOINT(S) — 0s CPU WAIT] ===", flush=True)
        for cp in ckpt_paths:
            ck = json.loads(cp.read_text(encoding="utf-8"))
            for m, m_res in (ck.get("results") or {}).items():
                if m in results:
                    for tid, entry in m_res.items():
                        if tid in tids:
                            results[m][tid] = entry
            for m, unrun_list in (ck.get("not_yet_run") or {}).items():
                if m in not_yet_run:
                    for tid in unrun_list:
                        if tid in tids and tid not in not_yet_run[m]:
                            not_yet_run[m].append(tid)
        for m in models:
            for tid in tids:
                e = results[m].get(tid)
                if e and e["gate0"]["passed"]:
                    all_gpu_entries.append(e)
            print(f"  [{m}] resumed {len(results[m])} entries | Gate0_pass={sum(1 for e in results[m].values() if e['gate0']['passed'])} unrun={len(not_yet_run[m])}", flush=True)
    else:
        print(f"\n=== [PHASE A: DETERMINISTIC GATE-0 + CRAFT + S/P ({len(models)} models x {len(tids)} tasks)] ===", flush=True)
        for m in models:
            t_m0 = time.time()
            n_ok_g0 = n_timeout = 0
            for idx, tid in enumerate(tids, 1):
                task = tasks[tid]
                rdir = runs_root / m / tid
                rj_p = rdir / "result.json"
                mp4_p = rdir / "output.mp4"
                if not rdir.is_dir() or not rj_p.is_file():
                    # Distinguish genuinely not-yet-run v3.5 tasks vs real timeout failures!
                    not_yet_run[m].append(tid)
                    continue
                rj = json.loads(rj_p.read_text(encoding="utf-8"))
                cost_usd = float(rj.get("real_cost_usd") or rj.get("cost_usd") or 0.0)
                wall_s = float(rj.get("wall_s") or 0.0)

                entry = evaluate_task_phase_a_deterministic(
                    task, mp4_p, rdir, v3_root, reg,
                    shared_cache=shared_cache, strict_aux_isolation=False,
                )
                entry["model"] = m
                entry["split"] = task["split"]
                entry["group"] = task["group"]
                entry["cost_usd"] = round(cost_usd, 4)
                entry["wall_s"] = round(wall_s, 1)
                entry["failure_cause"] = rj.get("failure_cause")
                results[m][tid] = entry
                if entry["gate0"]["passed"]:
                    n_ok_g0 += 1
                    all_gpu_entries.append(entry)
                else:
                    n_timeout += 1
                if idx % 30 == 0 or idx == len(tids):
                    print(f"  [{m}] {idx}/{len(tids)} scanned | Gate0_pass={n_ok_g0} fail={n_timeout} unrun={len(not_yet_run[m])} ({time.time()-t_m0:.1f}s)", flush=True)

        # Flush intermediate Phase-A checkpoint before GPU judges
        atomic_write_json(out_dir / "eval_v4_phase_a_checkpoint.json", {"results": results, "not_yet_run": not_yet_run})

    judge_stats = None
    if args.with_judges and all_gpu_entries:
        v_models = [x.strip() for x in args.vision_judges.split(",") if x.strip()]
        a_model = args.audio_judge.strip() or None
        print(f"\n=== [PHASE B/C: GPU JUDGES ({v_models} + {a_model}) ON {len(all_gpu_entries)} DELIVERABLES] ===", flush=True)
        judge_stats = run_batched_gpu_judges_v4(all_gpu_entries, tasks, v3_root, v_models, a_model, cache_dir)

    # Aggregate leaderboard tables (overall, dev, test, and by group A..J)
    agg: dict[str, Any] = {}
    for m in models:
        all_e = list(results[m].values())
        dev_e = [e for e in all_e if e["split"] == "dev"]
        test_e = [e for e in all_e if e["split"] == "test"]
        by_grp = {}
        for g in sorted({e["group"] for e in all_e}):
            by_grp[g] = aggregate_model_summaries([e for e in all_e if e["group"] == g])
        agg[m] = {
            "overall_run": aggregate_model_summaries(all_e),
            "dev_run": aggregate_model_summaries(dev_e),
            "test_run": aggregate_model_summaries(test_e),
            "by_group": by_grp,
            "not_yet_run": not_yet_run[m],
        }

    paired = {}
    if len(models) >= 2:
        m0, m1 = models[0], models[1]
        paired["overall"] = paired_diff_summaries(results[m0], results[m1])
        paired["dev"] = paired_diff_summaries({k: v for k, v in results[m0].items() if v["split"] == "dev"}, {k: v for k, v in results[m1].items() if v["split"] == "dev"})
        paired["test"] = paired_diff_summaries({k: v for k, v in results[m0].items() if v["split"] == "test"}, {k: v for k, v in results[m1].items() if v["split"] == "test"})

    full_report = {
        "schema_version": "codevideo-eval-v4.1",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "tag": args.tag,
        "split": args.split,
        "with_judges": bool(args.with_judges),
        "registry_audit": cov,
        "judge_stats": judge_stats,
        "aggregates": agg,
        "paired_diff": paired,
        "results": results,
    }
    atomic_write_json(out_dir / "eval_v41_full_report.json", full_report)

    # Render concise Markdown leaderboard report (v4.1 headline: Equal 9-Group Macro Strict Resolved [lo, hi] + CVS [lo, hi])
    md = [
        f"# CodeVideo-Eval v4.1 Leaderboard (`{args.tag}`)",
        "",
        f"- Evaluation Mode: `{'FULL (Gate-0 + TechCraft + S/P + Dual-Family VLM v4.1 + Audio=' + args.audio_judge + ')' if args.with_judges else 'PHASE-A ONLY (Gate-0 + TechCraft + S/P; V-channel=U)'}`",
        f"- Registry Audit: `{cov['covered']}/{cov['total_l1_clauses']}` L1/Proxy clauses explicitly registered (`0` missing)",
    ]
    if judge_stats:
        md.append(f"- Dual-VLM Inter-Judge Agreement (decided pairs): **{judge_stats.get('vision_inter_judge_agree_pct')}%** (`{judge_stats.get('vision_both_decided')}` pairs)")
    md += [
        "",
        "## Main Table (Headline: Equal 9-Group Macro Strict Resolved `[lo, hi]` + Continuous `CVS = 100·G·A·P`)",
        "",
        "| Model | Split (N) | **Macro Resolved% [lo, hi]** | **Macro CVS [lo, hi]** | Micro CVS_lo (SE) | A% | P% | Delivered% | U% | $/Res | Macro W-Sens 1:1 / 3:1 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in models:
        for sp_k, sp_lbl in (("overall_run", "All"), ("dev_run", "Dev"), ("test_run", "Test")):
            s = agg[m][sp_k]
            if not s.get("n_tasks"):
                continue
            cpr = f"${s['cost_per_resolved_usd']:.1f}" if s.get("cost_per_resolved_usd") is not None else "n/a"
            md.append(
                f"| `{m}` | {sp_lbl} ({s['n_tasks']}) | **[{s['macro_resolved_lo_pct']:.1f}, {s['macro_resolved_hi_pct']:.1f}]** "
                f"| **[{s['macro_cvs_lo_mean']:.1f}, {s['macro_cvs_hi_mean']:.1f}]** "
                f"| {s['cvs_lo_mean']:.2f} (±{s['cvs_lo_se']:.2f}) | {s['A_pct_mean']:.1f}% | {s['P_pct_mean']:.1f}% "
                f"| {s['delivered_pct']:.1f}% | {s['u_rate_pct']:.1f}% | {cpr} "
                f"| [{s['macro_cvs_lo_w11']:.1f},{s['macro_cvs_hi_w11']:.1f}] / [{s['macro_cvs_lo_w31']:.1f},{s['macro_cvs_hi_w31']:.1f}] |"
            )

    if paired:
        md += ["", f"## Paired Difference (`{models[0]}` − `{models[1]}`)", ""]
        for sp_k, p in paired.items():
            if p.get("n_common"):
                md.append(f"- **{sp_k}** (N={p['n_common']}): `ΔCVS_lo = {p['delta_cvs_lo_mean']:+.2f} ± {p['delta_cvs_lo_se']:.2f}`, `ΔResolved_lo = {p['delta_resolved_lo_pct_mean']:+.2f}% ± {p['delta_resolved_lo_pct_se']:.2f}%`")

    md += ["", "## Per-Group Breakdown (Groups A–J)", "", "| Group | Model | N | CVS_lo (SE) | A% | P% | Delivered% | Resolved_lo% | U% |", "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"]
    for g in ("A", "B", "C", "D", "E", "F", "G", "H", "J"):
        for m in models:
            s = agg[m]["by_group"].get(g)
            if not s or not s.get("n_tasks"):
                continue
            md.append(f"| **{g}** | `{m}` | {s['n_tasks']} | {s['cvs_lo_mean']:.1f} (±{s['cvs_lo_se']:.1f}) | {s['A_pct_mean']:.1f}% | {s['P_pct_mean']:.1f}% | {s['delivered_pct']:.1f}% | {s['resolved_lo_pct']:.1f}% | {s['u_rate_pct']:.1f}% |")

    for m in models:
        if not_yet_run[m]:
            md.append(f"\n> Note: `{m}` has `{len(not_yet_run[m])}` unrun tasks excluded from run-denominator above: `{not_yet_run[m]}`.")

    (out_dir / "EVAL_V41_SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n=== SAVED FULL V4.1 REPORT -> {out_dir / 'EVAL_V41_SUMMARY.md'} ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
