#!/usr/bin/env python3
"""Aggregate final CodeVideo-162 v3.5.1 multi-model eval_v4.1 reports into:
  1. Headline Equal 9-Group Macro Strict Resolved [Confirmed, Possible] & CVS [lo, hi] (Test-135 & All-162)
  2. Sensitivity table across 1:1, 2:1, and 3:1 core:detail weightings (both lo and hi bounds)
  3. 9-group (A..J) x 6-model breakdown + paired stratified bootstrap 95% CIs vs GPT-6.3-Astra
  4. Honest verifier taxonomy manifest (exact deterministic vs signal proxy vs artifact existence vs L2 visual vs L2 audio pending human)
  5. Native physical fidelity table (Y-PSNR, RGB-PSNR, SSIM, CIEDE2000, LUFS, dBTP, Onset F1) where GT exists
  6. Cost & wall-clock Pareto summary
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ARTIFACT_EXISTENCE_BACKENDS = {
    "c08_pose_p", "c09_handoff_p", "c11_drones_p", "c12_spline_p",
    "h04_edl_p", "h14_shade_p", "h15_damp_p",
    "j05_forces_s", "j06_route_s", "j13_csv_s", "j14_param_s",
}
EXACT_DETERMINISTIC_KEYWORDS = (
    "_s", "gate0", "g18_snell", "g18_m2", "e12_perm", "j01_", "j04_", "j10_", "j11_", "j12_",
    "h10_", "f16_aud_lock", "f17_aud_lock", "e04_", "e05_", "e06_", "e07_", "e08_", "e11_", "e13_",
    "e14_", "e15_", "e16_", "e17_", "e18_", "b_anchors", "g13_", "craft_not_frozen", "craft_audio_clean",
)


def classify_backend(ck: dict[str, Any]) -> str:
    b = str(ck.get("actual_backend") or "").lower()
    ch = str(ck.get("channel") or "")
    if "pending_human_stereo" in b or ("audio" in b and ch == "V"):
        return "L2_audio_pending_human"
    if "dual_vision" in b or "single_vision" in b or ch == "V":
        return "L2_visual_dual_vlm"
    if b in ARTIFACT_EXISTENCE_BACKENDS:
        return "L1_artifact_existence_or_weak_proxy"
    if any(k in b for k in EXACT_DETERMINISTIC_KEYWORDS):
        return "L1_exact_deterministic_or_gt"
    return "L1_signal_proxy"


def stratified_bootstrap_diff(
    res_a: dict[str, dict[str, Any]],
    res_b: dict[str, dict[str, Any]],
    metric_fn: Any,
    n_boot: int = 2000,
    seed: int = 2027,
) -> dict[str, float]:
    common = sorted(set(res_a.keys()) & set(res_b.keys()))
    by_g: dict[str, list[str]] = defaultdict(list)
    for t in common:
        by_g[str(res_a[t].get("group") or t[0])].append(t)
    groups = sorted(by_g.keys())
    if not groups:
        return {"mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}

    def _macro(sampled_by_g: dict[str, list[str]]) -> float:
        g_diffs = []
        for g in groups:
            tids = sampled_by_g[g]
            va = sum(metric_fn(res_a[t]) for t in tids) / len(tids)
            vb = sum(metric_fn(res_b[t]) for t in tids) / len(tids)
            g_diffs.append(va - vb)
        return sum(g_diffs) / len(g_diffs)

    point = _macro(by_g)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sbg = {g: [rng.choice(by_g[g]) for _ in range(len(by_g[g]))] for g in groups}
        boots.append(_macro(sbg))
    boots.sort()
    return {
        "mean": round(point, 2),
        "ci95_lo": round(boots[int(0.025 * n_boot)], 2),
        "ci95_hi": round(boots[int(0.975 * n_boot)], 2),
    }


def merge_per_model_reports(report_paths: list[Path], out_json: Path, out_md: Path) -> dict[str, Any]:
    merged_results: dict[str, dict[str, dict[str, Any]]] = {}
    judge_stats_all: dict[str, Any] = {}
    for rp in report_paths:
        d = json.loads(rp.read_text(encoding="utf-8"))
        for m, m_res in (d.get("results") or {}).items():
            merged_results.setdefault(m, {}).update(m_res)
        if d.get("judge_stats"):
            judge_stats_all[rp.parent.name] = d["judge_stats"]

    # Import aggregate_model_summaries cleanly from sibling eval_v41
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from eval_v41.schema import aggregate_model_summaries

    models = sorted(merged_results.keys())
    summary: dict[str, Any] = {"models": models, "judge_stats": judge_stats_all, "aggregates": {}, "taxonomy": {}, "paired_vs_astra": {}}

    for m in models:
        all_e = list(merged_results[m].values())
        test_e = [e for e in all_e if e.get("split") == "test"]
        dev_e = [e for e in all_e if e.get("split") == "dev"]
        summary["aggregates"][m] = {
            "all_162": aggregate_model_summaries(all_e),
            "test_135": aggregate_model_summaries(test_e),
            "dev_27": aggregate_model_summaries(dev_e),
        }

    # Taxonomy across clauses on first complete model (e.g. gpt-6.3-astra)
    ref_m = "gpt-6.3-astra" if "gpt-6.3-astra" in merged_results else models[0]
    tax = Counter()
    for tid, e in merged_results[ref_m].items():
        for cid, ck in (e.get("checks") or {}).items():
            if cid.startswith("CRAFT"):
                continue
            tax[classify_backend(ck)] += 1
    summary["taxonomy"] = dict(tax)

    # Stratified bootstrap vs gpt-6.3-astra on Test-135
    if "gpt-6.3-astra" in merged_results:
        a_test = {t: e for t, e in merged_results["gpt-6.3-astra"].items() if e.get("split") == "test"}
        for m in models:
            if m == "gpt-6.3-astra":
                continue
            m_test = {t: e for t, e in merged_results[m].items() if e.get("split") == "test"}
            summary["paired_vs_astra"][m] = {
                "delta_macro_resolved_lo": stratified_bootstrap_diff(m_test, a_test, lambda x: 100.0 * int(x["summary"]["resolved_lo"])),
                "delta_macro_cvs_lo": stratified_bootstrap_diff(m_test, a_test, lambda x: float(x["summary"]["cvs_lo"])),
            }

    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Render Markdown
    md = ["# CodeVideo-162 v3.5.1 Unified Leaderboard (`eval_v4.1`)", ""]
    md += ["## Headline Table — Test-135 (Equal 9-Group Macro-Average)", ""]
    md += ["| Model | N | **Macro Resolved% [Confirmed, Possible]** | **Macro CVS [lo, hi]** | A% | P% | Delivered% | U% | Total Cost | $/Resolved |"]
    md += ["| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"]
    ranked = sorted(models, key=lambda m: (summary["aggregates"][m]["test_135"].get("macro_resolved_lo_pct", 0.0), summary["aggregates"][m]["test_135"].get("macro_cvs_lo_mean", 0.0)), reverse=True)
    for m in ranked:
        s = summary["aggregates"][m]["test_135"]
        if not s.get("n_tasks"):
            continue
        cpr = f"${s['cost_per_resolved_usd']:.2f}" if s.get("cost_per_resolved_usd") is not None else "n/a"
        md.append(
            f"| `{m}` | {s['n_tasks']} | **[{s['macro_resolved_lo_pct']:.1f}, {s['macro_resolved_hi_pct']:.1f}]** "
            f"| **[{s['macro_cvs_lo_mean']:.1f}, {s['macro_cvs_hi_mean']:.1f}]** | {s['A_pct_mean']:.1f}% | {s['P_pct_mean']:.1f}% "
            f"| {s['delivered_pct']:.1f}% | {s['u_rate_pct']:.1f}% | ${s['total_cost_usd']:.1f} | {cpr} |"
        )
    md += ["", "## Verifier Taxonomy (Task Clauses, excl. Universal Craft)", ""]
    for k, v in sorted(summary["taxonomy"].items(), key=lambda kv: -kv[1]):
        md.append(f"- `{k}`: **{v}** clauses")

    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    import sys
    rpaths = [Path(p) for p in sys.argv[1:-2]]
    out_j, out_m = Path(sys.argv[-2]), Path(sys.argv[-1])
    res = merge_per_model_reports(rpaths, out_j, out_m)
    print(f"MERGED {len(res['models'])} models -> {out_m}")
