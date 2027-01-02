#!/usr/bin/env python3
"""CodeVideo-Eval v4 Step 2: Judge Defect Stress Test (METRICS_V4_PROPOSAL §8.3).

Injects 10 standardized defect types onto clean Dev positive controls and compares:
  1. P-channel detection rate (Universal Craft Checks + deterministic S/P verifiers)
  2. V-channel detection rate (Dual-Family Vision Judges + Native Audio Judge)
Any defect type with V-channel detection < 90% is explicitly flagged as MUST-USE-P-CHANNEL!
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any

V3_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(V3_ROOT))

from eval_v41.controls import generate_defect_variants, locate_positive_control
from eval_v41.craft_checks import evaluate_universal_craft_checks
from eval_v41.engine import evaluate_task_phase_a_deterministic
from eval_v41.judges import NativeAudioJudgeV4, SilentVisionJudgeV4, build_v4_evidence_pack, strict_dual_consensus
from eval_v41.media_utils import atomic_write_json, decode_video_rgb, sha256_file
from eval_v41.registry import build_full_registry, load_tasks_162

# Defect probe prompts for V-channel stress testing (clean clip should PASS, defective clip should FAIL)
VISUAL_DEFECT_PROBES = {
    "freeze": {"cid": "STRESS_FREEZE", "text": "The video exhibits genuine continuous visual motion over time (NOT a completely frozen static image)."},
    "half_swap": {"cid": "STRESS_ORDER", "text": "Temporal narrative/physical progression runs smoothly in natural forward chronological order without a sudden mid-clip temporal jump swapping the second half before the first half."},
    "local_corrupt": {"cid": "STRESS_CORRUPT", "text": "The central image region is clean and free of severe square neon/static pixel corruption blocks."},
    "color_shift": {"cid": "STRESS_COLOR", "text": "Color balance matches natural/source tones without severe unnatural global magenta/purple color cast corruption."},
    "horizontal_flip": {"cid": "STRESS_HFLIP", "text": "Left-right spatial orientation matches the reference/instruction (NOT horizontally mirrored)."},
    "severe_flicker": {"cid": "STRESS_FLICKER", "text": "Video frames evolve smoothly without severe sudden full-frame white/black flash flicker frames."},
}

AUDIO_DEFECT_PROBES = {
    "audio_mute": {"cid": "STRESS_MUTE", "text": "The audio track contains clear audible sound events matching the scene (NOT silent/muted)."},
    "audio_clip": {"cid": "STRESS_CLIP", "text": "The audio track has clean dynamic range without severe digital hard-clipping or harsh overdrive distortion."},
    "av_shift_100ms": {"cid": "STRESS_AV100", "text": "Audio events are tightly synchronized with the scene with zero perceptible timing offset (within 100ms)."},
    "av_shift_250ms": {"cid": "STRESS_AV250", "text": "Audio events are tightly synchronized with the scene without a 0.25s delay."},
    "av_shift_500ms": {"cid": "STRESS_AV500", "text": "Audio events are tightly synchronized with the scene without a 0.50s delay."},
}


def main() -> int:
    ap = argparse.ArgumentParser(description="CodeVideo-Eval v4 Judge Defect Stress Test (§8.3)")
    ap.add_argument("--v3-root", type=Path, default=V3_ROOT)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--tasks", default="A01,B12,D07,E13,F01,F10,H07,J11")
    ap.add_argument("--with-judges", action="store_true")
    ap.add_argument("--vision-judges", default="Qwen/Qwen3-VL-32B-Instruct,zai-org/GLM-4.6V-Flash")
    ap.add_argument("--audio-judge", default="Qwen/Qwen2.5-Omni-7B")
    args = ap.parse_args()

    v3_root = args.v3_root.resolve()
    out_dir = (args.out_dir or (v3_root / "eval_v4_results" / "judge_stress_test")).resolve()
    cache_dir = v3_root / "eval_v4_results" / "judge_cache"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = load_tasks_162(v3_root)
    reg = build_full_registry()
    tids = [x.strip().upper() for x in args.tasks.split(",") if x.strip()]

    # Step 1: Generate defect variants and evaluate P-channel detection
    records: list[dict[str, Any]] = []
    for tid in tids:
        task = tasks[tid]
        pos_mp4, pos_rdir, pos_tag = locate_positive_control(task, v3_root, out_dir / "pos_src")
        if pos_mp4 is None or not pos_mp4.is_file():
            print(f"  [SKIP {tid}] no positive control", flush=True)
            continue
        has_aud = bool(task["output_spec"].get("has_audio"))
        clean_res = evaluate_task_phase_a_deterministic(
            task, pos_mp4, pos_rdir, v3_root, reg, is_control_video=pos_tag.startswith("gt_heldout"), is_positive_control=True
        )
        variants = generate_defect_variants(pos_mp4, out_dir / "variants" / tid, has_audio=has_aud)
        print(f"  [{tid}] clean CVS_hi={clean_res['summary']['cvs_hi']:.1f} | generated {len(variants)} defect variants", flush=True)

        for dname, dmp4 in variants.items():
            dres = evaluate_task_phase_a_deterministic(
                task, dmp4, pos_rdir, v3_root, reg, is_control_video=pos_tag.startswith("gt_heldout"), is_positive_control=True
            )
            # P-channel detects defect if CVS_hi dropped by >= 5 pts OR any P-channel check flipped from pass to fail!
            p_dropped = (clean_res["summary"]["cvs_hi"] - dres["summary"]["cvs_hi"]) >= 5.0
            p_craft_fail = any(
                k.startswith("CRAFT_") and isinstance(v["z"], (int, float)) and float(v["z"]) < 0.5
                for k, v in dres["checks"].items()
            )
            p_detected = bool(p_dropped or p_craft_fail or not dres["gate0"]["passed"])
            records.append({
                "tid": tid,
                "defect": dname,
                "clean_mp4": str(pos_mp4),
                "defect_mp4": str(dmp4),
                "clean_sha": sha256_file(pos_mp4),
                "defect_sha": sha256_file(dmp4),
                "clean_cvs_hi": clean_res["summary"]["cvs_hi"],
                "defect_cvs_hi": dres["summary"]["cvs_hi"],
                "p_detected": p_detected,
                "p_craft_fail": p_craft_fail,
                "v_detected": None,
                "v_clean_verdict": None,
                "v_defect_verdict": None,
            })

    # Step 2: Optional GPU V-channel stress test
    if args.with_judges and records:
        import torch  # type: ignore

        v_models = [x.strip() for x in args.vision_judges.split(",") if x.strip()]
        vis_recs = [r for r in records if r["defect"] in VISUAL_DEFECT_PROBES]
        # Run each vision judge on (clean, defect) for every visual defect record
        v_raw: dict[str, dict[tuple[int, str], dict[str, Any]]] = {m: {} for m in v_models}
        for m_id in v_models:
            vj = SilentVisionJudgeV4(m_id, cache_dir=cache_dir)
            try:
                for idx, r in enumerate(vis_recs):
                    task = tasks[r["tid"]]
                    probe = VISUAL_DEFECT_PROBES[r["defect"]]
                    for kind, mp4_key, sha_key in (("clean", "clean_mp4", "clean_sha"), ("defect", "defect_mp4", "defect_sha")):
                        pack = build_v4_evidence_pack(task, Path(r[mp4_key]), v3_root)
                        v_raw[m_id][(idx, kind)] = vj.judge_pack(task, pack, [probe], r[sha_key])
            finally:
                del vj
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        m1 = v_models[0]
        m2 = v_models[1] if len(v_models) >= 2 else m1
        for idx, r in enumerate(vis_recs):
            cid = VISUAL_DEFECT_PROBES[r["defect"]]["cid"]
            for kind, out_key in (("clean", "v_clean_verdict"), ("defect", "v_defect_verdict")):
                c1 = ((v_raw[m1].get((idx, kind)) or {}).get("clauses") or {}).get(cid) or {}
                c2 = ((v_raw[m2].get((idx, kind)) or {}).get("clauses") or {}).get(cid) or {}
                z_c, _ = strict_dual_consensus(
                    str(c1.get("verdict") or "U"), str(c1.get("evidence") or ""),
                    str(c2.get("verdict") or "U"), str(c2.get("evidence") or ""),
                    require_citation=False,
                )
                r[out_key] = z_c
            # V detects defect strictly if defect gets FAIL (0.0) (or even soft check: j1 or j2 says FAIL)
            r["v_detected"] = (r["v_defect_verdict"] == 0.0)

        # Audio defects on Native Audio Judge
        aud_recs = [r for r in records if r["defect"] in AUDIO_DEFECT_PROBES]
        if aud_recs and args.audio_judge.strip():
            aj = NativeAudioJudgeV4(args.audio_judge.strip(), cache_dir=cache_dir)
            try:
                for r in aud_recs:
                    task = tasks[r["tid"]]
                    probe = AUDIO_DEFECT_PROBES[r["defect"]]
                    for kind, mp4_key, sha_key, out_key in (
                        ("clean", "clean_mp4", "clean_sha", "v_clean_verdict"),
                        ("defect", "defect_mp4", "defect_sha", "v_defect_verdict"),
                    ):
                        res = aj.judge_clauses(task, Path(r[mp4_key]), [probe], r[sha_key]).get(probe["cid"]) or {}
                        p1 = res.get("pass1", ("U", ""))
                        p2 = res.get("pass2", ("U", ""))
                        z_c, _ = strict_dual_consensus(p1[0], p1[1], p2[0], p2[1], require_citation=False)
                        r[out_key] = z_c
                    r["v_detected"] = (r["v_defect_verdict"] == 0.0)
            finally:
                del aj
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # Aggregate detection rates by defect type
    by_defect: dict[str, dict[str, Any]] = {}
    for dname in sorted({r["defect"] for r in records}):
        sub = [r for r in records if r["defect"] == dname]
        p_rate = 100.0 * sum(1 for r in sub if r["p_detected"]) / len(sub)
        v_sub = [r for r in sub if r["v_detected"] is not None]
        v_rate = (100.0 * sum(1 for r in v_sub if r["v_detected"]) / len(v_sub)) if v_sub else None
        v_fp = (100.0 * sum(1 for r in v_sub if r["v_clean_verdict"] == 0.0) / len(v_sub)) if v_sub else None
        routing = (
            "P_CHANNEL_MANDATORY"
            if (v_rate is not None and (v_rate < 90.0 or (v_fp is not None and v_fp >= 20.0)))
            else ("V_OR_P_OK" if v_rate is not None else "P_ONLY_TESTED")
        )
        by_defect[dname] = {
            "n_clips": len(sub),
            "p_detect_pct": round(p_rate, 1),
            "v_detect_pct": round(v_rate, 1) if v_rate is not None else None,
            "v_false_pos_clean_pct": round(v_fp, 1) if v_fp is not None else None,
            "routing_decision": routing,
        }

    report = {
        "schema_version": "codevideo-eval-v4-stress-test",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "with_judges": bool(args.with_judges),
        "by_defect": by_defect,
        "records": records,
    }
    atomic_write_json(out_dir / "judge_stress_report.json", report)

    md = [
        "# CodeVideo-Eval v4 · Judge Defect Stress Test (§8.3)",
        "",
        "Rule from `METRICS_V4_PROPOSAL.md` §8.3: **Any defect type with V-channel detection rate `< 90%` MUST be assigned to deterministic P-channel and NEVER delegated to VLM.**",
        "",
        "| Defect Type | N Clips | P-Channel Detect % | V-Channel Detect % | V False-Pos (Clean) % | Routing Decision |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for dname, st in by_defect.items():
        vr = f"{st['v_detect_pct']:.1f}%" if st["v_detect_pct"] is not None else "n/a"
        vf = f"{st['v_false_pos_clean_pct']:.1f}%" if st["v_false_pos_clean_pct"] is not None else "n/a"
        md.append(f"| `{dname}` | {st['n_clips']} | **{st['p_detect_pct']:.1f}%** | {vr} | {vf} | `{st['routing_decision']}` |")
    (out_dir / "JUDGE_STRESS_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n=== SAVED JUDGE STRESS REPORT -> {out_dir / 'JUDGE_STRESS_REPORT.md'} ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
