"""Core CodeVideo-Eval v4 2-phase execution engine (CPU S/P pass + batched GPU Dual-VLM & Native Audio pass)."""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
from typing import Any

from .craft_checks import evaluate_universal_craft_checks
from .gate0 import verify_gate0_v4
from .judges import (
    CRAFT_VISUAL_CLAUSE,
    NativeAudioJudgeV4,
    SilentVisionJudgeV4,
    build_v4_evidence_pack,
    strict_dual_consensus,
)
from .media_utils import decode_video_rgb, sha256_file
from .registry import VerifierFn
from .schema import CheckResult, compute_task_summary, pack_check


def evaluate_task_phase_a_deterministic(
    task: dict[str, Any],
    mp4_path: Path,
    run_dir: Path | None,
    v3_root: Path,
    reg: dict[tuple[str, str], VerifierFn],
    shared_cache: dict[str, Any] | None = None,
    strict_aux_isolation: bool = False,
    is_control_video: bool = False,
    is_positive_control: bool = False,
) -> dict[str, Any]:
    """Phase A (CPU-only): Gate-0 + Universal Craft Checks + all S/P registered deterministic checks.
    V-channel clauses (L2_Vision_DualVLM, L2_Audio_Judge, CRAFT_VISUAL_INTEGRITY) are queued as 'U'
    until Phase B/C GPU judges run (never fabricated as 1.0!).
    """
    tid = task["id"]
    g0 = verify_gate0_v4(
        task, mp4_path, run_dir, v3_root,
        strict_aux_isolation=strict_aux_isolation,
        is_control_video=is_control_video,
    )
    checks: dict[str, CheckResult] = {}
    v_vis_queue: list[dict[str, Any]] = []
    v_aud_queue: list[dict[str, Any]] = []

    if not g0["passed"]:
        for r in task["requirements"]:
            checks[r["cid"]] = pack_check(r, "P", "gate0_short_circuit", 0.0, {"gate0_flags": g0["flags"]}, "Gate-0 failed")
        summary = compute_task_summary(
            False, checks,
            num_turns=int(task.get("num_turns") or 1),
            is_inplace_multiturn=(int(task.get("num_turns") or 1) > 1 and task.get("op_family") != "G1"),
        )
        return {
            "task_id": tid,
            "mp4": str(mp4_path),
            "sha256": sha256_file(mp4_path) if mp4_path.is_file() else None,
            "gate0": g0,
            "checks": {k: v.to_dict() for k, v in checks.items()},
            "summary": summary,
            "pending_vision": [],
            "pending_audio": [],
        }

    # Decode frames (up to 360 frames cleanly in RAM; longer videos sampled uniformly at 144 frames for craft/smoothness,
    # while specific verifiers like H18/D18 stream directly from mp4_path!)
    nb_f = int(g0["probe"].get("nb_frames") or 0)
    max_f = None if nb_f <= 320 else 160
    frames, fps = decode_video_rgb(mp4_path, max_frames=max_f)

    # 1. Universal Craft Checks (P channel, core guard group 'CRAFT')
    craft = evaluate_universal_craft_checks(task, mp4_path, frames, fps)
    checks.update(craft)

    # Queue V-channel visual craft integrity (v4.1: quality_aux / CRAFT_AUX, non-blocking for Strict Resolved!)
    checks["CRAFT_VISUAL_INTEGRITY"] = pack_check(
        CRAFT_VISUAL_CLAUSE, "V", "pending_dual_vision", "U", {}, "awaiting_vision_judge", req_group="CRAFT_AUX",
    )
    v_vis_queue.append(CRAFT_VISUAL_CLAUSE)

    # 2. Task requirements
    ctx: dict[str, Any] = {
        "v3_root": v3_root,
        "task": task,
        "mp4": mp4_path,
        "run_dir": run_dir,
        "frames": frames,
        "fps": fps,
        "gate0": g0,
        "shared_cache": shared_cache,
        "strict_aux_isolation": strict_aux_isolation,
        "is_control_video": is_control_video,
        "is_positive_control": is_positive_control,
    }

    for r in task["requirements"]:
        cid = r["cid"]
        tier = r["evidence_tier"]
        if tier in ("L1_Directly_Verifiable", "L1_Proxy"):
            fn = reg.get((tid, cid))
            if fn is None:
                checks[cid] = pack_check(r, "P", "UNREGISTERED_L1", "U", {}, "missing_explicit_verifier")
            else:
                try:
                    checks[cid] = fn(ctx, r)
                except Exception as exc:
                    checks[cid] = pack_check(r, "P", f"err:{fn.__name__}", "U", {"error": str(exc)}, f"exception:{exc}")
        elif tier == "L2_Vision_DualVLM":
            checks[cid] = pack_check(r, "V", "pending_dual_vision", "U", {}, "awaiting_vision_judge")
            v_vis_queue.append(r)
        elif tier == "L2_Audio_Judge":
            checks[cid] = pack_check(r, "V", "pending_native_audio", "U", {}, "awaiting_audio_judge")
            v_aud_queue.append(r)
        else:
            checks[cid] = pack_check(r, "V", "unknown_tier", "U", {}, f"unknown_tier:{tier}")

    summary = compute_task_summary(
        True, checks,
        num_turns=int(task.get("num_turns") or 1),
        is_inplace_multiturn=(int(task.get("num_turns") or 1) > 1 and task.get("op_family") != "G1"),
    )
    # Compute composite evidence SHA-256 covering final MP4 + all turn MP4s + task reference manifest (fixes G08/multi-turn cache collisions!)
    h_ev = hashlib.sha256()
    h_ev.update(b"v4.1:")
    h_ev.update((sha256_file(mp4_path) or "none").encode())
    nt = int(task.get("num_turns") or 1)
    if nt > 1 and run_dir is not None:
        for ti in range(1, nt + 1):
            tp = run_dir / f"turn{ti}.mp4"
            h_ev.update(f"|t{ti}:{sha256_file(tp) if tp.is_file() else 'MISSING'}".encode())
    tdir = v3_root / "tasks" / tid
    if tdir.is_dir():
        for fobj in (task.get("input_spec", {}).get("files") or []):
            fp = tdir / fobj["path"]
            if fp.is_file():
                st = fp.stat()
                h_ev.update(f"|ref:{fobj['path']}:{st.st_size}:{int(st.st_mtime)}".encode())
    evidence_sha = h_ev.hexdigest()

    return {
        "task_id": tid,
        "group": task.get("group") or tid[0],
        "mp4": str(mp4_path),
        "run_dir": str(run_dir) if run_dir else None,
        "sha256": evidence_sha,
        "mp4_sha256": sha256_file(mp4_path),
        "gate0": g0,
        "checks": {k: v.to_dict() for k, v in checks.items()},
        "summary": summary,
        "pending_vision": [c["cid"] for c in v_vis_queue],
        "pending_audio": [c["cid"] for c in v_aud_queue],
    }


def _recompute_entry_summary(entry: dict[str, Any], task: dict[str, Any]) -> None:
    checks: dict[str, CheckResult] = {}
    for cid, cd in entry["checks"].items():
        checks[cid] = CheckResult(
            cid=cd["cid"],
            role=cd["role"],
            level=cd["level"],
            channel=cd["channel"],
            req_group=cd["req_group"],
            z=cd["z"],
            declared_tier=cd["declared_tier"],
            actual_backend=cd["actual_backend"],
            backend_version=cd.get("backend_version", "4.0.0"),
            parents=list(cd.get("parents") or []),
            turn_id=int(cd.get("turn_id") or 1),
            metrics=dict(cd.get("metrics") or {}),
            evidence_dependencies=list(cd.get("evidence_dependencies") or []),
            note=str(cd.get("note") or ""),
        )
    entry["summary"] = compute_task_summary(
        bool(entry["gate0"]["passed"]),
        checks,
        num_turns=int(task.get("num_turns") or 1),
        is_inplace_multiturn=(int(task.get("num_turns") or 1) > 1 and task.get("op_family") != "G1"),
    )
    entry["checks"] = {k: v.to_dict() for k, v in checks.items()}


def run_batched_gpu_judges_v4(
    entries: list[dict[str, Any]],
    tasks: dict[str, dict[str, Any]],
    v3_root: Path,
    vision_model_ids: list[str],
    audio_model_id: str | None,
    cache_dir: Path,
) -> dict[str, Any]:
    """Run Vision Judge 1 -> Vision Judge 2 -> Native Audio Judge sequentially on 1x H100 (zero OOM!).
    Computes strict dual-family consensus & inter-judge agreement stats.
    """
    import torch  # type: ignore

    # Pre-build silent visual packs lazily per unique (tid, mp4)
    vis_items = [e for e in entries if e["gate0"]["passed"] and e.get("pending_vision")]
    raw_vis_by_model: dict[str, dict[int, dict[str, Any]]] = {}

    for m_id in vision_model_ids:
        if not vis_items:
            break
        raw_vis_by_model[m_id] = {}
        # Fast-path: read disk cache first without loading GPU weights or rebuilding evidence packs
        uncached: list[tuple[int, dict[str, Any], list[dict[str, Any]]]] = []
        for idx, entry in enumerate(vis_items):
            tid = entry["task_id"]
            task = tasks[tid]
            req_map = {r["cid"]: r for r in task["requirements"]}
            req_map["CRAFT_VISUAL_INTEGRITY"] = CRAFT_VISUAL_CLAUSE
            clauses = [req_map[c] for c in entry["pending_vision"] if c in req_map]
            cp = SilentVisionJudgeV4.make_cache_path(cache_dir, m_id, tid, entry["sha256"], clauses)
            loaded = None
            if cp and cp.is_file():
                try:
                    loaded = json.loads(cp.read_text(encoding="utf-8"))
                except Exception:
                    loaded = None
            if loaded is not None:
                raw_vis_by_model[m_id][idx] = loaded
            else:
                uncached.append((idx, entry, clauses))

        if not uncached:
            print(f"  [VISION {m_id}] {len(vis_items)}/{len(vis_items)} ALL FROM CACHE (0 GPU calls!)", flush=True)
            continue

        print(f"  [VISION {m_id}] cache_hits={len(vis_items)-len(uncached)}/{len(vis_items)}, running GPU on {len(uncached)} items", flush=True)
        vj = SilentVisionJudgeV4(m_id, cache_dir=cache_dir)
        try:
            for k_u, (idx, entry, clauses) in enumerate(uncached):
                tid = entry["task_id"]
                task = tasks[tid]
                mp4_p = Path(entry["mp4"])
                rdir = Path(entry["run_dir"]) if entry.get("run_dir") else None
                pack = build_v4_evidence_pack(task, mp4_p, v3_root, run_dir=rdir)
                res = vj.judge_pack(task, pack, clauses, entry["sha256"])
                raw_vis_by_model[m_id][idx] = res
                if (k_u + 1) % 20 == 0 or (k_u + 1) == len(uncached):
                    print(f"  [VISION {m_id}] {k_u+1}/{len(uncached)} uncached done", flush=True)
        finally:
            del vj
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Merge dual-family vision consensus (strict cross-family requirement)
    agree_n = total_pairs = both_decided = 0
    if vis_items and vision_model_ids:
        if len(vision_model_ids) < 2 or vision_model_ids[0] == vision_model_ids[1]:
            print("  [WARN] Dual-family vision consensus requires 2 distinct models; single model yields U on all clauses unless identical!", flush=True)
        m1 = vision_model_ids[0]
        m2 = vision_model_ids[1] if len(vision_model_ids) >= 2 else vision_model_ids[0]
        for idx, entry in enumerate(vis_items):
            tid = entry["task_id"]
            r1_map = (raw_vis_by_model[m1].get(idx) or {}).get("clauses") or {}
            r2_map = (raw_vis_by_model[m2].get(idx) or {}).get("clauses") or {}
            for cid in entry["pending_vision"]:
                c1 = r1_map.get(cid) or {}
                c2 = r2_map.get(cid) or {}
                v1 = str(c1.get("verdict") or "U") if isinstance(c1, dict) else str(c1)
                e1 = str(c1.get("evidence") or "") if isinstance(c1, dict) else ""
                v2 = str(c2.get("verdict") or "U") if isinstance(c2, dict) else str(c2)
                e2 = str(c2.get("evidence") or "") if isinstance(c2, dict) else ""
                total_pairs += 1
                if v1.upper() in ("PASS", "FAIL") and v2.upper() in ("PASS", "FAIL"):
                    both_decided += 1
                    if v1.upper() == v2.upper():
                        agree_n += 1
                z_cons, note_cons = strict_dual_consensus(v1, e1, v2, e2, require_citation=True)
                ck = entry["checks"][cid]
                ck["z"] = z_cons
                ck["actual_backend"] = f"dual_vision:{m1}+{m2}" if m1 != m2 else f"single_vision:{m1}"
                ck["metrics"] = {"j1": v1, "j2": v2, "e1": e1[:120], "e2": e2[:120]}
                ck["note"] = note_cons
            _recompute_entry_summary(entry, tasks[tid])

    # Native Audio Judge pass (v4.1 default: audio_model_id=None / "human_pending" marks subjective audio as pending_human_stereo!)
    aud_items = [e for e in entries if e["gate0"]["passed"] and e.get("pending_audio")]
    if aud_items and (not audio_model_id or str(audio_model_id).lower() in ("none", "human", "human_pending", "skip")):
        for entry in aud_items:
            tid = entry["task_id"]
            for cid in entry["pending_audio"]:
                ck = entry["checks"][cid]
                ck["z"] = "U"
                ck["actual_backend"] = "pending_human_stereo"
                ck["note"] = "pending_human_stereo_adjudication (stereo subjective audio reserved for blinded human review)"
            _recompute_entry_summary(entry, tasks[tid])
        print(f"  [AUDIO] Marked {len(aud_items)} audio-bearing items as pending_human_stereo (zero mono-VLM distortion)", flush=True)
    elif aud_items and audio_model_id:
        cached_aud: dict[int, dict[str, Any]] = {}
        uncached_aud: list[tuple[int, dict[str, Any], list[dict[str, Any]]]] = []
        for idx, entry in enumerate(aud_items):
            tid = entry["task_id"]
            task = tasks[tid]
            req_map = {r["cid"]: r for r in task["requirements"]}
            clauses = [req_map[c] for c in entry["pending_audio"] if c in req_map]
            cp = NativeAudioJudgeV4.make_cache_path(cache_dir, audio_model_id, tid, entry["sha256"], clauses)
            loaded = None
            if cp and cp.is_file():
                try:
                    loaded = json.loads(cp.read_text(encoding="utf-8"))
                except Exception:
                    loaded = None
            if loaded is not None:
                cached_aud[idx] = loaded
            else:
                uncached_aud.append((idx, entry, clauses))

        if uncached_aud:
            print(f"  [AUDIO {audio_model_id}] cache_hits={len(cached_aud)}/{len(aud_items)}, running GPU on {len(uncached_aud)} items", flush=True)
            aj = NativeAudioJudgeV4(audio_model_id, cache_dir=cache_dir)
            try:
                for k_u, (idx, entry, clauses) in enumerate(uncached_aud):
                    tid = entry["task_id"]
                    task = tasks[tid]
                    cached_aud[idx] = aj.judge_clauses(task, Path(entry["mp4"]), clauses, entry["sha256"])
                    print(f"  [AUDIO {audio_model_id}] {k_u+1}/{len(uncached_aud)} ({tid}) done", flush=True)
            finally:
                del aj
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        else:
            print(f"  [AUDIO {audio_model_id}] {len(aud_items)}/{len(aud_items)} ALL FROM CACHE (0 GPU calls!)", flush=True)

        for idx, entry in enumerate(aud_items):
            tid = entry["task_id"]
            task = tasks[tid]
            res = cached_aud.get(idx) or {}
            for cid in entry["pending_audio"]:
                pair = res.get(cid) or {"pass1": ("U", ""), "pass2": ("U", "")}
                v1, e1 = pair["pass1"]
                v2, e2 = pair["pass2"]
                z_cons, note_cons = strict_dual_consensus(v1, e1, v2, e2, require_citation=False)
                ck = entry["checks"][cid]
                ck["z"] = z_cons
                ck["actual_backend"] = f"native_audio:{audio_model_id}"
                ck["metrics"] = {"p1": v1, "p2": v2, "e1": e1[:120], "e2": e2[:120]}
                ck["note"] = note_cons
            _recompute_entry_summary(entry, task)

    return {
        "vision_models": vision_model_ids,
        "audio_model": audio_model_id,
        "vision_clause_pairs": total_pairs,
        "vision_both_decided": both_decided,
        "vision_inter_judge_agree_pct": round(100.0 * agree_n / max(1, both_decided), 2) if both_decided else None,
    }
