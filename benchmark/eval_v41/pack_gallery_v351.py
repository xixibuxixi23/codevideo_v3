#!/usr/bin/env python3
"""Parallel Web-Gallery + Scrubbed Codebase Packer for CodeVideo-162 v3.5.1 (GitHub Pages Release).
Runs on a 32-core cw cpu_short node (~2-3 minutes):
  1. Transcodes ONLY delta videos + posters (all 4 API models + 25 Astra + 27 Opus = ~578 videos)
     into crisp web H.264 (<= 640px wide, CRF 28, faststart, yuv420p, stereo AAC 64k).
  2. Builds fresh web previews for the 25 updated/added tasks' inputs/.
  3. Builds complete 6-model x 162-task manifest_v351.json with full eval_v4.1 per-task & leaderboard metrics.
  4. Builds scrubbed code_bundle.tar.gz (blueprint, eval_v41, runner, repair_scripts, results) with ZERO secrets/gt_heldout.
  5. Packs media into ~25 MB numbered chunks + SHA-256 manifest for ultra-reliable resumable download!
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Any

V351 = Path("<CODEVIDEO_V351_ROOT>")
RENV_BIN = Path("<RENDER_ENV>/bin")
FFMPEG = str(RENV_BIN / "ffmpeg")
FFPROBE = str(RENV_BIN / "ffprobe")

OUT = V351 / "gallery_pkg"
MEDIA_OUT = OUT / "media"
CHUNKS_OUT = OUT / "chunks"

MODELS = [
    "gpt-6.3-astra",
    "claude-opus-5.6",
    "claude-sonnet-5.6",
    "gpt-5.6-luna",
    "kimi-k3.1-pro",
    "gemini-4-neon",
]

NEED_ASTRA = {
    "B03", "C03", "C04", "C07", "C10", "D02", "D03", "D05", "D07", "D10",
    "D11", "D12", "D13", "D17", "D18", "E05", "E10", "E12", "F07", "F08",
    "F09", "F10", "H02", "H18", "J16",
}
NEED_OPUS = NEED_ASTRA | {"C18", "G11"}
NEED_INPUTS = set(NEED_ASTRA)

SECRET_RE = re.compile(r"(sk-[A-Za-z0-9_\-]{14,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,})")


def scrub_text(txt: str) -> str:
    txt = txt.replace("<CODEVIDEO_V351_ROOT>", "<CODEVIDEO_V351_ROOT>")
    txt = txt.replace("<CODEVIDEO_V351_ROOT>", "<CODEVIDEO_V351_ROOT>")
    txt = txt.replace("<CODEVIDEO_V3_ROOT>", "<CODEVIDEO_V3_ROOT>")
    txt = txt.replace("<EVAL_CACHE_ROOT>", "<EVAL_CACHE_ROOT>")
    txt = txt.replace("<RENDER_ENV>", "<RENDER_ENV>")
    txt = txt.replace("<WORKSPACE_ROOT>", "<WORKSPACE_ROOT>")
    txt = txt.replace("<HOME>", "<HOME>")
    txt = txt.replace("https://<OPENAI_COMPAT_GATEWAY>/v1", "https://<OPENAI_COMPAT_GATEWAY>/v1")
    txt = txt.replace("<OPENAI_COMPAT_GATEWAY>", "<OPENAI_COMPAT_GATEWAY>")
    txt = SECRET_RE.sub("<REDACTED_SECRET>", txt)
    return txt


def ffprobe_video(mp4: Path) -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [FFPROBE, "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height,r_frame_rate",
             "-of", "json", str(mp4)],
            stderr=subprocess.DEVNULL, timeout=15,
        ).decode("utf-8", "replace")
        d = json.loads(out)
        dur = float((d.get("format") or {}).get("duration") or 0.0)
        w = h = 0
        fps = 0.0
        has_aud = False
        for s in d.get("streams") or []:
            if s.get("codec_type") == "video" and w == 0:
                w = int(s.get("width") or 0)
                h = int(s.get("height") or 0)
                fr = str(s.get("r_frame_rate") or "0/1")
                if "/" in fr:
                    a, b = fr.split("/", 1)
                    fps = round(float(a) / max(1.0, float(b)), 2)
                else:
                    fps = round(float(fr), 2)
            elif s.get("codec_type") == "audio":
                has_aud = True
        return {"duration": round(dur, 2), "width": w, "height": h, "fps": fps, "has_audio": has_aud}
    except Exception:
        return {}


def transcode_one(args: tuple[str, str, Path, Path, Path]) -> tuple[str, str, bool, float, dict[str, Any]]:
    model, tid, src, dst_mp4, dst_jpg = args
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    dst_jpg.parent.mkdir(parents=True, exist_ok=True)
    probe = ffprobe_video(src)
    has_aud = bool(probe.get("has_audio"))
    # Target crisp web playback (~200-350 KB typical, stereo audio preserved when present)
    cmd = [
        FFMPEG, "-y", "-v", "error", "-i", str(src),
        "-vf", "scale='min(640,iw)':-2:flags=lanczos",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
        "-maxrate", "650k", "-bufsize", "1300k",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    ]
    if has_aud:
        cmd += ["-c:a", "aac", "-b:a", "64k", "-ac", "2"]
    else:
        cmd += ["-an"]
    cmd.append(str(dst_mp4))
    try:
        subprocess.run(cmd, check=True, timeout=90, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # Extract poster JPG at ~15% duration
        seek_t = min(1.5, max(0.0, float(probe.get("duration") or 2.0) * 0.15))
        subprocess.run(
            [FFMPEG, "-y", "-v", "error", "-ss", f"{seek_t:.2f}", "-i", str(dst_mp4),
             "-frames:v", "1", "-q:v", "5", str(dst_jpg)],
            check=False, timeout=20, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        kb = round(dst_mp4.stat().st_size / 1024.0, 1)
        return model, tid, True, kb, probe
    except Exception:
        return model, tid, False, 0.0, probe


def build_input_previews(tid: str) -> list[dict[str, str]]:
    tdir = V351 / "tasks" / tid
    if not tdir.exists():
        return []
    out_in = MEDIA_OUT / "inputs" / tid
    out_in.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, str]] = []
    # Find primary visual/video/audio inputs (skip gt/hidden/huge zips)
    cands: list[Path] = []
    for p in sorted(tdir.iterdir()):
        if p.name.startswith(".") or p.name.startswith("gt_"):
            continue
        if p.is_file() and p.suffix.lower() in (".mp4", ".mov", ".webm", ".mkv", ".png", ".jpg", ".jpeg", ".wav"):
            cands.append(p)
        elif p.is_dir() and p.name in ("viewer", "studio_kit"):
            for sp in sorted(p.iterdir()):
                if sp.is_file() and sp.suffix.lower() in (".png", ".jpg", ".mp4"):
                    cands.append(sp)
                    if len(cands) >= 4:
                        break
    idx = 0
    for p in cands[:4]:
        ext = p.suffix.lower()
        stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", p.stem)[:32]
        if ext in (".png", ".jpg", ".jpeg"):
            dst = out_in / f"{idx:02d}_{stem}.jpg"
            subprocess.run(
                [FFMPEG, "-y", "-v", "error", "-i", str(p), "-vf", "scale='min(640,iw)':-2", "-q:v", "4", str(dst)],
                check=False, timeout=20, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            if dst.is_file() and dst.stat().st_size > 0:
                items.append({"type": "image", "name": p.name, "src": f"inputs/{tid}/{dst.name}"})
                idx += 1
        elif ext in (".mp4", ".mov", ".webm", ".mkv"):
            dst_v = out_in / f"{idx:02d}_{stem}.mp4"
            dst_j = out_in / f"{idx:02d}_{stem}.jpg"
            pr = ffprobe_video(p)
            cmd = [
                FFMPEG, "-y", "-v", "error", "-i", str(p),
                "-t", "12", "-vf", "scale='min(540,iw)':-2",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "29",
                "-maxrate", "550k", "-bufsize", "1100k",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            ]
            cmd += (["-c:a", "aac", "-b:a", "64k", "-ac", "2"] if pr.get("has_audio") else ["-an"])
            cmd.append(str(dst_v))
            subprocess.run(cmd, check=False, timeout=60, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if dst_v.is_file() and dst_v.stat().st_size > 0:
                subprocess.run(
                    [FFMPEG, "-y", "-v", "error", "-ss", "0.5", "-i", str(dst_v), "-frames:v", "1", "-q:v", "5", str(dst_j)],
                    check=False, timeout=15, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                entry = {"type": "video", "name": p.name, "src": f"inputs/{tid}/{dst_v.name}"}
                if dst_j.is_file():
                    entry["poster"] = f"inputs/{tid}/{dst_j.name}"
                items.append(entry)
                idx += 1
        elif ext == ".wav":
            dst_a = out_in / f"{idx:02d}_{stem}.mp3"
            subprocess.run(
                [FFMPEG, "-y", "-v", "error", "-i", str(p), "-t", "15", "-c:a", "libmp3lame", "-b:a", "96k", str(dst_a)],
                check=False, timeout=20, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            if dst_a.is_file() and dst_a.stat().st_size > 0:
                items.append({"type": "audio", "name": p.name, "src": f"inputs/{tid}/{dst_a.name}"})
                idx += 1
    return items


def main() -> int:
    t0 = time.time()
    if OUT.exists():
        shutil.rmtree(OUT)
    MEDIA_OUT.mkdir(parents=True, exist_ok=True)
    CHUNKS_OUT.mkdir(parents=True, exist_ok=True)

    # 1. Load blueprint & all 6 eval_v4.1 reports + unified leaderboard
    bp_rows = [json.loads(l) for l in (V351 / "blueprint/tasks_162.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    unified = json.loads((V351 / "eval_v41_results/unified_v351/unified_v351_leaderboard.json").read_text(encoding="utf-8"))
    phys = json.loads((V351 / "eval_v41_results/unified_v351/native_physical_metrics.json").read_text(encoding="utf-8"))
    eval_reports: dict[str, dict[str, Any]] = {}
    for m in MODELS:
        d = json.loads((V351 / f"eval_v41_results/final_v41_{m}/eval_v41_full_report.json").read_text(encoding="utf-8"))
        eval_reports[m] = (d.get("results") or {}).get(m) or {}

    # 2. Schedule parallel transcode jobs for delta videos
    jobs: list[tuple[str, str, Path, Path, Path]] = []
    for m in MODELS:
        for r in bp_rows:
            tid = r["id"]
            if m == "gpt-6.3-astra" and tid not in NEED_ASTRA:
                continue
            if m == "claude-opus-5.6" and tid not in NEED_OPUS:
                continue
            src = V351 / "runs/v351_full" / m / tid / "output.mp4"
            if src.is_file() and src.stat().st_size > 1024:
                jobs.append((m, tid, src, MEDIA_OUT / "videos" / m / f"{tid}.mp4", MEDIA_OUT / "posters" / m / f"{tid}.jpg"))

    print(f"=== [1/4] TRANSCODING {len(jobs)} DELTA VIDEOS WITH 24 WORKERS ===", flush=True)
    web_info: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
    ok_cnt = fail_cnt = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        for idx, (m, tid, ok, kb, pr) in enumerate(ex.map(transcode_one, jobs), 1):
            if ok:
                ok_cnt += 1
                web_info[(m, tid)] = (kb, pr)
            else:
                fail_cnt += 1
            if idx % 100 == 0 or idx == len(jobs):
                print(f"  transcoded {idx}/{len(jobs)} (ok={ok_cnt}, fail={fail_cnt}) elapsed={time.time()-t0:.1f}s", flush=True)

    # 3. Build fresh input previews for the 25 repaired/added tasks
    print(f"=== [2/4] BUILDING {len(NEED_INPUTS)} UPDATED INPUT PREVIEWS ===", flush=True)
    new_inputs_map: dict[str, list[dict[str, str]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(build_input_previews, tid): tid for tid in sorted(NEED_INPUTS)}
        for f in concurrent.futures.as_completed(futs):
            tid = futs[f]
            new_inputs_map[tid] = f.result()

    # 4. Build comprehensive v3.5.1 manifest delta (eval + runs + metadata for all 162 tasks x 6 models)
    print("=== [3/4] BUILDING V3.5.1 MANIFEST & SCRUBBED CODE BUNDLE ===", flush=True)
    tasks_manifest: list[dict[str, Any]] = []
    for r in bp_rows:
        tid = r["id"]
        runs_obj: dict[str, Any] = {}
        for m in MODELS:
            ev = eval_reports[m].get(tid) or {}
            summ = ev.get("summary") or {}
            rdir = V351 / "runs/v351_full" / m / tid
            rj_p = rdir / "result.json"
            rj = json.loads(rj_p.read_text(encoding="utf-8")) if rj_p.is_file() else {}
            mp4_src = rdir / "output.mp4"
            has_vid = mp4_src.is_file() and mp4_src.stat().st_size > 1024
            kb, pr = web_info.get((m, tid), (None, None))
            if pr is None and has_vid:
                # For already-local Astra/Opus videos, grab probe quickly from result.json or ffprobe
                pr = rj.get("probe") or {}
            # Compact checks summary
            checks = ev.get("checks") or {}
            c_pass = c_fail = c_u = 0
            key_metrics: dict[str, Any] = {}
            for cid, ck in checks.items():
                if cid.startswith("CRAFT") or ck.get("role") == "aux":
                    continue
                z = ck.get("z_gated") if ck.get("z_gated") is not None else ck.get("z")
                if z == "U":
                    c_u += 1
                elif isinstance(z, (int, float)) and float(z) >= 1.0 - 1e-9:
                    c_pass += 1
                else:
                    c_fail += 1
                for mk, mv in (ck.get("metrics") or {}).items():
                    if isinstance(mv, (int, float)) and any(x in mk.lower() for x in ("psnr", "ssim", "delta_e", "ciede", "lufs", "snr", "onset_f1", "kendall", "snell")):
                        if len(key_metrics) < 3:
                            key_metrics[mk] = round(float(mv), 2)

            runs_obj[m] = {
                "status": "ok" if has_vid and rj.get("true_svr") else ("delivered" if has_vid else str(rj.get("failure_cause") or "failed")),
                "true_svr": bool(rj.get("true_svr")),
                "gate0_passed": bool((ev.get("gate0") or {}).get("passed")),
                "wall_s": round(float(ev.get("wall_s") or rj.get("wall_s") or 0.0), 1),
                "cost_usd": round(float(ev.get("cost_usd") or rj.get("real_cost_usd") or rj.get("cost_usd") or 0.0), 3),
                "resolved_lo": int(summ.get("resolved_lo") or 0),
                "resolved_hi": int(summ.get("resolved_hi") or 0),
                "cvs_lo": float(summ.get("cvs_lo") or 0.0),
                "cvs_hi": float(summ.get("cvs_hi") or 0.0),
                "A_pct": round(100.0 * float(summ.get("A_lo") or 0.0), 1),
                "P_pct": round(100.0 * float(summ.get("P_lo") or 0.0), 1),
                "u_rate": round(100.0 * float(summ.get("u_rate") or 0.0), 1),
                "clauses": {"pass": c_pass, "fail": c_fail, "u": c_u},
                "metrics": key_metrics,
                "probe": pr,
                "video": f"videos/{m}/{tid}.mp4" if has_vid else None,
                "poster": f"posters/{m}/{tid}.jpg" if has_vid else None,
                "web_kb": kb,
            }
        # Compact requirements list
        reqs = []
        for q in r.get("requirements") or []:
            reqs.append({
                "cid": q.get("cid"),
                "core": bool(q.get("is_core", True)),
                "tier": q.get("evidence_tier"),
                "text": q.get("statement") or q.get("text") or "",
            })
        tasks_manifest.append({
            "id": tid,
            "split": r.get("split"),
            "group": r.get("group"),
            "op_family": r.get("op_family"),
            "domain": r.get("domain"),
            "visual_medium": r.get("visual_medium"),
            "num_turns": int(r.get("num_turns") or 1),
            "has_audio": bool(r.get("has_audio")),
            "repaired_v351": tid in NEED_ASTRA,
            "title_en": r.get("title_en") or tid,
            "why_zh": r.get("why_zh") or "",
            "instruction_en": r.get("instruction_en") or "",
            "turns_en": r.get("turns_en") or [],
            "duration_policy": r.get("duration_policy") or "",
            "fps_policy": r.get("fps_policy") or "",
            "media_license": r.get("media_license") or "",
            "requirements": reqs,
            "new_inputs": new_inputs_map.get(tid),
            "runs": runs_obj,
        })

    # Compute pooled Dual-VLM agreement cleanly
    tot_d = tot_a = 0
    for m in MODELS:
        js = unified["dual_vlm_pooled"]["per_model"][m]
        d = int(js["vision_both_decided"])
        a = round(d * float(js["vision_inter_judge_agree_pct"]) / 100.0)
        tot_d += d
        tot_a += a

    manifest = {
        "schema": "codevideo-v3.5.1-gallery-eval-v4.1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "total_tasks": 162,
        "test_tasks": 135,
        "dev_tasks": 27,
        "models": unified["ranked_models_test135"],
        "dual_vlm_agreement": {"agree": tot_a, "decided": tot_d, "pct": round(100.0 * tot_a / max(1, tot_d), 2)},
        "leaderboard": {
            "ranked_models": unified["ranked_models_test135"],
            "aggregates": unified["aggregates"],
            "paired_vs_astra": unified["paired_vs_astra"],
            "taxonomy": unified["taxonomy"],
            "repaired_22_summary": unified["repaired_22_audit"]["per_model_summary"],
            "physical_summary": phys["summary_by_model"],
        },
        "tasks": tasks_manifest,
    }
    (OUT / "manifest_v351.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    # 5. Build scrubbed benchmark/ code bundle (ZERO secrets, ZERO gt_heldout)
    code_stage = OUT / "benchmark"
    for sub in ("blueprint", "eval_v41", "runner", "repair_scripts", "results"):
        (code_stage / sub).mkdir(parents=True, exist_ok=True)
    # Blueprint
    (code_stage / "blueprint/tasks_162.jsonl").write_text(
        scrub_text((V351 / "blueprint/tasks_162.jsonl").read_text(encoding="utf-8")), encoding="utf-8"
    )
    # eval_v41 (.py only)
    for p in sorted((V351 / "eval_v41").glob("*.py")):
        (code_stage / "eval_v41" / p.name).write_text(scrub_text(p.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")
    # runner (core .py/.sh scripts only, no .slurm/logs/keys)
    for fname in ("nvapi_agent.py", "run_v3_bare_oauth.py", "sweep_v3_oauth.py", "jobrun_v3.py", "sandbox_v3_oauth.sh"):
        p = V351 / "runner" / fname
        if p.is_file():
            (code_stage / "runner" / fname).write_text(scrub_text(p.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")
    # repair_scripts (.py only)
    for p in sorted((V351 / "repair_scripts").glob("*.py")):
        (code_stage / "repair_scripts" / p.name).write_text(scrub_text(p.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")
    # results (unified JSON/MD + physical JSON, NO sealed_key.json!)
    for fname in ("unified_v351_leaderboard.json", "native_physical_metrics.json", "UNIFIED_V351_LEADERBOARD.md"):
        p = V351 / "eval_v41_results/unified_v351" / fname
        if p.is_file():
            (code_stage / "results" / fname).write_text(scrub_text(p.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")

    code_tar = OUT / "code_and_manifest.tar.gz"
    with tarfile.open(code_tar, "w:gz") as tf:
        tf.add(code_stage, arcname="benchmark")
        tf.add(OUT / "manifest_v351.json", arcname="manifest_v351.json")

    # 6. Tar media (uncompressed tar — MP4/JPG are already compressed!) & split into 24 MB chunks!
    print("=== [4/4] PACKING MEDIA INTO 24MB CHUNKS WITH SHA-256 ===", flush=True)
    media_tar = OUT / "media_delta.tar"
    with tarfile.open(media_tar, "w") as tf:
        for sub in ("videos", "posters", "inputs"):
            p = MEDIA_OUT / sub
            if p.exists():
                tf.add(p, arcname=sub)

    chunk_sz = 24 * 1024 * 1024
    chunks_meta = []
    with open(media_tar, "rb") as f:
        idx = 0
        while True:
            buf = f.read(chunk_sz)
            if not buf:
                break
            cname = f"media_part_{idx:02d}.bin"
            cp = CHUNKS_OUT / cname
            cp.write_bytes(buf)
            chunks_meta.append({"name": cname, "bytes": len(buf), "sha256": hashlib.sha256(buf).hexdigest()})
            idx += 1

    # Also store code_and_manifest.tar.gz metadata
    code_bytes = code_tar.read_bytes()
    pkg_index = {
        "elapsed_s": round(time.time() - t0, 1),
        "transcoded_ok": ok_cnt,
        "transcoded_fail": fail_cnt,
        "media_tar_mb": round(media_tar.stat().st_size / 1024 / 1024, 2),
        "code_tar_kb": round(len(code_bytes) / 1024, 1),
        "code_tar_sha256": hashlib.sha256(code_bytes).hexdigest(),
        "n_chunks": len(chunks_meta),
        "chunks": chunks_meta,
    }
    (OUT / "pkg_index.json").write_text(json.dumps(pkg_index, indent=2), encoding="utf-8")
    media_tar.unlink()  # chunks hold the exact bytes
    print("PACK_DONE:", json.dumps({k: v for k, v in pkg_index.items() if k != "chunks"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
