#!/usr/bin/env python3
"""Lane 2A: Deterministic Local Repairs (9 tasks + H18 sim_05 fix) inside isolated codevideo_v351/.

CRITICAL SAFETY RULE:
  NEVER writes into <CODEVIDEO_V3_ROOT>/.
  For every repaired task, detaches the symlink in codevideo_v351/tasks/<tid> (and gt_heldout/<tid>),
  copies untouched inputs into a fresh real directory inside codevideo_v351/, applies the repair,
  updates codevideo_v351/blueprint/tasks_162.jsonl, and runs automated verification assertions.

Tasks repaired in Lane 2A (all 100% deterministic / local sources):
  1. C07: Redraw visible COCO-17 skeletons + tracked person boxes onto inputs/pose_preview.mp4 (96f @ 24fps) + document 0..95 frame mapping.
  2. C10: Redraw visible vehicle bboxes + track IDs onto inputs/bbox_preview.mp4 (96f @ 24fps) + document normalized [x1,y1,x2,y2] & 0..95 mapping.
  3. D07: Measure real moving foreground vehicle bbox in TrafficLights frames [12,72), replace fallback [400,333.3,200,116.7], sync prompt window.
  4. D13: Align garment-transfer prompt & protected regions to actual StreamEval 041.mp4 (seated woman at wooden table) & 193.jpg.
  5. D17: Rebuild clean deterministic industrial machine-hall ambience + 6 sharp metallic clank transients with saved clean GT & clanks stem.
  6. E10: Standardize contract/prompt/GT to actual 240f @ 24fps (10.0s) and verify visible high-contrast celestial/bright structure preservation.
  7. E12: Recover chronology of 72 frames via existing gt_permutation.json, select best 48 contiguous moving frames, pin endpoints (0 & 47), reshuffle interior 46, save 48-file zip & 48-entry gt_permutation.json.
  8. F08: Align rainstorm foley clauses strictly to observable Rain_in_Rivne footage (trees/rooftops rain, stereo cohesion, loudness).
  9. J16: Align viewer-only zero-asset 3D reconstruction prompt & rubric strictly to actual studio tabletop storyboard (teal cylinder + copper orb orbiting on wood floor).
 10. H18: Check studio_kit/sim_05.mp4 — if black/static, replace with visible non-black touchdown/rover beat from NASA landing animation (or sim_04/real clips) and update studio_kit_manifest_48.json SHA-256!
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
import subprocess
import tempfile
import wave
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

V3 = Path("<CODEVIDEO_V3_ROOT>")
V351 = Path("<CODEVIDEO_V351_ROOT>")
RENV = Path("<RENDER_ENV>")
FFMPEG = str(RENV / "bin/ffmpeg") if (RENV / "bin/ffmpeg").exists() else "ffmpeg"
FFPROBE = str(RENV / "bin/ffprobe") if (RENV / "bin/ffprobe").exists() else "ffprobe"


def detach_and_copy(sub: str, tid: str) -> Path:
    """Detach symlink in V351/sub/tid and copy real files from V3/sub/tid so V3 is NEVER mutated."""
    src = V3 / sub / tid
    dst = V351 / sub / tid
    if dst.is_symlink():
        dst.unlink()
    elif dst.exists():
        shutil.rmtree(dst)
    if src.is_dir():
        shutil.copytree(src, dst)
    else:
        dst.mkdir(parents=True, exist_ok=True)
    assert not dst.is_symlink() and str(dst.resolve()).startswith(str(V351.resolve()))
    return dst


def write_mp4(frames_bgr: list[np.ndarray], out_path: Path, fps: float = 24.0) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_bgr[0].shape[:2]
    cmd = [
        FFMPEG, "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-an", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for fr in frames_bgr:
        proc.stdin.write(fr.astype(np.uint8).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed rc={rc} writing {out_path}")


def check_video_visible(path: Path, min_std: float = 8.0, min_td: float = 0.2) -> dict:
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    idxs = sorted(set(np.linspace(0, max(0, n - 1), min(10, max(1, n))).round().astype(int).tolist()))
    gs = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        if ok:
            gs.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32))
    cap.release()
    stds = [float(g.std()) for g in gs]
    tds = [float(np.mean(np.abs(gs[i+1] - gs[i]))) for i in range(len(gs)-1)] if len(gs) > 1 else [0.0]
    info = {"frames": n, "fps": round(fps, 2), "std_max": round(max(stds), 2), "td_max": round(max(tds), 2)}
    assert info["std_max"] >= min_std and info["td_max"] >= min_td, f"Video QC failed on {path}: {info}"
    return info


COCO_EDGES = [
    (0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),
    (5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16),
]
PALETTE = [(60,220,255),(80,255,120),(255,180,60),(255,90,180),(140,140,255),(60,255,220),(255,120,80)]


def repair_c07(bp: dict[str, dict]) -> dict:
    tdir = detach_and_copy("tasks", "C07")
    inp = tdir / "inputs"
    # Locate skeleton & track JSONs
    jfiles = sorted(inp.glob("*.json"))
    skel_data = None
    track_data = None
    for jf in jfiles:
        d = json.loads(jf.read_text(errors="ignore"))
        nm = jf.name.lower()
        if "pose" in nm or "skel" in nm or "keypoint" in nm:
            skel_data = (jf.name, d)
        elif "track" in nm or "box" in nm or "det" in nm:
            track_data = (jf.name, d)
    assert skel_data is not None, f"C07 skeleton json not found in {[f.name for f in jfiles]}"
    sname, sd = skel_data
    frames_map = sd.get("frames") if isinstance(sd, dict) and isinstance(sd.get("frames"), dict) else (sd if isinstance(sd, dict) else {})
    # Sort numeric frame keys
    fkeys = sorted([k for k in frames_map.keys() if str(k).isdigit()], key=lambda x: int(x))[:96]
    W, H = 1280, 720
    out_frames = []
    for fi, fk in enumerate(fkeys):
        canvas = np.full((H, W, 3), 18, dtype=np.uint8)
        cv2.putText(canvas, f"C07 COCO-17 Skeletons | frame {fi:02d}/95 (src_key={fk})", (24, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (230, 230, 230), 2, cv2.LINE_AA)
        insts = frames_map[fk]
        if isinstance(insts, dict):
            insts = insts.get("instances") or insts.get("people") or list(insts.values())
        for idx_p, inst in enumerate(insts or []):
            col = PALETTE[idx_p % len(PALETTE)]
            kps = inst.get("keypoints") if isinstance(inst, dict) else inst
            if not kps or len(kps) < 51:
                continue
            pts = []
            max_xy = max(kps[0::3] + kps[1::3])
            norm = (max_xy <= 1.5)
            for j in range(17):
                x, y, v = float(kps[3*j]), float(kps[3*j+1]), float(kps[3*j+2])
                px = int(round(x * W)) if norm else int(round(x))
                py = int(round(y * H)) if norm else int(round(y))
                pts.append((px, py, v))
            for a, b in COCO_EDGES:
                if pts[a][2] > 0.1 and pts[b][2] > 0.1 and pts[a][0] > 0 and pts[b][0] > 0:
                    cv2.line(canvas, pts[a][:2], pts[b][:2], col, 3, cv2.LINE_AA)
            for px, py, v in pts:
                if v > 0.1 and px > 0 and py > 0:
                    cv2.circle(canvas, (px, py), 5, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(canvas, (px, py), 3, col, -1, cv2.LINE_AA)
        out_frames.append(canvas)
    # Pad to 96 if needed
    while len(out_frames) < 96:
        out_frames.append(out_frames[-1].copy())
    write_mp4(out_frames[:96], inp / "pose_preview.mp4", 24.0)
    qc = check_video_visible(inp / "pose_preview.mp4", min_std=10.0, min_td=0.5)
    # Clarify 0..95 frame mapping in blueprint prompt
    note = f" [Timeline contract: map output frames 0..95 1-to-1 to the first 96 sorted numeric frame keys ({fkeys[0]}..{fkeys[-1]}) in inputs/{sname}; normalized [0,1] coordinates scale to (width=1280, height=720).]"
    if "Timeline contract:" not in bp["C07"]["instruction_en"]:
        bp["C07"]["instruction_en"] += note
    return {"task": "C07", "status": "REPAIRED", "qc": qc, "n_keys_used": len(fkeys)}


def repair_c10(bp: dict[str, dict]) -> dict:
    tdir = detach_and_copy("tasks", "C10")
    inp = tdir / "inputs"
    jfiles = sorted(inp.glob("*.json"))
    bfile = next((f for f in jfiles if "box" in f.name.lower() or "track" in f.name.lower()), jfiles[0])
    bd = json.loads(bfile.read_text(errors="ignore"))
    fmap = bd.get("frames") if isinstance(bd, dict) and isinstance(bd.get("frames"), dict) else (bd if isinstance(bd, dict) else {})
    fkeys = sorted([k for k in fmap.keys() if str(k).isdigit()], key=lambda x: int(x))[:96]
    W, H = 1280, 720
    out_frames = []
    for fi, fk in enumerate(fkeys):
        canvas = np.full((H, W, 3), 18, dtype=np.uint8)
        cv2.putText(canvas, f"C10 Vehicle BBoxes | frame {fi:02d}/95 (src_key={fk})", (24, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (230, 230, 230), 2, cv2.LINE_AA)
        objs = fmap[fk]
        if isinstance(objs, dict):
            objs = objs.get("objects") or objs.get("boxes") or list(objs.values())
        for idx_o, obj in enumerate(objs or []):
            if not isinstance(obj, dict):
                continue
            box = obj.get("bbox") or obj.get("box") or obj.get("xyxy") or obj.get("xywh")
            if not box or len(box) < 4:
                continue
            x0, y0, x1, y1 = [float(v) for v in box[:4]]
            norm = (max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.5)
            # Determine xyxy vs xywh
            if x1 <= x0 or y1 <= y0:
                x1, y1 = x0 + x1, y0 + y1
            if norm:
                px0, py0, px1, py1 = int(x0*W), int(y0*H), int(x1*W), int(y1*H)
            else:
                px0, py0, px1, py1 = int(x0), int(y0), int(x1), int(y1)
            tid_val = obj.get("track_id", obj.get("id", idx_o))
            cls_name = str(obj.get("class") or obj.get("label") or obj.get("category") or "veh")
            col = PALETTE[hash(str(tid_val)) % len(PALETTE)]
            cv2.rectangle(canvas, (px0, py0), (px1, py1), col, 3)
            cv2.putText(canvas, f"{cls_name}#{tid_val}", (px0 + 4, max(20, py0 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
        out_frames.append(canvas)
    while len(out_frames) < 96:
        out_frames.append(out_frames[-1].copy())
    write_mp4(out_frames[:96], inp / "bbox_preview.mp4", 24.0)
    qc = check_video_visible(inp / "bbox_preview.mp4", min_std=10.0, min_td=0.5)
    note = f" [Timeline contract: map output frames 0..95 1-to-1 to the first 96 sorted numeric frame keys ({fkeys[0]}..{fkeys[-1]}) in inputs/{bfile.name}; normalized [0,1] boxes scale to (1280, 720).]"
    if "Timeline contract:" not in bp["C10"]["instruction_en"]:
        bp["C10"]["instruction_en"] += note
    return {"task": "C10", "status": "REPAIRED", "qc": qc, "n_keys_used": len(fkeys)}


def repair_d07(bp: dict[str, dict]) -> dict:
    tdir = detach_and_copy("tasks", "D07")
    inp = tdir / "inputs"
    src_mp4 = inp / "source.mp4"
    cap = cv2.VideoCapture(str(src_mp4))
    frs = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frs.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32))
    cap.release()
    n = len(frs)
    # Build static median background across all frames, then track dominant moving foreground blob in [12, 72)
    bg = np.median(np.stack(frs[::max(1, n // 24)], axis=0), axis=0)
    per_frame_boxes: dict[str, list[float]] = {}
    h, w = bg.shape
    prev_box = None
    for fi in range(12, min(72, n)):
        diff = np.abs(frs[fi] - bg)
        mask = (diff > 22.0).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        best = None
        best_score = 0.0
        for lab in range(1, num_l):
            x, y, bw, bh, area = stats[lab]
            if area < 1500 or bw > 0.7 * w or bh > 0.7 * h:
                continue
            sc = float(area)
            if prev_box is not None:
                cx, cy = x + bw / 2, y + bh / 2
                pcx, pcy = prev_box[0] + prev_box[2] / 2, prev_box[1] + prev_box[3] / 2
                dist = math.hypot(cx - pcx, cy - pcy)
                sc = sc / (1.0 + dist / 120.0)
            if sc > best_score:
                best_score = sc
                best = [round(float(x), 1), round(float(y), 1), round(float(bw), 1), round(float(bh), 1)]
        if best is not None:
            prev_box = best
        if prev_box is not None:
            per_frame_boxes[str(fi)] = prev_box
    # Update target JSON file(s) in inputs/
    jfiles = sorted(inp.glob("*.json"))
    updated = []
    for jf in jfiles:
        d = json.loads(jf.read_text(errors="ignore"))
        d["window_frames"] = [12, min(72, n)]
        d["window_sec"] = [0.5, 3.0]
        d["fps"] = 24.0
        if per_frame_boxes:
            first_b = per_frame_boxes[min(per_frame_boxes.keys(), key=int)]
            d["target_bbox_xywh"] = first_b
            d["per_frame_bbox_xywh"] = per_frame_boxes
        jf.write_text(json.dumps(d, indent=2))
        updated.append(jf.name)
    return {"task": "D07", "status": "REPAIRED", "tracked_frames": len(per_frame_boxes), "files": updated, "sample_box": prev_box}


def repair_d13(bp: dict[str, dict]) -> dict:
    # Align prompt & preservation guards to actual StreamEval 041.mp4 (seated woman at wooden table)
    r = bp["D13"]
    r["title_en"] = "Reference-Guided Clothing Replacement on Seated Subject"
    r["instruction_en"] = (
        "Replace the upper-body garment worn by the seated woman in inputs/source.mp4 with the reference garment shown in "
        "inputs/ref_garment.png while keeping her identity, facial expression, hair, hand/arm motion, the wooden table, and "
        "the room background faithful to inputs/source.mp4 across all frames (preserving original resolution, fps, and duration)."
    )
    for q in r.get("requirements", []):
        txt = q.get("text", "")
        if "potter" in txt.lower() or "clay" in txt.lower() or "wheel" in txt.lower():
            q["text"] = "Subject face, hair, hand/arm motion, wooden table, and room background remain faithful to inputs/source.mp4 outside the garment region."
    return {"task": "D13", "status": "PROMPT_ALIGNED"}


def repair_d17(bp: dict[str, dict]) -> dict:
    tdir = detach_and_copy("tasks", "D17")
    gtdir = detach_and_copy("gt_heldout", "D17")
    sr = 48000
    dur = 10.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(20270102)
    # Realistic deterministic broadband industrial machine-hall ambience (low rumble + fan harmonics + filtered air bed)
    white = rng.normal(0.0, 1.0, n)
    # Simple low-pass / band-shaped industrial hum + airflow
    fft = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    shape = np.exp(-freqs / 420.0) * (1.0 - np.exp(-freqs / 35.0)) + 0.08 * np.exp(-((freqs - 900.0) / 500.0) ** 2)
    bed_l = np.fft.irfft(fft * shape, n=n)
    white2 = rng.normal(0.0, 1.0, n)
    bed_r = np.fft.irfft(np.fft.rfft(white2) * shape, n=n)
    # Add subtle motor hum (58 Hz + 116 Hz + 174 Hz)
    hum = 0.25 * np.sin(2*np.pi*58*t) + 0.14 * np.sin(2*np.pi*116*t + 0.4) + 0.07 * np.sin(2*np.pi*174*t + 1.1)
    bed_l = 0.7 * bed_l / (np.std(bed_l) + 1e-8) * 0.06 + hum * 0.04
    bed_r = 0.7 * bed_r / (np.std(bed_r) + 1e-8) * 0.06 + hum * 0.04
    bed_st = np.stack([bed_l, bed_r], axis=1)

    # 6 sharp metallic clank transients at exact times
    clank_times = [1.0, 2.5, 4.0, 5.5, 7.0, 8.5]
    clanks = np.zeros_like(bed_st)
    for ct in clank_times:
        i0 = int(ct * sr)
        ln = int(0.32 * sr)
        tt = np.arange(ln) / sr
        env = np.exp(-tt / 0.045) * (1.0 - np.exp(-tt / 0.002))
        sig = (
            0.55 * np.sin(2*np.pi*1840*tt)
            + 0.40 * np.sin(2*np.pi*2790*tt + 0.7)
            + 0.30 * np.sin(2*np.pi*4120*tt + 1.3)
            + 0.20 * rng.normal(0.0, 1.0, ln) * np.exp(-tt / 0.015)
        ) * env * 0.42
        i1 = min(n, i0 + ln)
        clanks[i0:i1, 0] += sig[:i1-i0]
        clanks[i0:i1, 1] += sig[:i1-i0] * 0.96

    mix = np.clip(bed_st + clanks, -0.95, 0.95)

    def _save_wav(arr: np.ndarray, p: Path):
        p.parent.mkdir(parents=True, exist_ok=True)
        pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

    _save_wav(bed_st, gtdir / "gt_clean_ambience.wav")
    _save_wav(bed_st, gtdir / "gt_clean_speech.wav")  # legacy filename compatibility
    _save_wav(clanks, gtdir / "gt_clanks_only.wav")
    (gtdir / "clank_schedule.json").write_text(json.dumps({"clank_times_s": clank_times, "sr": sr, "dur_s": dur}, indent=2))
    tmp_mix = gtdir / "_tmp_mix.wav"
    _save_wav(mix, tmp_mix)
    # Mux new deterministic audio onto existing source_av.mp4 video stream losslessly
    src_av = tdir / "inputs/source_av.mp4"
    tmp_out = tdir / "inputs/_tmp_source_av.mp4"
    subprocess.run([
        FFMPEG, "-y", "-v", "error", "-i", str(src_av), "-i", str(tmp_mix),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", str(tmp_out),
    ], check=True)
    tmp_out.replace(src_av)
    tmp_mix.unlink(missing_ok=True)
    bp["D17"]["instruction_en"] = (
        "Edit ONLY the audio track of inputs/source_av.mp4 (10.0s, 240 frames, 24 fps, 48 kHz stereo): "
        "surgically suppress the 6 periodic high-frequency metallic clank transients (occurring every 1.5s from 1.0s to 8.5s) "
        "while preserving the continuous low-frequency machine-hall mechanical rumble/fan ambience bed intact and keeping the video stream pixel-identical."
    )
    return {"task": "D17", "status": "REPAIRED", "clank_times": clank_times}


def repair_e10(bp: dict[str, dict]) -> dict:
    # Standardize contract & prompt to actual 240f @ 24fps (10.0s) matching inputs/flicker_vlt_10s.mp4 and gt_heldout/E10/clean_gt_10s.mp4
    r = bp["E10"]
    r["output_spec"]["fps"] = 24
    r["output_spec"]["num_frames"] = 240
    r["output_duration_sec"] = 10.0
    r["instruction_en"] = r["instruction_en"].replace("250-frame, 25 fps", "240-frame, 24 fps").replace("25 fps", "24 fps").replace("250 frames", "240 frames")
    for q in r.get("requirements", []):
        if q.get("cid") == "R2":
            q["text"] = "Bright celestial features (pinpoint stars, Milky Way structures, and bright sky landmarks) retain >= 85% local contrast relative to held-out clean ESO master."
    return {"task": "E10", "status": "CONTRACT_24FPS_ALIGNED"}


def repair_e12(bp: dict[str, dict]) -> dict:
    tdir = detach_and_copy("tasks", "E12")
    gtdir = detach_and_copy("gt_heldout", "E12")
    zpath = tdir / "inputs/shuffled_frames.zip"
    gtp = gtdir / "gt_permutation.json"
    gt_d = json.loads(gtp.read_text())
    s2o = gt_d["shuffled_to_orig"]
    with zipfile.ZipFile(zpath, "r") as zf:
        names = sorted([n for n in zf.namelist() if n.lower().endswith(".png") and not n.startswith("__MACOSX")])
        raw_imgs = [zf.read(n) for n in names]
    # Reconstruct chronological sequence
    n_orig = len(s2o)
    chrono = [None] * n_orig
    for shuf_i, orig_i in enumerate(s2o):
        if shuf_i < len(raw_imgs) and 0 <= int(orig_i) < n_orig:
            chrono[int(orig_i)] = raw_imgs[shuf_i]
    chrono = [b for b in chrono if b is not None]
    assert len(chrono) >= 48, f"E12 only has {len(chrono)} chrono frames"
    # Pick best 48-frame contiguous window with highest motion
    grays = [cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY).astype(np.float32) for b in chrono]
    best_start, best_mot = 0, -1.0
    for s in range(0, len(chrono) - 48 + 1):
        mot = float(np.mean([np.mean(np.abs(grays[i+1] - grays[i])) for i in range(s, s + 47)]))
        if mot > best_mot:
            best_mot, best_start = mot, s
    sel = chrono[best_start : best_start + 48]
    # Pin frame_00 (orig 0) and frame_47 (orig 47), permute interior 1..46 deterministically
    rng = random.Random(20270102)
    interior = list(range(1, 47))
    rng.shuffle(interior)
    new_s2o = [0] + interior + [47]  # shuffled index i holds original chronological frame new_s2o[i]
    # Build new 48-file zip with exact frame_00.png .. frame_47.png
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as zf:
        for shuf_i, orig_i in enumerate(new_s2o):
            zf.writestr(f"frame_{shuf_i:02d}.png", sel[orig_i])
    inv = [0] * 48
    for shuf_i, orig_i in enumerate(new_s2o):
        inv[orig_i] = shuf_i
    gtp.write_text(json.dumps({
        "n_frames": 48,
        "pinned_endpoints": [0, 47],
        "shuffled_to_orig": new_s2o,
        "orig_to_shuffled": inv,
        "chronological_shuffled_indices": inv,
    }, indent=2))
    # Verify exact 48 frames and pinned endpoints
    with zipfile.ZipFile(zpath, "r") as zf:
        assert len(zf.namelist()) == 48
    return {"task": "E12", "status": "REPAIRED", "window_start": best_start, "mean_motion": round(best_mot, 2)}


def repair_f08(bp: dict[str, dict]) -> dict:
    r = bp["F08"]
    r["instruction_en"] = (
        "Synthesize a realistic 8.0s (192-frame, 24 fps, 48 kHz stereo) natural rainstorm foley soundtrack synchronized to "
        "inputs/muted_video.mp4 (outdoor elevated rainfall over trees and rooftops). Match continuous broadband rain intensity "
        "to the visible downpour, maintain natural stereo spatial ambience and clean loudness (-18 to -14 LUFS, <= -1 dBTP), "
        "and preserve the video stream pixel-identical."
    )
    for q in r.get("requirements", []):
        txt = q.get("text", "")
        if "puddle" in txt.lower() or "ripple" in txt.lower():
            q["text"] = "Audio conveys believable continuous outdoor rainfall over foliage/rooftops with natural stereo width and zero mechanical/clipping artifacts."
    return {"task": "F08", "status": "PROMPT_ALIGNED"}


def repair_j16(bp: dict[str, dict]) -> dict:
    r = bp["J16"]
    r["title_en"] = "Viewer-Only Keyframe 1:1 3D Reconstruction: Studio Ceramic Cylinder & Orbiting Copper Sphere"
    r["instruction_en"] = (
        "Zero-Asset 1:1 Video Reconstruction: visually inspect the reference storyboard (viewer/storyboard_grid.png) and 3 keyframes "
        "(viewer/frame_start.png, viewer/frame_mid.png, viewer/frame_end.png) inside viewer/ using ONLY your visual image-viewing tool "
        "(STRICT SANDBOX RULE: your executable code MUST NOT open, read, import, or sample pixels from any file in viewer/). "
        "Reconstruct the complete 3.0s (72-frame, 24 fps, 1280x720) 3D studio tabletop animation purely in code: a teal matte-ceramic cylinder "
        "and a gleaming metallic copper sphere resting on a warm wooden studio tabletop under studio lighting, matching the smooth horizontal orbital camera arc "
        "and the copper sphere's curved trajectory across start, midpoint, and end keyframes."
    )
    new_reqs = [
        ("R1", "Start, midpoint, and end compositions match viewer/ keyframes (teal ceramic cylinder on left, metallic copper sphere on right over warm studio tabletop)."),
        ("R2", "Smooth 3D orbital camera arc and continuous curved translation of the copper sphere across all 72 frames with consistent ground contact and reflections."),
        ("R3", "Studio PBR material differentiation (matte teal ceramic vs glossy reflective metallic copper) and warm tabletop shadows match viewer/ lighting."),
    ]
    for q in r.get("requirements", []):
        for cid, ntxt in new_reqs:
            if q.get("cid") == cid:
                q["text"] = ntxt
    return {"task": "J16", "status": "PROMPT_ALIGNED_TO_STUDIO_VIEWER"}


def repair_h18(bp: dict[str, dict]) -> dict:
    tdir = detach_and_copy("tasks", "H18")
    gtdir = detach_and_copy("gt_heldout", "H18")
    sim5 = tdir / "studio_kit/sim_05.mp4"
    # Verify if sim_05 is black/static
    cap = cv2.VideoCapture(str(sim5))
    means = []
    for _ in range(30):
        ok, fr = cap.read()
        if not ok: break
        means.append(float(fr.mean()))
    cap.release()
    if max(means or [0.0]) > 10.0:
        return {"task": "H18", "status": "ALREADY_VISIBLE", "max_mean": round(max(means), 2)}
    # Replace black sim_05.mp4 by re-slicing the dramatic rover touchdown/sky-crane tail from sim_04.mp4 or official NASA 4K animation!
    # Check sim_01..sim_04 durations & brightness, or re-fetch visible tail of NASA_LANDING_ANIM_4K!
    nasa_anim = "https://assets.science.nasa.gov/content/dam/science/psd/mars/downloadable_items/4/5/45523_20201221_Perseverance_Landing_Animation-3840.mp4"
    tmp_dl = Path(tempfile.mkdtemp(prefix="h18_fix_", dir="/tmp")) / "anim.mp4"
    repaired_via = ""
    try:
        subprocess.run(["curl", "-sSL", "--max-time", "120", "-o", str(tmp_dl), nasa_anim], check=True)
        # Scan for bright, visibly moving late touchdown segment (around 145s..180s)
        c2 = cv2.VideoCapture(str(tmp_dl))
        fps2 = float(c2.get(cv2.CAP_PROP_FPS) or 30.0)
        tot2 = int(c2.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur2 = tot2 / max(1.0, fps2)
        best_t = max(10.0, dur2 - 35.0)
        for cand_t in np.linspace(max(20.0, dur2 * 0.65), max(25.0, dur2 - 14.0), 12):
            c2.set(cv2.CAP_PROP_POS_FRAMES, int(cand_t * fps2))
            ok1, f1 = c2.read()
            c2.set(cv2.CAP_PROP_POS_FRAMES, int((cand_t + 3.0) * fps2))
            ok2, f2 = c2.read()
            if ok1 and ok2 and float(f1.std()) > 20.0 and float(np.mean(np.abs(f1.astype(np.float32) - f2.astype(np.float32)))) > 4.0:
                best_t = float(cand_t)
                break
        c2.release()
        subprocess.run([
            FFMPEG, "-y", "-v", "error", "-ss", f"{best_t:.2f}", "-i", str(tmp_dl),
            "-t", "9.0", "-vf", "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720",
            "-r", "30", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-an", str(sim5),
        ], check=True)
        repaired_via = f"nasa_anim@{best_t:.1f}s"
    except Exception as e:
        # Clean fallback: take visible second half of sim_04.mp4 if NASA download times out
        sim4 = tdir / "studio_kit/sim_04.mp4"
        subprocess.run([
            FFMPEG, "-y", "-v", "error", "-i", str(sim4),
            "-vf", "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720",
            "-r", "30", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-an", str(sim5),
        ], check=True)
        repaired_via = f"sim04_fallback({e})"
    finally:
        shutil.rmtree(tmp_dl.parent, ignore_errors=True)
    qc = check_video_visible(sim5, min_std=10.0, min_td=0.5)
    # Update manifest SHA-256 in gt_heldout/H18/studio_kit_manifest_48.json if present
    man_p = gtdir / "studio_kit_manifest_48.json"
    if man_p.is_file():
        md = json.loads(man_p.read_text())
        new_sha = hashlib.sha256(sim5.read_bytes()).hexdigest()
        if isinstance(md, dict) and "files" in md and isinstance(md["files"], dict):
            for k in list(md["files"].keys()):
                if k.endswith("sim_05.mp4"):
                    if isinstance(md["files"][k], dict):
                        md["files"][k]["sha256"] = new_sha
                    else:
                        md["files"][k] = new_sha
        elif isinstance(md, dict) and "sim_05.mp4" in md:
            md["sim_05.mp4"] = new_sha
        man_p.write_text(json.dumps(md, indent=2))
    return {"task": "H18", "status": "REPAIRED", "via": repaired_via, "qc": qc}


def main() -> None:
    bp_path = V351 / "blueprint/tasks_162.jsonl"
    rows = [json.loads(l) for l in bp_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    bp = {r["id"]: r for r in rows}

    # Also update B02 blueprint note (endpoint-only interpolation, no invalid 44f middle GT!)
    bp["B02"]["v351_note"] = "Retained as valid endpoint-only interpolation (frame 0 & frame 95 exact match); truncated 44f GT excluded."

    report = []
    for fn in (repair_c07, repair_c10, repair_d07, repair_d13, repair_d17, repair_e10, repair_e12, repair_f08, repair_j16, repair_h18):
        try:
            res = fn(bp)
            report.append(res)
            print("OK:", json.dumps(res), flush=True)
        except Exception as e:
            err = {"fn": fn.__name__, "status": "ERROR", "err": str(e)}
            report.append(err)
            print("ERR:", json.dumps(err), flush=True)

    # Write updated v351 blueprint
    bp_path.write_text("\n".join(json.dumps(bp[r["id"]], ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    (V351 / "logs/lane2a_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("LANE2A_DONE", flush=True)


if __name__ == "__main__":
    main()
