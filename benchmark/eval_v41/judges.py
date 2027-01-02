"""Decoupled Dual-Family Vision Judges & Native Audio Judge for CodeVideo-Eval v4.

Design strictly enforces METRICS_V4_PROPOSAL.md §2.2, §2.3, §8.6:
  - Vision judges see ONLY silent frames: 8-frame timeline contact sheet + 3-frame consecutive
    motion window + 2x2 native 1:1 detail crops + side-by-side reference/source keyframes for edits.
    NEVER fed audio or spectrograms.
  - Audio judge (Qwen2.5-Omni-7B) consumes ONLY decoded raw WAV waveforms.
  - Blind-describe-first prompt + mandatory frame/timestamp citation (verdict without citation -> 'U').
  - Strict cross-family consensus: PASS+PASS -> 1.0, FAIL+FAIL -> 0.0, any disagreement or U -> 'U'.
  - SHA-256 disk caching per (judge_model, tid, video_sha256, clause_hash) for zero redundant GPU calls.
"""
from __future__ import annotations

import hashlib
import inspect
import io
import json
import math
import re
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .media_utils import FFMPEG, atomic_write_json, decode_video_rgb, decode_video_rgb_indexed

SYSTEM_VISION_V4 = (
    "You are an objective, strict, deterministic visual evaluator for CodeVideo-Eval v4. "
    "Examine ONLY the provided visual frames, motion windows, 1:1 detail crops, and reference frames (if any). "
    "Step 1: Briefly blind-describe what you actually see in the candidate frames (objects, motion, text, artifacts). "
    "Step 2: Judge each requirement clause strictly as PASS, FAIL, or U (only if genuinely unobservable). "
    "For EVERY clause verdict, you MUST cite specific visible frame numbers or timestamps (e.g., 'f=0, f=36' or '1.5s'). "
    "Output ONLY one valid JSON object matching the requested schema."
)

SYSTEM_AUDIO_V4 = (
    "You are an objective, strict native audio evaluator for CodeVideo-Eval v4. "
    "Listen ONLY to the provided audio waveform. "
    "First briefly describe what you hear (events, timbre, noise/clipping, speech, silence) with timestamps in seconds. "
    "Then judge each audio clause strictly as PASS, FAIL, or U, citing timestamps (e.g. '0.5s-2.0s'). "
    "Output ONLY one valid JSON object."
)

CRAFT_VISUAL_CLAUSE = {
    "cid": "CRAFT_VISUAL_INTEGRITY",
    "text": (
        "Visual craft integrity guard: primary subjects are coherent without severe unintended mesh "
        "interpenetration, floating detachment where ground/surface contact is required, catastrophic "
        "spatial corruption, or unreadable/clipped required text."
    ),
    "clause_role": "quality_aux",
    "is_core": False,
    "evidence_tier": "L2_Vision_DualVLM",
    "req_group": "CRAFT_AUX",
}


def extract_json_obj(txt: str) -> dict | None:
    s = re.sub(r"<think>.*?</think>", "", txt or "", flags=re.S)
    s = s.replace("<|begin_of_box|>", "").replace("<|end_of_box|>", "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    i, j = s.find("{"), s.rfind("}")
    if i >= 0 and j > i:
        try:
            return json.loads(s[i : j + 1])
        except Exception:
            pass
    return None


def has_evidence_citation(evidence: str) -> bool:
    """METRICS_V4_PROPOSAL §2.2: verdict without frame/timestamp/turn citation becomes U."""
    if not evidence or len(evidence.strip()) < 6:
        return False
    return bool(re.search(r"(f\s*=?\s*\d+|frame\s*\d+|\d+(?:\.\d+)?\s*s\b|turn\s*\d+|\b\d+:\d+\b|all\s+frames|throughout|first|last|mid)", evidence, re.I))


def strict_dual_consensus(v1: str, e1: str, v2: str, e2: str, require_citation: bool = True) -> tuple[float | str, str]:
    a, b = v1.strip().upper(), v2.strip().upper()
    if a in ("1", "PASS", "TRUE", "YES"):
        a = "PASS"
    elif a in ("0", "FAIL", "FALSE", "NO"):
        a = "FAIL"
    else:
        a = "U"
    if b in ("1", "PASS", "TRUE", "YES"):
        b = "PASS"
    elif b in ("0", "FAIL", "FALSE", "NO"):
        b = "FAIL"
    else:
        b = "U"
    if require_citation:
        if a != "U" and not has_evidence_citation(e1):
            a = "U"
        if b != "U" and not has_evidence_citation(e2):
            b = "U"
    if a == "PASS" and b == "PASS":
        return 1.0, f"J1=PASS({e1[:70]}) | J2=PASS({e2[:70]})"
    if a == "FAIL" and b == "FAIL":
        return 0.0, f"J1=FAIL({e1[:70]}) | J2=FAIL({e2[:70]})"
    return "U", f"J1={a}({e1[:60]}) vs J2={b}({e2[:60]})"


def _fit_letterbox(arr_rgb: np.ndarray, tw: int, th: int, bg: tuple[int, int, int] = (14, 14, 18)) -> Image.Image:
    """Resize RGB array preserving exact aspect ratio (letterbox portrait/square frames cleanly)."""
    h, w = arr_rgb.shape[:2]
    if h <= 0 or w <= 0:
        return Image.new("RGB", (tw, th), bg)
    scale = min(tw / float(w), th / float(h))
    nw, nh = max(2, int(round(w * scale))), max(2, int(round(h * scale)))
    rs = cv2.resize(arr_rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    canvas = Image.new("RGB", (tw, th), bg)
    canvas.paste(Image.fromarray(rs), ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def _extract_event_indices(task: dict[str, Any], fps: float, total_frames: int) -> list[int]:
    """Extract explicit target timestamps / frame numbers from task instruction & requirements."""
    if total_frames <= 0:
        return []
    blob = str(task.get("instruction_en") or "") + " " + " ".join(
        str(r.get("text") or "") for r in (task.get("requirements") or [])
    )
    picks: set[int] = set()
    # Explicit frame indices: e.g. 'frame 43', 'f=43', 'frames 42-45'
    for m in re.finditer(r"(?:frame|frames|f\s*=)\s*(\d{1,4})(?:\s*[-–to]+\s*(\d{1,4}))?", blob, re.I):
        f0 = int(m.group(1))
        if 0 <= f0 < total_frames:
            picks.add(f0)
        if m.group(2):
            f1 = int(m.group(2))
            if 0 <= f1 < total_frames:
                picks.add((f0 + f1) // 2)
    # Explicit timestamps in seconds: e.g. '1.79s', '2.5 s', '0.5-3.0s'
    dur = total_frames / max(1.0, fps)
    for m in re.finditer(r"\b(\d+(?:\.\d+)?)\s*(?:s|sec|seconds)\b", blob, re.I):
        t = float(m.group(1))
        if 0.05 <= t <= dur + 0.05:
            fi = max(0, min(total_frames - 1, int(round(t * fps))))
            picks.add(fi)
    # Return up to 4 well-spaced event anchor frames (preferring interior events over 0 / end)
    interior = sorted(i for i in picks if 2 <= i <= total_frames - 3)
    return interior[:4]


def _colorize_depth_with_holes(dm: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Render depth map with global temporal normalization and vivid magenta mask for invalid zero holes."""
    arr = dm.astype(np.float32)
    valid = np.isfinite(arr) & (arr > 0)
    norm = np.clip((arr - vmin) / max(1e-6, vmax - vmin), 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb[~valid] = np.array([220, 40, 200], dtype=np.uint8)  # unmistakable magenta for sensor holes
    return rgb


def _colorize_panoptic(pm: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(42)
    mx = int(min(65535, max(255, int(np.max(pm)) + 1)))
    lut = rng.integers(35, 245, size=(mx + 1, 3), dtype=np.uint8)
    lut[0] = [20, 20, 28]
    return lut[np.clip(pm.astype(np.int64), 0, mx)]


def _load_structured_refs(task: dict[str, Any], v3_root: Path, max_refs: int = 8) -> list[tuple[str, np.ndarray]]:
    """Load visual reference tiles from PNG/JPG, MP4, NPZ (depth/panoptic), ZIP (depth/frames), and viewer/."""
    tdir = v3_root / "tasks" / task["id"]
    ref_imgs: list[tuple[str, np.ndarray]] = []
    seen_paths: set[str] = set()

    def _add_file(rp: str, p: Path) -> None:
        if len(ref_imgs) >= max_refs or str(p) in seen_paths or not p.is_file():
            return
        seen_paths.add(str(p))
        suf = p.suffix.lower()
        if suf in (".png", ".jpg", ".jpeg", ".webp"):
            bgr = cv2.imread(str(p))
            if bgr is not None:
                ref_imgs.append((rp, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        elif suf == ".mp4":
            sub, idxs, fps_r, _ = decode_video_rgb_indexed(p, max_frames=3)
            for fr, orig_i in zip(sub, idxs):
                if len(ref_imgs) >= max_refs:
                    break
                ref_imgs.append((f"{Path(rp).name} f={orig_i}", fr))
        elif suf == ".npz":
            try:
                z = np.load(str(p))
                arr = z[z.files[0]]
                if arr.ndim == 3 and len(arr) > 0:
                    picks = np.linspace(0, len(arr) - 1, min(3, len(arr))).round().astype(int).tolist()
                    if "panoptic" in p.name.lower() or "inst" in p.name.lower():
                        for pi in picks:
                            if len(ref_imgs) < max_refs:
                                ref_imgs.append((f"{p.name}[{pi}]", _colorize_panoptic(arr[pi])))
                    else:
                        valid_vals = arr[(arr > 0) & np.isfinite(arr)]
                        vmin = float(np.percentile(valid_vals, 2)) if len(valid_vals) else 0.0
                        vmax = float(np.percentile(valid_vals, 98)) if len(valid_vals) else 1.0
                        for pi in picks:
                            if len(ref_imgs) < max_refs:
                                ref_imgs.append((f"{p.name}[{pi}]", _colorize_depth_with_holes(arr[pi], vmin, vmax)))
            except Exception:
                pass
        elif suf == ".zip":
            try:
                with zipfile.ZipFile(p, "r") as zf:
                    names = sorted(n for n in zf.namelist() if n.lower().endswith((".png", ".jpg", ".npy")) and not n.startswith("__MACOSX"))
                    if names:
                        picks = np.linspace(0, len(names) - 1, min(3, len(names))).round().astype(int).tolist()
                        is_depth = "depth" in p.name.lower()
                        raw_arrs = []
                        for pi in picks:
                            raw = zf.read(names[pi])
                            arr = np.load(io.BytesIO(raw)) if names[pi].lower().endswith(".npy") else cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
                            if arr is not None:
                                raw_arrs.append((pi, arr))
                        if is_depth and raw_arrs:
                            vals = np.concatenate([a[a > 0].ravel() for _, a in raw_arrs if np.any(a > 0)]) if any(np.any(a > 0) for _, a in raw_arrs) else np.array([0.0, 1.0])
                            vmin, vmax = float(np.percentile(vals, 2)), float(np.percentile(vals, 98))
                            for pi, arr in raw_arrs:
                                dm = arr[:, :, 0] if arr.ndim == 3 else arr
                                if len(ref_imgs) < max_refs:
                                    ref_imgs.append((f"{p.name}[{pi}]", _colorize_depth_with_holes(dm, vmin, vmax)))
                        else:
                            for pi, arr in raw_arrs:
                                rgb = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2RGB) if arr.ndim == 3 else cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2RGB)
                                if len(ref_imgs) < max_refs:
                                    ref_imgs.append((f"{p.name}[{pi}]", rgb))
            except Exception:
                pass

    for fobj in (task.get("input_spec", {}).get("files") or []):
        rp = fobj["path"]
        p = tdir / rp
        if p.is_file():
            _add_file(rp, p)
        elif p.is_dir():
            for child in sorted(p.iterdir()):
                if len(ref_imgs) >= max_refs:
                    break
                _add_file(f"{rp}/{child.name}", child)
    # Also inspect viewer/ or studio_kit/ directories if few refs loaded
    for extra_dir in ("viewer", "inputs", "studio_kit"):
        ed = tdir / extra_dir
        if ed.is_dir() and len(ref_imgs) < max_refs:
            for child in sorted(ed.iterdir()):
                if len(ref_imgs) >= max_refs:
                    break
                if child.suffix.lower() in (".png", ".jpg", ".jpeg", ".mp4", ".npz", ".zip"):
                    _add_file(f"{extra_dir}/{child.name}", child)
    return ref_imgs[:max_refs]


def build_v4_evidence_pack(
    task: dict[str, Any],
    mp4_path: Path,
    v3_root: Path,
    run_dir: Path | None = None,
) -> dict[str, Image.Image | None]:
    """Build v4.1 silent visual evidence pack with EXACT original frame indices & timestamps,
    event-window framing, portrait-safe letterboxing, strict multi-turn isolation, and structured ZIP/NPZ refs.
    """
    nt = int(task.get("num_turns") or 1)
    is_mt_inplace = (nt > 1 and task.get("op_family") != "G1" and run_dir is not None)

    timeline = None
    crops = None
    motion_strip = None

    if is_mt_inplace:
        tw, th = 400, 225
        timeline = Image.new("RGB", (4 * tw, nt * th), (10, 10, 14))
        dr = ImageDraw.Draw(timeline)
        any_turn = False
        for row, ti in enumerate(range(1, nt + 1)):
            tp = run_dir / f"turn{ti}.mp4"
            # Strict isolation: NEVER substitute final output.mp4 for missing earlier turns!
            if not tp.is_file() and ti == nt:
                tp = mp4_path
            if tp.is_file():
                frs, idxs, fps_t, _ = decode_video_rgb_indexed(tp, max_frames=12)
                if frs:
                    any_turn = True
                    picks = np.linspace(0, len(frs) - 1, min(4, len(frs))).round().astype(int).tolist()
                    for c, pi in enumerate(picks):
                        orig_fi = idxs[pi]
                        timeline.paste(_fit_letterbox(frs[pi], tw, th), (c * tw, row * th))
                        dr.rectangle([c * tw + 2, row * th + 2, c * tw + 210, row * th + 22], fill=(0, 0, 0))
                        dr.text((c * tw + 6, row * th + 5), f"TURN {ti} f={orig_fi} ({orig_fi/max(1.0,fps_t):.2f}s)", fill=(255, 235, 120))
                    continue
            # Explicitly mark missing turn so judge never confuses turns
            dr.rectangle([4, row * th + 4, 4 * tw - 4, (row + 1) * th - 4], fill=(70, 12, 12))
            dr.text((24, row * th + th // 2 - 8), f"MISSING TURN {ti} VIDEO (turn{ti}.mp4 NOT DELIVERED)", fill=(255, 200, 200))
        if not any_turn:
            timeline = None

    # Probe total frames & extract explicit event-window indices so key moments (e.g. F05 frame 43) are NEVER skipped!
    cap_p = cv2.VideoCapture(str(mp4_path))
    fps_p = float(cap_p.get(cv2.CAP_PROP_FPS) or 24.0)
    tot_p = int(cap_p.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap_p.release()
    event_idxs = _extract_event_indices(task, fps_p, tot_p)
    extra_with_adj = []
    for ei in event_idxs:
        for off in (-1, 0, 1):
            if 0 <= ei + off < tot_p:
                extra_with_adj.append(ei + off)

    frames, orig_indices, fps, n_tot = decode_video_rgb_indexed(mp4_path, max_frames=64, extra_indices=extra_with_adj)
    if not frames:
        empty = Image.new("RGB", (640, 360), (0, 0, 0))
        return {"timeline": empty, "motion_strip": empty, "crops": empty, "ref_sheet": None}

    idx_to_pos = {orig_fi: pos for pos, orig_fi in enumerate(orig_indices)}

    if timeline is None:
        # Pick 8 frames: merge uniform coverage + explicit event anchor indices (up to 12 tiles if events present!)
        base_pos = np.linspace(0, len(frames) - 1, min(8, len(frames))).round().astype(int).tolist()
        sel_orig = sorted({orig_indices[p] for p in base_pos} | {ei for ei in event_idxs if ei in idx_to_pos})
        if len(sel_orig) > 12:
            # Keep endpoints + all event anchors + uniform fill to 12
            keep = {orig_indices[0], orig_indices[-1]} | {ei for ei in event_idxs if ei in idx_to_pos}
            for p in base_pos:
                if len(keep) >= 12:
                    break
                keep.add(orig_indices[p])
            sel_orig = sorted(keep)
        tw, th = 420, 236
        rows = max(1, math.ceil(len(sel_orig) / 4))
        timeline = Image.new("RGB", (4 * tw, rows * th), (10, 10, 14))
        dr = ImageDraw.Draw(timeline)
        for k, orig_fi in enumerate(sel_orig):
            r, c = divmod(k, 4)
            fr = frames[idx_to_pos[orig_fi]]
            timeline.paste(_fit_letterbox(fr, tw, th), (c * tw, r * th))
            dr.rectangle([c * tw + 2, r * th + 2, c * tw + 175, r * th + 22], fill=(0, 0, 0))
            tag = " [EVT]" if orig_fi in event_idxs else ""
            dr.text((c * tw + 6, r * th + 5), f"f={orig_fi} ({orig_fi/max(1.0,fps):.2f}s){tag}", fill=(255, 235, 120))

    # 3 consecutive frames motion window: center around first explicit event anchor (if any) or video midpoint
    center_f = event_idxs[0] if event_idxs else max(1, min(n_tot - 2, n_tot // 2))
    m_frs: list[tuple[int, np.ndarray]] = []
    for off in (-1, 0, 1):
        want_f = max(0, min(n_tot - 1, center_f + off))
        if want_f in idx_to_pos:
            m_frs.append((want_f, frames[idx_to_pos[want_f]]))
    if len(m_frs) < 3:
        cap = cv2.VideoCapture(str(mp4_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, center_f - 1))
        m_frs = []
        for off in (-1, 0, 1):
            ok, bgr = cap.read()
            if ok:
                m_frs.append((max(0, center_f + off), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        cap.release()
    if len(m_frs) < 3:
        mid_p = len(frames) // 2
        m_frs = [(orig_indices[max(0, min(len(frames)-1, mid_p + off))], frames[max(0, min(len(frames)-1, mid_p + off))]) for off in (-1, 0, 1)]
    mw, mh = 420, 236
    motion_strip = Image.new("RGB", (3 * mw, mh), (10, 10, 14))
    drm = ImageDraw.Draw(motion_strip)
    for k, (orig_fi, arr) in enumerate(m_frs[:3]):
        motion_strip.paste(_fit_letterbox(arr, mw, mh), (k * mw, 0))
        drm.rectangle([k * mw + 2, 2, k * mw + 195, 22], fill=(0, 0, 0))
        drm.text((k * mw + 6, 5), f"CONSEC f={orig_fi} ({orig_fi/max(1.0,fps):.2f}s)", fill=(134, 239, 172))

    # 2x2 native 1:1 center detail crops with EXACT original frame indices
    c_pos = np.linspace(0, len(frames) - 1, min(4, len(frames))).round().astype(int).tolist()
    cw, ch = 448, 300
    crops = Image.new("RGB", (2 * cw, 2 * ch), (10, 10, 14))
    drc = ImageDraw.Draw(crops)
    for k, pi in enumerate(c_pos):
        r, c = divmod(k, 2)
        orig_fi = orig_indices[pi]
        fr = frames[pi]
        fh, fw = fr.shape[:2]
        y0, x0 = max(0, (fh - ch) // 2), max(0, (fw - cw) // 2)
        patch = fr[y0 : y0 + ch, x0 : x0 + cw]
        crops.paste(_fit_letterbox(patch, cw, ch), (c * cw, r * ch))
        drc.rectangle([c * cw + 2, r * ch + 2, c * cw + 205, r * ch + 22], fill=(0, 0, 0))
        drc.text((c * cw + 6, r * ch + 5), f"1:1 CROP f={orig_fi} ({orig_fi/max(1.0,fps):.2f}s)", fill=(125, 249, 255))

    # Structured reference/source keyframes (supports PNG/JPG/MP4/NPZ/ZIP/viewer up to 8 tiles!)
    ref_imgs = _load_structured_refs(task, v3_root, max_refs=8)
    ref_sheet = None
    if ref_imgs:
        rw, rh = 360, 202
        cols = min(4, len(ref_imgs))
        rows = max(1, math.ceil(len(ref_imgs) / cols))
        ref_sheet = Image.new("RGB", (cols * rw, rows * rh + 26), (48, 16, 16))
        drr = ImageDraw.Draw(ref_sheet)
        drr.text((8, 6), "ORIGINAL INPUT REFERENCE ONLY — DO NOT GRADE THIS IMAGE (GRADE ONLY CANDIDATE SHEETS BELOW)", fill=(254, 202, 202))
        for k, (lbl, arr) in enumerate(ref_imgs):
            rr, cc = divmod(k, cols)
            ref_sheet.paste(_fit_letterbox(arr, rw, rh), (cc * rw, 26 + rr * rh))
            drr.rectangle([cc * rw + 2, 28 + rr * rh, cc * rw + min(rw - 4, 290), 48 + rr * rh], fill=(80, 15, 15))
            drr.text((cc * rw + 6, 31 + rr * rh), f"REF (DO NOT GRADE): {lbl[-24:]}", fill=(254, 226, 226))

    return {"timeline": timeline, "motion_strip": motion_strip, "crops": crops, "ref_sheet": ref_sheet}


class SilentVisionJudgeV4:
    """Single open-weight silent vision judge supporting Qwen3-VL, GLM-4.6V-Flash, etc., with SHA-256 disk cache."""

    def __init__(self, model_id: str, cache_dir: Path | None = None) -> None:
        import torch  # type: ignore
        from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor  # type: ignore

        self._torch = torch
        self.model_id = model_id
        self.cache_dir = cache_dir
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        print(f"[VISION_JUDGE_V4] Loading {model_id} in bf16 on CUDA ...", flush=True)
        proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        if not hasattr(proc, "image_processor") and "glm" in model_id.lower():
            from transformers import AutoTokenizer, Glm4vImageProcessor, Glm4vProcessor, Glm4vVideoProcessor  # type: ignore

            tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            img_proc = Glm4vImageProcessor.from_pretrained(model_id)
            vid_proc = Glm4vVideoProcessor.from_pretrained(model_id)
            proc = Glm4vProcessor(
                image_processor=img_proc,
                tokenizer=tok,
                video_processor=vid_proc,
                chat_template=getattr(tok, "chat_template", None),
            )
            print(f"[VISION_JUDGE_V4] Constructed explicit Glm4vProcessor for {model_id}", flush=True)
        if not hasattr(proc, "image_processor"):
            raise RuntimeError(f"Processor for {model_id} ({type(proc).__name__}) lacks image_processor!")
        self.processor = proc
        cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        tc = getattr(cfg, "text_config", None)
        if tc is not None and getattr(tc, "rope_scaling", None) is None and getattr(tc, "rope_parameters", None):
            rp = dict(tc.rope_parameters)
            tc.rope_scaling = rp
            if "rope_theta" in rp:
                tc.rope_theta = rp["rope_theta"]
            if "partial_rotary_factor" in rp:
                tc.partial_rotary_factor = rp["partial_rotary_factor"]
            print(f"[VISION_JUDGE_V4] Bridged rope_parameters -> rope_scaling/rope_theta/partial_rotary_factor for {model_id}", flush=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, config=cfg, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
        ).eval()
        self._forward_params = set(inspect.signature(self.model.forward).parameters.keys())
        self._has_enable_thinking = "enable_thinking" in (getattr(self.processor, "chat_template", "") or "")
        print(f"[VISION_JUDGE_V4] Loaded {model_id} ({type(self.processor).__name__}) in {time.time() - t0:.1f}s", flush=True)

    @staticmethod
    def make_cache_path(cache_dir: Path | None, model_id: str, tid: str, video_sha: str, clauses: list[dict[str, Any]]) -> Path | None:
        if cache_dir is None:
            return None
        ch = hashlib.sha256(json.dumps([(c["cid"], c["text"]) for c in clauses], sort_keys=True).encode()).hexdigest()[:12]
        mslug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", model_id)
        return cache_dir / f"vis_v41__{mslug}__{tid}__{video_sha[:16]}__{ch}.json"

    def _cache_path(self, tid: str, video_sha: str, clauses: list[dict[str, Any]]) -> Path | None:
        return self.make_cache_path(self.cache_dir, self.model_id, tid, video_sha, clauses)

    def judge_pack(
        self,
        task: dict[str, Any],
        pack: dict[str, Image.Image | None],
        clauses: list[dict[str, Any]],
        video_sha: str,
        extra_note: str = "",
    ) -> dict[str, Any]:
        cp = self._cache_path(task["id"], video_sha, clauses)
        if cp and cp.is_file():
            try:
                return json.loads(cp.read_text(encoding="utf-8"))
            except Exception:
                pass

        instr = task["instruction_en"]
        if int(task.get("num_turns") or 1) > 1 and task.get("turns_en"):
            instr += "\nTurns:\n" + "\n".join(f"Turn {i+1}: {x}" for i, x in enumerate(task["turns_en"]))
        cl_txt = "\n".join(f'  - "{c["cid"]}": {c["text"]}' for c in clauses)

        prompt = (
            f"## Task Instruction\n{instr}\n"
            f"{extra_note}\n"
            f"## Clauses to Verify (`PASS` | `FAIL` | `U`)\n"
            f"Rules:\n"
            f"1. If an [ORIGINAL INPUT REFERENCE ONLY] sheet is shown, it is ONLY reference context — NEVER grade defects or colors on the input reference sheet; evaluate ONLY the [CANDIDATE ...] sheets!\n"
            f"2. First write a concise blind description of what is actually visible across the CANDIDATE frames.\n"
            f"3. Evaluate each clause strictly (`PASS` if clearly satisfied on candidate frames, `FAIL` if clearly violated, `U` ONLY if genuinely unobservable).\n"
            f"4. MANDATORY: EVERY clause's `evidence` string MUST start with explicit frame numbers from the candidate sheet (e.g. 'f=0, f=32: ...').\n"
            f"{cl_txt}\n\n"
            f'Return ONLY valid JSON:\n'
            f'{{"blind_description": "concise factual description of visible candidate frames", '
            f'"clauses": {{"<CID>": {{"verdict": "PASS|FAIL|U", "evidence": "f=0, f=36: frame-cited observation"}}}}}}'
        )

        content: list[dict[str, Any]] = []
        if pack.get("ref_sheet") is not None:
            content.append({"type": "text", "text": "[ORIGINAL INPUT REFERENCE ONLY — DO NOT GRADE THIS IMAGE]:"})
            content.append({"type": "image", "image": pack["ref_sheet"]})
        content.append({"type": "text", "text": "[CANDIDATE TIMELINE CONTACT SHEET]:"})
        content.append({"type": "image", "image": pack["timeline"]})
        content.append({"type": "text", "text": "[CANDIDATE 3-FRAME CONSECUTIVE MOTION WINDOW]:"})
        content.append({"type": "image", "image": pack["motion_strip"]})
        content.append({"type": "text", "text": "[CANDIDATE 1:1 NATIVE DETAIL CROPS]:"})
        content.append({"type": "image", "image": pack["crops"]})
        content.append({"type": "text", "text": prompt})

        msgs = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_VISION_V4}]},
            {"role": "user", "content": content},
        ]
        parsed: dict[str, Any] = {}
        last_raw = ""
        with self._torch.inference_mode():
            for _ in range(2):
                tpl_kwargs: dict[str, Any] = {
                    "tokenize": True,
                    "add_generation_prompt": True,
                    "return_dict": True,
                    "return_tensors": "pt",
                }
                if self._has_enable_thinking:
                    tpl_kwargs["enable_thinking"] = False
                inputs = self.processor.apply_chat_template(msgs, **tpl_kwargs).to(self.model.device)
                if "token_type_ids" in inputs and "token_type_ids" not in self._forward_params:
                    inputs.pop("token_type_ids", None)
                if "pixel_values" not in inputs:
                    raise RuntimeError(f"Vision judge {self.model_id} produced no pixel_values!")
                in_len = int(inputs["input_ids"].shape[-1])
                gen_ids = self.model.generate(**inputs, max_new_tokens=1500, do_sample=False)
                raw = self.processor.decode(gen_ids[0][in_len:], skip_special_tokens=True).strip()
                last_raw = raw
                obj = extract_json_obj(raw)
                if isinstance(obj, dict) and isinstance(obj.get("clauses"), dict):
                    parsed = obj
                    break
                msgs[-1]["content"].append({"type": "text", "text": "\nOutput ONLY valid JSON matching the exact schema."})

        res = {
            "model_id": self.model_id,
            "blind_description": str(parsed.get("blind_description") or "")[:400],
            "clauses": parsed.get("clauses") if isinstance(parsed.get("clauses"), dict) else {},
            "parse_ok": bool(parsed),
            "raw_tail": last_raw[-200:] if not parsed else "",
        }
        if cp and res["parse_ok"]:
            atomic_write_json(cp, res)
        return res


class NativeAudioJudgeV4:
    """Open native-audio judge (Qwen2.5-Omni-7B) consuming raw decoded 16 kHz WAV waveforms with SHA-256 cache."""

    def __init__(self, model_id: str = "Qwen/Qwen2.5-Omni-7B", cache_dir: Path | None = None) -> None:
        import torch  # type: ignore
        from transformers import AutoProcessor, Qwen2_5OmniThinkerForConditionalGeneration  # type: ignore

        self._torch = torch
        self.model_id = model_id
        self.cache_dir = cache_dir
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        print(f"[AUDIO_JUDGE_V4] Loading {model_id} in bf16 on CUDA ...", flush=True)
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
        ).eval()
        print(f"[AUDIO_JUDGE_V4] Loaded {model_id} in {time.time() - t0:.1f}s", flush=True)

    @staticmethod
    def make_cache_path(cache_dir: Path | None, model_id: str, tid: str, video_sha: str, clauses: list[dict[str, Any]]) -> Path | None:
        if cache_dir is None:
            return None
        ch = hashlib.sha256(json.dumps([(c["cid"], c["text"]) for c in clauses], sort_keys=True).encode()).hexdigest()[:12]
        mslug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", model_id)
        return cache_dir / f"aud_v4b__{mslug}__{tid}__{video_sha[:16]}__{ch}.json"

    def judge_clauses(
        self,
        task: dict[str, Any],
        mp4_path: Path,
        clauses: list[dict[str, Any]],
        video_sha: str,
    ) -> dict[str, dict[str, Any]]:
        import librosa  # type: ignore

        cp = self.make_cache_path(self.cache_dir, self.model_id, task["id"], video_sha, clauses)
        if cp and cp.is_file():
            try:
                return json.loads(cp.read_text(encoding="utf-8"))
            except Exception:
                pass

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = Path(tf.name)
        try:
            subprocess.run(
                [FFMPEG, "-y", "-v", "error", "-i", str(mp4_path), "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(tmp_wav)],
                check=True, capture_output=True, timeout=120,
            )
            audio_16k, _ = librosa.load(str(tmp_wav), sr=16000, mono=True)
            audio_16k = audio_16k[: 60 * 16000]
        except Exception as exc:
            return {c["cid"]: {"pass1": ("U", f"wav_err:{exc}"), "pass2": ("U", "")} for c in clauses}
        finally:
            tmp_wav.unlink(missing_ok=True)

        # Deterministic silence pre-gate: prevents 7B audio LLM from hallucinating sounds on silent null tracks!
        rms = float(np.sqrt(np.mean(audio_16k ** 2))) if len(audio_16k) > 0 else 0.0
        rms_dbfs = 20.0 * math.log10(max(rms, 1e-9))
        if rms_dbfs < -55.0:
            out = {
                c["cid"]: {
                    "pass1": ("FAIL", f"deterministic_silence_gate(rms={rms_dbfs:.1f}dBFS)"),
                    "pass2": ("FAIL", f"deterministic_silence_gate(rms={rms_dbfs:.1f}dBFS)"),
                }
                for c in clauses
            }
            if cp:
                atomic_write_json(cp, out)
            return out

        # Step 1: True blind acoustic description (NO task/requirement text!) using Qwen2.5-Omni default system prompt
        default_sys = (
            "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
            "capable of perceiving auditory and visual inputs, as well as generating text and speech."
        )
        blind_conv = [
            {"role": "system", "content": [{"type": "text", "text": default_sys}]},
            {"role": "user", "content": [
                {"type": "audio", "audio": audio_16k},
                {"type": "text", "text": "Listen carefully to this audio clip and describe in 2 concise factual sentences what sounds, instruments, sound effects, ambience, or speech are present and when they occur."},
            ]},
        ]
        b_text = self.processor.apply_chat_template(blind_conv, add_generation_prompt=True, tokenize=False)
        b_in = self.processor(text=b_text, audio=[audio_16k], sampling_rate=16000, return_tensors="pt", padding=True)
        b_in = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in b_in.items()}
        with self._torch.inference_mode():
            b_ids = self.model.generate(**b_in, max_new_tokens=160, do_sample=False)
        blind_desc = self.processor.batch_decode(b_ids[:, b_in["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

        # Step 2: Evaluate semantic timbre/realism against each clause (technical clipping/SR already verified by P-channel DSP!)
        out = {}
        for c in clauses:
            pair = []
            for p_idx, lens in enumerate(("semantic acoustic timbre & realism", "independent acoustic verification")):
                prompt = (
                    f"You already listened to this audio and heard: \"{blind_desc[:260]}\"\n"
                    f"Now perform {lens} for the clause below.\n"
                    f"Important: Technical sample rate, stereo format, LUFS, and digital clipping are ALREADY checked separately by deterministic DSP — "
                    f"do NOT fail clean AAC audio for minor compression or clipping; focus ONLY on whether the actual sounds, timbre, and content reasonably satisfy the clause.\n"
                    f"Clause: {c['text']}\n"
                    f'Return ONLY valid JSON: {{"verdict": "PASS|FAIL|U", "evidence": "concise timestamp-cited reason"}}'
                )
                conv = [
                    {"role": "system", "content": [{"type": "text", "text": default_sys}]},
                    {"role": "user", "content": [{"type": "audio", "audio": audio_16k}, {"type": "text", "text": prompt}]},
                ]
                text = self.processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
                inputs = self.processor(text=text, audio=[audio_16k], sampling_rate=16000, return_tensors="pt", padding=True)
                inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
                with self._torch.inference_mode():
                    out_ids = self.model.generate(**inputs, max_new_tokens=320, do_sample=False)
                gen = out_ids[:, inputs["input_ids"].shape[1] :]
                raw = self.processor.batch_decode(gen, skip_special_tokens=True)[0].strip()
                obj = extract_json_obj(raw)
                if isinstance(obj, dict):
                    pair.append((str(obj.get("verdict") or "U").upper(), str(obj.get("evidence") or blind_desc)[:180]))
                else:
                    mv = re.search(r'"verdict"\s*:\s*"(PASS|FAIL|U)"', raw, re.I)
                    me = re.search(r'"evidence"\s*:\s*"([^"]{4,200})', raw, re.I)
                    if mv:
                        pair.append((mv.group(1).upper(), (me.group(1) if me else blind_desc)[:180]))
                    else:
                        pair.append(("U", f"parse_err:{raw[:100]}"))
            out[c["cid"]] = {"pass1": pair[0], "pass2": pair[1]}

        if cp:
            atomic_write_json(cp, out)
        return out
