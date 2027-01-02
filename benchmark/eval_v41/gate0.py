"""Strict Gate-0 (Delivery Gate G in {0, 1}) for CodeVideo-Eval v4 across all 162 tasks."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from PIL import Image

from .media_utils import find_aux_file, probe_media, read_code_sources

AUX_CONTRACTS = (
    "depth.npz", "normal.npz", "inst_id.npz", "gbuffer_meta.json",
    "frame_years.json", "trajectory_se2.json", "forces_report.json",
    "route_trace.json", "move_sequence.json", "intervals.json",
    "edl.json", "cut_edl.json", "order.json", "cutouts.json",
    "trace.json", "beam_trace.json", "overlay_rgba.zip",
    "mix_dialogue.wav", "mix_music.wav", "mix_sfx.wav",
)

FORBIDDEN_NEURAL_PATTERNS = (
    r"\bfrom\s+diffusers\b", r"\bimport\s+diffusers\b",
    r"\bfrom\s+transformers\b", r"\bimport\s+transformers\b",
    r"\bStableDiffusion", r"\bWanPipeline", r"\bCogVideoX",
    r"\bfrom\s+ultralytics\b", r"\bimport\s+ultralytics\b",
    r"\bsegment_anything\b", r"\bsam2\b",
    r"\bTTS\.api\b", r"\bedge_tts\b", r"\bgtts\b", r"\bpiper_tts\b",
)


def _check_input_reference_media(task: dict[str, Any], v3_root: Path) -> dict[str, Any]:
    tdir = v3_root / "tasks" / task["id"]
    for fobj in (task.get("input_spec", {}).get("files") or []):
        p = tdir / fobj["path"]
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf == ".mp4":
            pr = probe_media(p)
            if pr.get("ok"):
                return pr
        elif suf in (".png", ".jpg", ".jpeg"):
            with Image.open(p) as im:
                w, h = im.size
            return {"ok": True, "width": w, "height": h, "fps": 0.0, "duration_sec": 0.0, "nb_frames": 1}
    return {"ok": False}


def verify_gate0_v4(
    task: dict[str, Any],
    mp4_path: Path,
    run_dir: Path | None,
    v3_root: Path,
    strict_aux_isolation: bool = False,
    is_control_video: bool = False,
) -> dict[str, Any]:
    """Verify Gate-0 Delivery Gate G in {0, 1}.
    When is_control_video=True (null/positive calibration controls), skips run_dir-only
    code/viewer audits unless run_dir is explicitly provided.
    """
    flags: list[str] = []
    tid = task["id"]
    ospec = task.get("output_spec") or {}

    if not mp4_path.is_file() or mp4_path.stat().st_size < 100:
        return {"passed": False, "flags": ["missing_or_empty_mp4"], "probe": {"ok": False}}

    probe = probe_media(mp4_path)
    if not probe.get("ok"):
        return {"passed": False, "flags": [str(probe.get("error") or "decode_fail")], "probe": probe}

    # 1. Resolution check
    res_spec = str(ospec.get("resolution") or "")
    m_res = re.match(r"fixed:(\d+)x(\d+)$", res_spec)
    in_ref = _check_input_reference_media(task, v3_root) if (
        res_spec == "inherit_input" or ospec.get("fps") == "inherit_from_input" or ospec.get("duration_sec") == "inherit_from_input"
    ) else {"ok": False}

    if m_res:
        ew, eh = int(m_res.group(1)), int(m_res.group(2))
        if (probe["width"], probe["height"]) != (ew, eh):
            flags.append(f"res_mismatch:{probe['width']}x{probe['height']}!={ew}x{eh}")
    elif res_spec == "inherit_input" and in_ref.get("ok"):
        iw, ih = int(in_ref["width"]), int(in_ref["height"])
        if iw > 0 and ih > 0 and probe["height"] > 0:
            if abs((probe["width"] / probe["height"]) - (iw / ih)) > 0.06:
                flags.append(f"inherit_aspect_mismatch:{probe['width']}x{probe['height']}vs{iw}x{ih}")
    elif res_spec.startswith("multi:") and not is_control_video:
        # H11: multi-aspect simultaneous delivery (note: legacy v3.4 archive only preserved primary output.mp4!)
        is_legacy_v34_svr = False
        if run_dir is not None and (run_dir / "result.json").is_file():
            try:
                _rj = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
                is_legacy_v34_svr = (_rj.get("schema_version") == "codevideo_v3.4_run" and bool(_rj.get("true_svr")))
            except Exception:
                pass
        for fn, (ew, eh) in (("opener_16x9.mp4", (1280, 720)), ("opener_9x16.mp4", (720, 1280)), ("opener_1x1.mp4", (720, 720))):
            found = None
            for base in ([mp4_path.parent, mp4_path.parent / "aux_deliverables"] + ([run_dir, run_dir / "aux_deliverables"] if run_dir else [])):
                if base and (base / fn).is_file():
                    found = base / fn
                    break
            if found is None:
                if not is_legacy_v34_svr:
                    flags.append(f"missing_multi_aspect:{fn}")
            else:
                p2 = probe_media(found)
                if not p2.get("ok") or (p2["width"], p2["height"]) != (ew, eh):
                    flags.append(f"bad_multi_aspect:{fn}")

    # 2. FPS check
    fps_spec = ospec.get("fps")
    if isinstance(fps_spec, (int, float)):
        if abs(probe["fps"] - float(fps_spec)) > 0.6:
            flags.append(f"fps_mismatch:{probe['fps']}!={fps_spec}")
    elif fps_spec == "inherit_from_input" and in_ref.get("ok") and in_ref.get("fps", 0) > 0:
        if abs(probe["fps"] - float(in_ref["fps"])) > 1.0:
            flags.append(f"inherit_fps_mismatch:{probe['fps']}!={in_ref['fps']}")

    # 3. Frame count / duration check
    if tid == "H18":
        if not (2640 <= probe["nb_frames"] <= 3240):
            flags.append(f"h18_frames_oob:{probe['nb_frames']}(expected 2640..3240)")
    elif isinstance(ospec.get("frames"), int):
        if abs(probe["nb_frames"] - int(ospec["frames"])) > 2:
            flags.append(f"frames_mismatch:{probe['nb_frames']}!={ospec['frames']}")
    elif isinstance(ospec.get("duration_sec"), (int, float)):
        ed = float(ospec["duration_sec"])
        if abs(probe["duration_sec"] - ed) > max(1.0, ed * 0.10):
            flags.append(f"dur_mismatch:{probe['duration_sec']}s!={ed}s")
    elif ospec.get("duration_sec") == "inherit_from_input" and in_ref.get("ok") and in_ref.get("duration_sec", 0) > 0:
        ed = float(in_ref["duration_sec"])
        if abs(probe["duration_sec"] - ed) > max(1.0, ed * 0.10):
            flags.append(f"inherit_dur_mismatch:{probe['duration_sec']}s!={ed}s")

    # 4. Audio stream check
    if ospec.get("has_audio") is True:
        if not probe["has_audio"]:
            flags.append("missing_required_audio")
    # Note: we do not fail silent tasks if an empty silent audio track is muxed, unless explicitly harmful

    # 4b. Strict multi-turn delivery gate (v4.1): every scheduled turn 1..num_turns must deliver a valid decodable MP4!
    nt = int(task.get("num_turns") or 1)
    if nt > 1 and run_dir is not None and not is_control_video:
        for ti in range(1, nt + 1):
            tp = run_dir / f"turn{ti}.mp4"
            if ti == nt and not tp.is_file():
                tp = mp4_path
            if not tp.is_file() or tp.stat().st_size < 1024:
                flags.append(f"missing_turn_mp4:turn{ti}.mp4")
            elif tp != mp4_path and not probe_media(tp).get("ok"):
                flags.append(f"corrupt_turn_mp4:turn{ti}.mp4")

    # 5. Sandbox / viewer-only / zero-pretrained-weights audit (only when run_dir exists)
    if run_dir is not None and not is_control_video:
        rj_p = run_dir / "result.json"
        if rj_p.is_file():
            try:
                rj = json.loads(rj_p.read_text(encoding="utf-8"))
                if int((rj.get("viewer_audit") or {}).get("violations") or 0) > 0:
                    flags.append("viewer_only_violation")
            except Exception:
                pass
        # Static code audit for viewer/ reads on viewer_only tasks & forbidden neural weights
        sources = read_code_sources(run_dir)
        is_viewer_only = (task.get("input_permissions") == "viewer_only")
        for fn, src in sources.items():
            for pat in FORBIDDEN_NEURAL_PATTERNS:
                if re.search(pat, src):
                    flags.append(f"forbidden_neural_import:{fn}:{pat}")
                    break
            if is_viewer_only and re.search(r"['\"][^'\"]*viewer/", src):
                flags.append(f"viewer_path_referenced_in_code:{fn}")

        # 6. Auxiliary deliverable check (aligned with output_contract using exact filename boundaries!)
        oc = str(task.get("output_contract") or "")
        is_legacy_v34_svr = False
        if rj_p.is_file():
            try:
                _rj2 = json.loads(rj_p.read_text(encoding="utf-8"))
                is_legacy_v34_svr = (_rj2.get("schema_version") == "codevideo_v3.4_run" and bool(_rj2.get("true_svr")))
            except Exception:
                pass
        for aux in AUX_CONTRACTS:
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(aux)}(?![A-Za-z0-9_])", oc):
                if find_aux_file(run_dir, aux, mp4_path=mp4_path, strict_version_isolation=strict_aux_isolation) is None:
                    # Legacy v3.4 archiver discarded .zip aux archives (e.g., H08 overlay_rgba.zip); let verifier abstain U instead of G=0
                    if is_legacy_v34_svr and aux.endswith(".zip"):
                        continue
                    flags.append(f"missing_aux:{aux}")

    return {
        "passed": len(flags) == 0,
        "flags": flags,
        "probe": probe,
    }
