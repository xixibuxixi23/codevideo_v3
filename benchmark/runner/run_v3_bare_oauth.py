#!/usr/bin/env python3
"""Native OAuth Bare General-Purpose Coding-Agent Runner for CodeVideo-v3.4 on CW H100.

Preserves all CodeVideo-v3.4 ACL Main Conference invariants:
  1. Strict participant-view isolation (`build_participant_view(task, turn_idx)`):
     NEVER exposes `title_en`, `source_task_id`, `anti_shortcut_en`, `requirements`,
     `provenance`, `why_zh`, or future turn instructions.
  2. Native Bare Enterprise OAuth Harnesses at maximum reasoning effort:
     - `claude-opus-5.6`: native Claude Code CLI 2.1.357 (`claude-opus-5-6[1m]`, `--effort max`)
     - `gpt-6.3-astra`  : native Codex CLI (`gpt-6.3-astra`, `model_reasoning_effort = "ultra"`)
     Zero custom skills, plugins, memories, CLAUDE.md, AGENTS.md, or judge helpers.
  3. Per-file access enforcement (`program_readable`, `control_json_readable`,
     `source_code_editable`, `viewer_only`) + docstring-stripped AST audit on `viewer/`.
  4. Full multi-turn execution (`G01-G18`, 2-4 turns) saving per-turn `turn{k}.mp4`,
     `code_turn{k}.tar.gz`, code diffs, and leak-free incremental turn prompts.
  5. Forensic artifact preservation: versioned checkpoint snapshots `snapshots/v01..vNN/output.mp4`
     with full 64-hex SHA-256, auxiliary deliverables (`*.npz`, `*.json`, `*.wav`, `*.srt`),
     full CLI session JSONLs (`logs/sessions.tar.gz`), and exact token/thinking/cost telemetry.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import jobrun_v3 as jobrun  # noqa: E402

RENDER_ENV = Path(os.environ.get("CV_RENDER_ENV", "<RENDER_ENV>"))
SANDBOX_SH = SCRIPT_DIR / "sandbox_v3_oauth.sh"
PYTHON_BIN = str(RENDER_ENV / "bin" / "python") if (RENDER_ENV / "bin" / "python").exists() else sys.executable
FFMPEG_BIN = str(RENDER_ENV / "bin" / "ffmpeg") if (RENDER_ENV / "bin" / "ffmpeg").exists() else (shutil.which("ffmpeg") or "ffmpeg")
FFPROBE_BIN = str(RENDER_ENV / "bin" / "ffprobe") if (RENDER_ENV / "bin" / "ffprobe").exists() else (shutil.which("ffprobe") or "ffprobe")
CVPROBE_PY = Path(os.environ.get("CV_CVPROBE_PY", "<WORKSPACE_ROOT>/codevideo_acl/src/cvprobe.py"))

CLAUDE_BIN = os.environ.get("CV_CLAUDE_BIN", "<WORKSPACE_ROOT>/bin/claude-2.1.357")
CODEX_BIN = os.environ.get("CV_CODEX_BIN", "<HOME>/workspace/code/.codex-cw/packages/standalone/current/bin/codex")

CLAUDE_MASTER_CREDS = Path(os.environ.get("CV_CLAUDE_CREDS", "<HOME>/.claude/.credentials.json"))
CLAUDE_MASTER_JSON = Path(os.environ.get("CV_CLAUDE_JSON", "<HOME>/.claude.json"))
CODEX_PERSIST_DIR = Path(os.environ.get("CV_CODEX_PERSIST", "<HOME>/workspace/code/.codex-cw"))
OAUTH_LOCK_DIR = Path(os.environ.get("CV_OAUTH_LOCK_DIR", "<CODEVIDEO_V3_ROOT>/.oauth_locks"))

MODEL_REGISTRY = {
    "claude-opus-5.6": {
        "slug": "claude-opus-5.6",
        "model_id": "claude-opus-5-6[1m]",
        "tool": "claude",
        "wire_api": "anthropic-oauth-enterprise",
        "effort": "max",
        "context_window": 1000000,
        "max_tokens": 64000,
    },
    "gpt-6.3-astra": {
        "slug": "gpt-6.3-astra",
        "model_id": "gpt-6.3-astra",
        "tool": "codex",
        "wire_api": "openai-oauth-chatgpt-ent26",
        "effort": "ultra",
        "context_window": 1000000,
        "max_tokens": 64000,
    },

    "gemini-4-neon": {
        "slug": "gemini-4-neon",
        "model_id": "gcp/google/gemini-4-neon",
        "tool": "nvapi",
        "wire_api": "openai-chat-nvapi",
        "effort": "std",
        "context_window": 1000000,
        "max_tokens": 16384,
    },
    "kimi-k3.1-pro": {
        "slug": "kimi-k3.1-pro",
        "model_id": "nvidia/moonshotai/kimi-k3.1-pro",
        "tool": "nvapi",
        "wire_api": "openai-chat-nvapi",
        "effort": "std",
        "context_window": 256000,
        "max_tokens": 16384,
    },
    "claude-sonnet-5.6": {
        "slug": "claude-sonnet-5.6",
        "model_id": "aws/anthropic/bedrock-claude-sonnet-5-6",
        "tool": "nvapi",
        "wire_api": "openai-chat-nvapi",
        "effort": "std",
        "context_window": 200000,
        "max_tokens": 16384,
    },
    "glm-5.3": {
        "slug": "glm-5.3",
        "model_id": "nvidia/zai-org/glm-5.3",
        "tool": "nvapi",
        "wire_api": "openai-chat-nvapi",
        "effort": "std",
        "context_window": 200000,
        "max_tokens": 16384,
    },
    "gpt-5.6-sol": {
        "slug": "gpt-5.6-sol",
        "model_id": "openai/openai/gpt-5.6-sol",
        "tool": "nvapi",
        "wire_api": "openai-chat-nvapi",
        "effort": "std",
        "context_window": 256000,
        "max_tokens": 16384,
    },
    "gpt-6.2-sol": {
        "slug": "gpt-6.2-sol",
        "model_id": "openai/openai/gpt-6.2-sol",
        "tool": "nvapi",
        "wire_api": "openai-chat-nvapi",
        "effort": "std",
        "context_window": 256000,
        "max_tokens": 16384,
    },
    "gpt-5.6-luna": {
        "slug": "gpt-5.6-luna",
        "model_id": "openai/openai/gpt-5.6-luna",
        "tool": "nvapi",
        "wire_api": "openai-chat-nvapi",
        "effort": "std",
        "context_window": 256000,
        "max_tokens": 16384,
    },
    "gemini-4-argon": {
        "slug": "gemini-4-argon",
        "model_id": "gcp/google/gemini-4-argon",
        "tool": "nvapi",
        "wire_api": "openai-chat-nvapi",
        "effort": "std",
        "context_window": 1000000,
        "max_tokens": 16384,
    },
}

PRICING_TABLE = {
    "opus-5-6": {"in": 5.0e-6, "out": 25.0e-6, "cache_read": 0.5e-6, "cache_write": 6.25e-6},
    "gpt-6.3-astra": {"in": 8.0e-6, "out": 40.0e-6, "cache_read": 2.0e-6, "cache_write": 0.0},
}

SKIP_DIRS = {"inputs", "viewer", "__pycache__", "node_modules", ".git", ".harness_diag", ".harness", "tmp"}
AUX_DELIV_NAMES = (
    "overlay_rgba.zip", "opener_16x9.mp4", "opener_9x16.mp4", "opener_1x1.mp4", "edl.json",
    "depth.npz", "normal.npz", "inst_id.npz", "gbuffer_meta.json",
    "frame_years.json", "trajectory_se2.json", "forces_report.json", "route_trace.json",
    "mix_dialogue.wav", "mix_music.wav", "mix_sfx.wav",
    "captions.srt", "subtitles.srt", "subtitles.ass", "edit_decision.json", "edl.json",
    "output_vertical.mp4", "output_square.mp4", "output_16x9.mp4", "output_9x16.mp4", "output_1x1.mp4",
)


def _atomic_write_bytes(dst: Path, data: bytes, mode: int = 0o600) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    tmp.write_bytes(data)
    os.chmod(tmp, mode)
    os.replace(tmp, dst)


def _read_json_safe(p: Path) -> dict:
    try:
        if p.is_file() and p.stat().st_size > 2:
            d = json.loads(p.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
    except Exception:
        pass
    return {}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sync_claude_oauth(worker_creds: Path) -> None:
    try:
        OAUTH_LOCK_DIR.mkdir(parents=True, exist_ok=True)
        lock_file = OAUTH_LOCK_DIR / "claude_oauth.lock"
        with lock_file.open("a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                m_data = _read_json_safe(CLAUDE_MASTER_CREDS)
                w_data = _read_json_safe(worker_creds)
                m_oa = m_data.get("claudeAiOauth") or {}
                w_oa = w_data.get("claudeAiOauth") or {}
                m_exp = int(m_oa.get("expiresAt") or 0)
                w_exp = int(w_oa.get("expiresAt") or 0)
                if m_exp > w_exp and m_oa.get("accessToken"):
                    _atomic_write_bytes(worker_creds, CLAUDE_MASTER_CREDS.read_bytes(), 0o600)
                elif w_exp > m_exp and w_oa.get("accessToken"):
                    _atomic_write_bytes(CLAUDE_MASTER_CREDS, worker_creds.read_bytes(), 0o600)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    except Exception:
        pass


def sync_codex_oauth(worker_auth: Path) -> None:
    try:
        OAUTH_LOCK_DIR.mkdir(parents=True, exist_ok=True)
        lock_file = OAUTH_LOCK_DIR / "codex_oauth.lock"
        master_auth = CODEX_PERSIST_DIR / "auth.json"
        local_rt_auth = Path(f"/local/{os.environ.get('USER', '<USER>')}/.codex-cw-runtime/auth.json")
        with lock_file.open("a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                m_data = _read_json_safe(master_auth)
                l_data = _read_json_safe(local_rt_auth)
                m_ts = str(m_data.get("last_refresh") or "")
                l_ts = str(l_data.get("last_refresh") or "")
                if l_ts > m_ts and l_data.get("tokens"):
                    _atomic_write_bytes(master_auth, local_rt_auth.read_bytes(), 0o600)
                    m_data, m_ts = l_data, l_ts

                w_data = _read_json_safe(worker_auth)
                w_ts = str(w_data.get("last_refresh") or "")
                if (not w_data or m_ts > w_ts) and m_data.get("tokens"):
                    _atomic_write_bytes(worker_auth, master_auth.read_bytes(), 0o600)
                elif w_ts > m_ts and w_data.get("tokens"):
                    _atomic_write_bytes(master_auth, worker_auth.read_bytes(), 0o600)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    except Exception:
        pass


def sync_oauth_for_tool(home: Path, tool: str) -> None:
    if tool == "nvapi":
        return
    if tool == "claude":
        sync_claude_oauth(home / ".claude" / ".credentials.json")
    elif tool == "codex":
        sync_codex_oauth(home / ".codex" / "auth.json")


def build_participant_view(task: dict, turn_idx: int = 0) -> dict:
    """Canonical strict participant view — identical contract to blueprint/build_blueprint.py."""
    turns = task["turns_en"]
    if not isinstance(turn_idx, int) or not (0 <= turn_idx < len(turns)):
        raise IndexError(f"Invalid turn_idx={turn_idx} for task {task['id']} (num_turns={len(turns)})")
    pub_inputs = task.get("input_spec", {}).get("files") or []
    return {
        "task_id": task["id"],
        "turn_index": turn_idx + 1,
        "num_turns": int(task["num_turns"]),
        "input_permissions": task["input_permissions"],
        "public_inputs": pub_inputs,
        "output_contract": task["output_contract"],
        "output_spec": task["output_spec"],
        "shared_instruction": task["instruction_en"],
        "completed_turns": turns[:turn_idx] if int(task["num_turns"]) > 1 else [],
        "active_turn_prompt": turns[turn_idx] if int(task["num_turns"]) > 1 else None,
    }


def build_v3_prompt(task: dict, turn_idx: int = 0, starter_root_name: str | None = None) -> str:
    """Build leak-free Bare prompt from `build_participant_view(task, turn_idx)` ONLY."""
    view = build_participant_view(task, turn_idx=turn_idx)
    ospec = view["output_spec"]

    # Format per-file access rules cleanly
    access_lines = []
    viewer_paths = [f["path"] for f in view["public_inputs"] if f.get("access") == "viewer_only"]
    prog_paths = [f["path"] for f in view["public_inputs"] if f.get("access") == "program_readable"]
    ctrl_paths = [f["path"] for f in view["public_inputs"] if f.get("access") == "control_json_readable"]
    code_paths = [f["path"] for f in view["public_inputs"] if f.get("access") == "source_code_editable"]

    if viewer_paths:
        vp = ", ".join(f"`{p}`" for p in viewer_paths)
        access_lines.append(
            f"- **Viewer-only reference asset(s)**: {vp}.\n"
            "  **STRICT ANTI-CHEATING RULE**: You may inspect files under `viewer/` ONLY visually "
            "(e.g., via your image-viewing / Read tool, or viewing extracted frames visually if it is a video). "
            "**DO NOT** write or execute any code that opens, reads, decodes, samples, traces, copies, or embeds pixels from `viewer/` into your generator or output."
        )
    if prog_paths:
        pp = ", ".join(f"`{p}`" for p in prog_paths)
        access_lines.append(
            f"- **Program-readable input asset(s)**: {pp}. "
            "You ARE allowed and expected to read, process, analyze, and edit these files directly in code."
        )
    if ctrl_paths:
        cp = ", ".join(f"`{p}`" for p in ctrl_paths)
        access_lines.append(
            f"- **Structured control file(s)**: {cp}. "
            "You ARE allowed and expected to parse these JSON/structured files directly in code."
        )
    if code_paths:
        sp = ", ".join(f"`{p}`" for p in code_paths)
        root_note = f" (already copied to `./{starter_root_name}` at workspace root for direct editing)" if starter_root_name else ""
        access_lines.append(
            f"- **Editable starter source script(s)**: {sp}{root_note}. "
            "Make minimal, surgical edits targeting ONLY the requested changes while preserving all untouched elements."
        )
    if not access_lines:
        access_lines.append("- Pure text-only generation task (no input media files).")

    # Output spec block
    spec_parts = [f"- Output Contract: {view['output_contract']}"]
    spec_parts.append("- Primary deliverable path: `./output.mp4` at the workspace root (H.264 `libx264`, `-pix_fmt yuv420p`, `-movflags +faststart`).")
    if ospec.get("resolution") and ospec["resolution"] != "inherit_input":
        spec_parts.append(f"- Target resolution: `{ospec['resolution']}`")
    if ospec.get("fps") is not None:
        spec_parts.append(f"- Target FPS: `{ospec['fps']}`")
    if ospec.get("frames") is not None:
        spec_parts.append(f"- Exact frame count: `{ospec['frames']}` frames (`{ospec.get('duration_sec')}s`)")
    elif ospec.get("duration_sec") is not None:
        spec_parts.append(f"- Target duration: `{ospec['duration_sec']}s`")
    if ospec.get("has_audio"):
        lufs = ospec.get("loudness_lufs")
        lufs_str = f" (target integrated loudness `{lufs[0]}..{lufs[1]} LUFS`)" if isinstance(lufs, list) and len(lufs) == 2 else ""
        spec_parts.append(f"- Audio required: YES (`48 kHz` AAC stereo/clean mix){lufs_str}.")
    else:
        spec_parts.append("- Audio required: NO (silent MP4).")

    env_block = (
        "## Offline Classical Computing & Rendering Environment\n"
        "- This is a **pure-code offline benchmark**: you MUST use only classical algorithms, DSP, procedural graphics, "
        "and offline renderers/libraries. **ZERO pretrained neural generation, perception, segmentation, inpainting, "
        "super-resolution, optical-flow neural nets, or TTS/audio neural weights**, and **ZERO internet downloads**.\n"
        "- Available local tools on this NVIDIA H100 node:\n"
        "  - `python3` (`numpy`, `scipy`, `cv2`, `PIL`, `matplotlib`, `cairosvg`, `skimage`, `soundfile`, `moderngl`, `PyOpenGL`)\n"
        "  - `ffmpeg` / `ffprobe` (video/audio decoding, filtering, compositing, encoding, loudness measurement)\n"
        "  - `blender` 4.5 LTS (`blender -b -P ...`) with Cycles GPU (`OPTIX` on H100 — enable ONLY `OPTIX` GPU devices, never CPU+GPU together, and set `use_persistent_data = True`; disable OIDN neural denoiser if forbidden by the task)\n"
        "  - `node` + offline `three` & `playwright` (`NODE_PATH` and `PLAYWRIGHT_BROWSERS_PATH` are pre-configured; no CDN)\n"
    )

    if view["num_turns"] > 1:
        ti = view["turn_index"]
        tot = view["num_turns"]
        prior_block = ""
        if view["completed_turns"]:
            lines = [f"  - Turn {idx}: {txt}" for idx, txt in enumerate(view["completed_turns"], 1)]
            prior_block = (
                "\n### Completed Prior Turns (workspace already reflects your previous work)\n"
                + "\n".join(lines) + "\n"
            )
        task_block = (
            f"## Task `{view['task_id']}` — Multi-Turn Production (**Turn {ti} of {tot}**)\n"
            f"### Shared Setup\n{view['shared_instruction']}\n"
            + prior_block
            + f"\n### Active Instruction for Turn {ti} (EXECUTE THIS NOW)\n{view['active_turn_prompt']}\n"
        )
    else:
        task_block = (
            f"## Task `{view['task_id']}`\n"
            f"{view['shared_instruction']}\n"
        )

    return (
        "You are participating in an automated pure-code video creation, editing, restoration, and engineering benchmark.\n\n"
        + task_block + "\n"
        + "## Inputs & Access Policy\n" + "\n".join(access_lines) + "\n\n"
        + "## Required Output Specification\n" + "\n".join(spec_parts) + "\n\n"
        + env_block + "\n"
        + "## Working Practices\n"
        + "1. Write clean, modular, reproducible code inside the workspace.\n"
        + "2. Checkpoint-first delivery: as soon as your first working render finishes, write it to `./output.mp4` "
        + "(and any required auxiliary files like `.npz`/`.json`/`.wav`/`.srt` at the workspace root), then overwrite on each refinement pass.\n"
        + "3. Visually inspect rendered frames / contact sheets (and verify audio waveforms/loudness if audio is required) before finishing.\n"
        + "4. Ensure `./output.mp4` exists at the workspace root, strictly matches the required contract, and no background processes remain running.\n"
    )


def _ffprobe_media(path: Path) -> dict:
    if not path.is_file() or path.stat().st_size < 1024:
        return {"ok": False, "error": "missing_or_tiny"}
    try:
        p = subprocess.run(
            [FFPROBE_BIN, "-v", "error", "-show_format", "-show_streams", "-count_frames", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=45,
        )
        if p.returncode != 0:
            return {"ok": False, "error": f"ffprobe_rc={p.returncode}: {p.stderr[-300:]}"}
        info = json.loads(p.stdout)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

    vstreams = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
    astreams = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    if not vstreams:
        return {"ok": False, "error": "no_video_stream"}
    vs = vstreams[0]
    w = int(vs.get("width") or 0)
    h = int(vs.get("height") or 0)
    nb_str = vs.get("nb_read_frames") or vs.get("nb_frames") or "0"
    try:
        nb_frames = int(nb_str)
    except Exception:
        nb_frames = 0
    fps = 0.0
    for fk in ("avg_frame_rate", "r_frame_rate"):
        fr = str(vs.get(fk) or "")
        if "/" in fr:
            num, den = fr.split("/", 1)
            if float(den) > 0:
                val = float(num) / float(den)
                if val > 0:
                    fps = round(val, 3)
                    break
    dur = float((info.get("format") or {}).get("duration") or vs.get("duration") or 0.0)
    if nb_frames == 0 and dur > 0 and fps > 0:
        nb_frames = int(round(dur * fps))
    return {
        "ok": w > 0 and h > 0 and nb_frames > 0,
        "width": w,
        "height": h,
        "nb_frames": nb_frames,
        "fps": fps,
        "duration_sec": round(dur, 3),
        "video_codec": vs.get("codec_name"),
        "pix_fmt": vs.get("pix_fmt"),
        "has_audio": len(astreams) > 0,
        "audio_codec": astreams[0].get("codec_name") if astreams else None,
        "audio_sample_rate": int(astreams[0].get("sample_rate") or 0) if astreams else 0,
        "audio_channels": int(astreams[0].get("channels") or 0) if astreams else 0,
        "size_bytes": path.stat().st_size,
    }


def check_v3_deliverable(mp4_path: Path, task: dict, work_dir: Path, turn_idx: int | None = None) -> dict:
    probe = _ffprobe_media(mp4_path)
    if not probe.get("ok"):
        return {"status": "FAIL", "flags": [probe.get("error", "decode_fail")], "probe": probe}

    flags = []
    ospec = task["output_spec"]

    # Resolution check (when fixed:WxH)
    res_spec = str(ospec.get("resolution") or "")
    m_res = re.match(r"fixed:(\d+)x(\d+)$", res_spec)
    if m_res:
        ew, eh = int(m_res.group(1)), int(m_res.group(2))
        if (probe["width"], probe["height"]) != (ew, eh):
            flags.append(f"res_mismatch:{probe['width']}x{probe['height']}!={ew}x{eh}")

    # Frame count & FPS checks (skip final full-length check on intermediate multi-turn G01-G06 locked-prefix turns)
    is_intermediate_prefix = (
        turn_idx is not None
        and int(task.get("num_turns", 1)) > 1
        and turn_idx < int(task.get("num_turns", 1))
        and task["op_family"] == "G1"
    )
    if not is_intermediate_prefix:
        if isinstance(ospec.get("fps"), (int, float)):
            efps = float(ospec["fps"])
            if abs(probe["fps"] - efps) > 0.5:
                flags.append(f"fps_mismatch:{probe['fps']}!={efps}")
        if isinstance(ospec.get("frames"), int):
            ef = int(ospec["frames"])
            if abs(probe["nb_frames"] - ef) > 2:
                flags.append(f"frames_mismatch:{probe['nb_frames']}!={ef}")
        elif isinstance(ospec.get("duration_sec"), (int, float)):
            ed = float(ospec["duration_sec"])
            if abs(probe["duration_sec"] - ed) > max(1.0, ed * 0.10):
                flags.append(f"dur_mismatch:{probe['duration_sec']}s!={ed}s")
        elif isinstance(ospec.get("duration_sec"), (list, tuple)) and len(ospec["duration_sec"]) == 2:
            d_lo, d_hi = float(ospec["duration_sec"][0]), float(ospec["duration_sec"][1])
            if not (d_lo - 0.15 <= probe["duration_sec"] <= d_hi + 0.15):
                flags.append(f"dur_range_mismatch:{probe['duration_sec']}s!=[{d_lo},{d_hi}]s")
            if isinstance(ospec.get("fps"), (int, float)):
                efps = float(ospec["fps"])
                f_lo, f_hi = int(round(d_lo * efps)) - 2, int(round(d_hi * efps)) + 2
                if not (f_lo <= probe["nb_frames"] <= f_hi):
                    flags.append(f"frames_range_mismatch:{probe['nb_frames']}!=[{int(round(d_lo * efps))},{int(round(d_hi * efps))}]")

    # Audio check
    if ospec.get("has_audio") is True and not probe["has_audio"]:
        flags.append("missing_required_audio")

    # Auxiliary deliverables mentioned explicitly in output_contract
    oc = task.get("output_contract", "")
    missing_aux = []
    if not is_intermediate_prefix:
        for aux in ("depth.npz", "normal.npz", "inst_id.npz", "gbuffer_meta.json", "frame_years.json",
                    "trajectory_se2.json", "forces_report.json", "route_trace.json", "edl.json",
                    "mix_dialogue.wav", "mix_music.wav", "mix_sfx.wav"):
            if aux in oc and not (work_dir / aux).is_file():
                missing_aux.append(aux)
    if missing_aux:
        flags.append("missing_aux:" + ",".join(missing_aux))

    return {
        "status": "PASS" if not flags else "FAIL",
        "flags": flags,
        "probe": probe,
    }


def _non_docstring_py_strings(src: str) -> list[str]:
    tree = ast.parse(src)
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                doc_ids.add(id(first.value))
    return [
        n.value for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc_ids
    ]


def audit_viewer_reads(work: Path, task: dict) -> dict:
    """Strict AST audit ensuring zero code opens/reads `viewer_only` assets (`J02/J16/J17/J18`)."""
    viewer_files = [f["path"] for f in task.get("input_spec", {}).get("files", []) if f.get("access") == "viewer_only"]
    if not viewer_files:
        return {"applicable": False, "violations": 0, "matches": []}

    patterns = [r"viewer/"] + [re.escape(Path(vf).name) for vf in viewer_files]
    matches = []
    for p in work.rglob("*"):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf not in (".py", ".js", ".mjs", ".cjs", ".ts", ".sh", ".glsl", ".frag", ".vert"):
            continue
        if any(part in SKIP_DIRS for part in p.relative_to(work).parts):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if suf == ".py":
            try:
                scan_text = "\n".join(_non_docstring_py_strings(txt))
            except Exception:
                scan_text = re.sub(r"#.*", "", txt)
        elif suf == ".sh":
            scan_text = re.sub(r"#.*", "", txt)
        else:
            scan_text = re.sub(r"//.*", "", txt)
            scan_text = re.sub(r"/\*.*?\*/", "", scan_text, flags=re.S)
        rel_name = str(p.relative_to(work))
        for pat in patterns:
            if re.search(pat, scan_text, flags=re.I):
                matches.append({"file": rel_name, "pattern": pat})
                break
    return {"applicable": True, "violations": len(matches), "matches": matches}


def collect_code_stats(work: Path) -> dict:
    files, total_loc, funcs = 0, 0, 0
    exts: dict[str, int] = {}
    for p in work.rglob("*"):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf not in (".py", ".js", ".mjs", ".cjs", ".ts", ".html", ".glsl", ".frag", ".vert", ".sh"):
            continue
        if any(part in SKIP_DIRS for part in p.relative_to(work).parts):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        lines = [l for l in txt.splitlines() if l.strip()]
        files += 1
        total_loc += len(lines)
        exts[suf] = exts.get(suf, 0) + 1
        if suf == ".py":
            try:
                tree = ast.parse(txt)
                funcs += sum(1 for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)))
            except Exception:
                pass
    return {"code_files": files, "total_loc": total_loc, "ast_defs": funcs, "by_ext": exts}


def parse_native_oauth_telemetry(home: Path, logs_dir: Path, tool: str, model_slug: str) -> tuple[dict, list[dict]]:
    if tool == "nvapi":
        tp = home / "nvapi_telemetry.json"
        st = _read_json_safe(tp) if tp.is_file() else {}
        in_t = int(st.get("input_tokens") or 0)
        out_t = int(st.get("output_tokens") or 0)
        calls = int(st.get("turns") or 0)
        return {
            "calls": calls, "ok_calls": calls, "input_tokens": in_t, "output_tokens": out_t,
            "cache_read_tokens": 0, "cache_write_tokens": 0, "reasoning_tokens": 0,
            "cost_usd": round((in_t * 2.0 + out_t * 10.0) / 1e6, 4),
            "finish_reason": st.get("finish_reason", "unknown"),
        }, []
    per_call: list[dict] = []

    if tool == "claude":
        by_mid: dict[str, dict] = {}
        models_obs: set[str] = set()
        proj_dir = home / ".claude" / "projects"
        if proj_dir.is_dir():
            for jf in sorted(proj_dir.rglob("*.jsonl")):
                try:
                    for idx, ln in enumerate(jf.read_text(encoding="utf-8", errors="ignore").splitlines()):
                        ln = ln.strip()
                        if not ln.startswith("{"):
                            continue
                        ev = json.loads(ln)
                        msg = ev.get("message") if isinstance(ev.get("message"), dict) else ev
                        if not isinstance(msg, dict) or "usage" not in msg:
                            continue
                        u = msg.get("usage") or {}
                        if not isinstance(u, dict):
                            continue
                        mname = str(msg.get("model") or "")
                        if mname:
                            models_obs.add(mname)
                        mid = f"{jf.stem}:{msg.get('id') or idx}"
                        out_t = int(u.get("output_tokens") or 0)
                        think_t = int((u.get("output_tokens_details") or {}).get("thinking_tokens") or 0)
                        prev = by_mid.get(mid)
                        if prev is None or (out_t, think_t) >= (prev["output_tokens"], prev["thinking_tokens"]):
                            cc = u.get("cache_creation") or {}
                            by_mid[mid] = {
                                "call_id": mid,
                                "timestamp": ev.get("timestamp"),
                                "model": mname,
                                "input_tokens": int(u.get("input_tokens") or 0),
                                "cache_read_tokens": int(u.get("cache_read_input_tokens") or 0),
                                "cache_write_tokens": int(u.get("cache_creation_input_tokens") or 0),
                                "ephemeral_1h_write_tokens": int(cc.get("ephemeral_1h_input_tokens") or 0),
                                "output_tokens": out_t,
                                "thinking_tokens": think_t,
                            }
                except Exception:
                    continue

        cli_cost = 0.0
        fb_calls = fb_in = fb_cr = fb_cw = fb_out = 0
        for sf in sorted(logs_dir.rglob("stdout.txt")):
            try:
                for ln in sf.read_text(encoding="utf-8", errors="ignore").splitlines():
                    ln = ln.strip()
                    if not ln.startswith("{"):
                        continue
                    ev = json.loads(ln)
                    if ev.get("type") == "result":
                        cli_cost += float(ev.get("total_cost_usd") or 0.0)
                        fb_calls += int(ev.get("num_turns") or 0)
                        u = ev.get("usage") or {}
                        fb_in += int(u.get("input_tokens") or 0)
                        fb_cr += int(u.get("cache_read_input_tokens") or 0)
                        fb_cw += int(u.get("cache_creation_input_tokens") or 0)
                        fb_out += int(u.get("output_tokens") or 0)
            except Exception:
                continue

        per_call = sorted(by_mid.values(), key=lambda c: (str(c.get("timestamp") or "~"), str(c.get("call_id") or "")))
        if per_call:
            calls = len(per_call)
            uncached_in = sum(c["input_tokens"] for c in per_call)
            cache_read = sum(c["cache_read_tokens"] for c in per_call)
            cache_write = sum(c["cache_write_tokens"] for c in per_call)
            out_tok = sum(c["output_tokens"] for c in per_call)
            think_tok = sum(c["thinking_tokens"] for c in per_call)
        else:
            calls = fb_calls
            uncached_in, cache_read, cache_write, out_tok, think_tok = fb_in, fb_cr, fb_cw, fb_out, 0

        total_prompt = uncached_in + cache_read + cache_write
        cache_hit = round(cache_read / max(1, total_prompt), 4) if total_prompt > 0 else 0.0
        p56 = PRICING_TABLE["opus-5-6"]
        est_56 = uncached_in * p56["in"] + out_tok * p56["out"] + cache_read * p56["cache_read"] + cache_write * p56["cache_write"]
        cost_usd = round(cli_cost if cli_cost > 0 else est_56, 4)
        return {
            "auth_mode": "anthropic_enterprise_oauth",
            "calls": calls,
            "ok_calls": calls,
            "cost_usd": cost_usd,
            "cli_reported_cost_usd": round(cli_cost, 4),
            "api_est_cost_usd": round(est_56, 4),
            "cache_hit_rate": cache_hit,
            "input_tokens": uncached_in,
            "total_prompt_tokens": total_prompt,
            "output_tokens": out_tok,
            "thinking_tokens": think_tok,
            "cache_read_tokens": cache_read,
            "cache_write_tokens": cache_write,
            "models_observed": sorted(models_obs),
        }, per_call

    # Codex CLI (`gpt-6.3-astra`)
    by_resp: dict[str, dict] = {}
    thread_ids: set[str] = set()
    view_img_calls = 0
    sess_dir = home / ".codex" / "sessions"
    if sess_dir.is_dir():
        for jf in sorted(sess_dir.rglob("*.jsonl")):
            try:
                for idx, ln in enumerate(jf.read_text(encoding="utf-8", errors="ignore").splitlines()):
                    ln = ln.strip()
                    if not ln.startswith("{"):
                        continue
                    ev = json.loads(ln)
                    et = ev.get("type")
                    pl = ev.get("payload") or {}
                    if et == "token_usage_record" and isinstance(pl, dict):
                        u = pl.get("usage") or {}
                        if not isinstance(u, dict):
                            continue
                        tid = str(pl.get("thread_id") or "")
                        if tid:
                            thread_ids.add(tid)
                        rid = str(pl.get("response_id") or f"{jf.stem}:{idx}")
                        by_resp[rid] = {
                            "call_id": rid,
                            "timestamp": ev.get("timestamp"),
                            "thread_id": tid,
                            "input_tokens": int(u.get("input_tokens") or 0),
                            "cached_input_tokens": int(u.get("cached_input_tokens") or 0),
                            "cache_write_tokens": int(u.get("cache_write_tokens") or 0),
                            "output_tokens": int(u.get("output_tokens") or 0),
                            "reasoning_tokens": int(u.get("reasoning_output_tokens") or 0),
                        }
                    elif et == "response_item" and isinstance(pl, dict):
                        if pl.get("type") in ("function_call", "custom_tool_call") and str(pl.get("name") or "").lower() == "view_image":
                            view_img_calls += 1
            except Exception:
                continue

    per_call = sorted(by_resp.values(), key=lambda c: (str(c.get("timestamp") or "~"), str(c.get("call_id") or "")))
    if not per_call:
        for sf in sorted(logs_dir.rglob("stdout.txt")):
            try:
                for idx, ln in enumerate(sf.read_text(encoding="utf-8", errors="ignore").splitlines()):
                    ln = ln.strip()
                    if not ln.startswith("{"):
                        continue
                    ev = json.loads(ln)
                    if ev.get("type") == "turn.completed" and isinstance(ev.get("usage"), dict):
                        u = ev["usage"]
                        per_call.append({
                            "call_id": f"{sf.parent.name}:{idx}",
                            "input_tokens": int(u.get("input_tokens") or 0),
                            "cached_input_tokens": int(u.get("cached_input_tokens") or 0),
                            "cache_write_tokens": int(u.get("cache_write_tokens") or 0),
                            "output_tokens": int(u.get("output_tokens") or 0),
                            "reasoning_tokens": int(u.get("reasoning_output_tokens") or 0),
                        })
            except Exception:
                continue

    calls = len(per_call)
    total_in = sum(c["input_tokens"] for c in per_call)
    cache_read = sum(c["cached_input_tokens"] for c in per_call)
    uncached_in = max(0, total_in - cache_read)
    cache_write = sum(c["cache_write_tokens"] for c in per_call)
    out_tok = sum(c["output_tokens"] for c in per_call)
    reason_tok = sum(c["reasoning_tokens"] for c in per_call)
    cache_hit = round(cache_read / max(1, total_in), 4) if total_in > 0 else 0.0
    pa = PRICING_TABLE["gpt-6.3-astra"]
    est_cost = round(uncached_in * pa["in"] + out_tok * pa["out"] + cache_read * pa["cache_read"], 4)
    return {
        "auth_mode": "openai_chatgpt_ent26_oauth",
        "calls": calls,
        "ok_calls": calls,
        "cost_usd": est_cost,
        "cli_reported_cost_usd": 0.0,
        "api_est_cost_usd": est_cost,
        "cache_hit_rate": cache_hit,
        "input_tokens": total_in,
        "uncached_input_tokens": uncached_in,
        "total_prompt_tokens": total_in,
        "output_tokens": out_tok,
        "reasoning_tokens": reason_tok,
        "thinking_tokens": reason_tok,
        "cache_read_tokens": cache_read,
        "cache_write_tokens": cache_write,
        "subagent_threads": max(0, len(thread_ids) - 1),
        "rollout_view_image_calls": view_img_calls,
        "models_observed": ["gpt-6.3-astra"] if calls > 0 else [],
    }, per_call


def parse_unified_trajectory(stdout_path: Path, tool: str, home: Path | None = None) -> dict:
    if tool == "nvapi":
        tp = (home / "nvapi_telemetry.json") if home else None
        st = _read_json_safe(tp) if (tp and tp.is_file()) else {}
        return {
            "tool": "nvapi",
            "turns": int(st.get("turns") or 0),
            "compactions": 0,
            "bash_calls": int(st.get("bash_calls") or 0),
            "bash_errors": int(st.get("bash_errors") or 0),
            "read_calls": int(st.get("read_calls") or 0),
            "visual_self_inspections": int(st.get("visual_self_inspections") or 0),
            "edit_write_calls": int(st.get("edit_write_calls") or 0),
            "closed_loop_cycles": 0,
        }
    turns = compactions = bash_calls = bash_errors = read_calls = visual_self = edit_writes = closed_loops = 0
    stage = 0
    tool_id_kind: dict[str, str] = {}

    def _cls_read(fp: str):
        nonlocal read_calls, visual_self, stage
        read_calls += 1
        fl = (fp or "").lower()
        if any(ext in fl for ext in (".png", ".jpg", ".jpeg", ".webp")):
            if not ("/inputs/" in fl or fl.startswith("inputs/") or "/viewer/" in fl or fl.startswith("viewer/")):
                visual_self += 1
                if stage == 1:
                    stage = 2

    def _cls_bash(cmd_str: str):
        nonlocal bash_calls, stage
        bash_calls += 1
        if any(k in (cmd_str or "").lower() for k in ("blender", "render", "ffmpeg", "node ", "python")):
            stage = max(stage, 1)

    def _cls_edit():
        nonlocal edit_writes, closed_loops, stage
        edit_writes += 1
        if stage == 2:
            closed_loops += 1
            stage = 0

    if stdout_path.is_file():
        for line in stdout_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            etype = str(ev.get("type") or "")
            if "compact" in etype.lower() or "compact" in str(ev.get("subtype") or "").lower():
                compactions += 1
            if tool == "claude":
                if etype == "assistant" or ev.get("role") == "assistant":
                    turns += 1
                    blocks = (ev.get("message") or ev).get("content") or []
                    if isinstance(blocks, list):
                        for blk in blocks:
                            if isinstance(blk, dict) and blk.get("type") in ("tool_use", "tool_call"):
                                name = str(blk.get("name") or "").lower()
                                inp = blk.get("input") or blk.get("arguments") or {}
                                if isinstance(inp, str):
                                    try:
                                        inp = json.loads(inp)
                                    except Exception:
                                        inp = {"raw": inp}
                                tool_id_kind[str(blk.get("id") or "")] = name
                                if name in ("bash", "shell", "exec", "terminal"):
                                    _cls_bash(str(inp.get("command") or inp.get("cmd") or ""))
                                elif name in ("read", "read_file", "view_image"):
                                    _cls_read(str(inp.get("file_path") or inp.get("path") or ""))
                                elif name in ("write", "edit", "multiedit", "write_file", "str_replace"):
                                    _cls_edit()
                elif etype == "user" or ev.get("role") == "tool":
                    for blk in ((ev.get("message") or ev).get("content") or []):
                        if isinstance(blk, dict) and blk.get("type") == "tool_result":
                            if blk.get("is_error") and tool_id_kind.get(str(blk.get("tool_use_id") or "")) in ("bash", "shell", "exec"):
                                bash_errors += 1
            elif tool == "codex":
                if etype == "turn.completed":
                    turns += 1
                elif etype == "item.completed":
                    item = ev.get("item") or {}
                    itype = str(item.get("type") or "")
                    if itype == "command_execution":
                        _cls_bash(str(item.get("command") or ""))
                        if int(item.get("exit_code") or 0) != 0:
                            bash_errors += 1
                    elif itype == "file_change":
                        _cls_edit()
                    elif itype in ("local_image", "image_view", "view_image"):
                        _cls_read(str(item.get("path") or item.get("file_path") or ".png"))

    if tool == "codex" and visual_self == 0 and home is not None:
        sess_dir = home / ".codex" / "sessions"
        if sess_dir.is_dir():
            for jf in sorted(sess_dir.rglob("*.jsonl")):
                try:
                    for ln in jf.read_text(encoding="utf-8", errors="ignore").splitlines():
                        if "view_image" not in ln:
                            continue
                        ev = json.loads(ln)
                        pl = ev.get("payload") or {}
                        if ev.get("type") == "response_item" and pl.get("type") in ("function_call", "custom_tool_call"):
                            if str(pl.get("name") or "").lower() == "view_image":
                                _cls_read(str(pl.get("arguments") or ".png"))
                except Exception:
                    continue

    return {
        "tool": tool,
        "turns": turns,
        "compactions": compactions,
        "bash_calls": bash_calls,
        "bash_errors": bash_errors,
        "read_calls": read_calls,
        "visual_self_inspections": visual_self,
        "edit_write_calls": edit_writes,
        "closed_loop_cycles": closed_loops,
    }


class DeliverableWatcher:
    """Snapshots EVERY distinct decodable ./output.mp4 checkpoint (v01..vNN) for ACL 5-tuple forensics."""

    def __init__(self, work: Path, home: Path, logs_dir: Path, snap_root: Path, task: dict, tool: str, model_slug: str, job_t0: float, turn_idx: int | None = None):
        self.work = work
        self.home = home
        self.logs_dir = logs_dir
        self.snap_root = snap_root
        self.task = task
        self.tool = tool
        self.model_slug = model_slug
        self.job_t0 = job_t0
        self.turn_idx = turn_idx
        self.deliv_path = work / "output.mp4"
        self.stop_ev = threading.Event()
        self.lock = threading.Lock()
        self.last_sig = None
        self.version = 0
        self.ticks = 0
        self.latest_valid_path: Path | None = None
        self.trace: list[dict] = []
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self.stop_ev.set()
        self._thread.join(timeout=8.0)

    def _loop(self):
        while not self.stop_ev.is_set():
            try:
                self.ticks += 1
                if self.ticks % 4 == 0:
                    sync_oauth_for_tool(self.home, self.tool)
                self._tick()
            except Exception:
                pass
            self.stop_ev.wait(4.0)

    def _tick(self):
        if not self.deliv_path.is_file():
            return
        st = self.deliv_path.stat()
        if st.st_size < 4096 or (time.time() - st.st_mtime) < 1.5:
            return
        sig = (st.st_size, int(st.st_mtime * 10))
        if sig == self.last_sig:
            return
        fhash = sha256_file(self.deliv_path)
        if self.trace and self.trace[-1].get("sha256") == fhash:
            self.last_sig = sig
            return
        chk = check_v3_deliverable(self.deliv_path, self.task, self.work, turn_idx=self.turn_idx)
        self.last_sig = sig
        if not chk.get("probe", {}).get("ok"):
            return

        with self.lock:
            self.version += 1
            vtag = f"v{self.version:02d}" if self.turn_idx is None else f"t{self.turn_idx}_v{self.version:02d}"
            vdir = self.snap_root / vtag
            vdir.mkdir(parents=True, exist_ok=True)
            dst = vdir / "output.mp4"
            shutil.copy2(self.deliv_path, dst)
            if chk.get("status") == "PASS":
                self.latest_valid_path = dst
            ps, _ = parse_native_oauth_telemetry(self.home, self.logs_dir, self.tool, self.model_slug)
            self.trace.append({
                "version_tag": vtag,
                "turn": self.turn_idx or 1,
                "version": self.version,
                "valid_spec": chk.get("status") == "PASS",
                "flags": chk.get("flags") or [],
                "elapsed_s": round(time.time() - self.job_t0, 1),
                "cost_usd": round(float(ps.get("cost_usd") or 0.0), 4),
                "calls": int(ps.get("calls") or 0),
                "total_prompt_tokens": int(ps.get("total_prompt_tokens") or 0),
                "output_tokens": int(ps.get("output_tokens") or 0),
                "thinking_tokens": int(ps.get("thinking_tokens") or 0),
                "sha256": fhash,
            })


def setup_agent_command(model_cfg: dict, home: Path, work: Path, prompt: str, gpu_id: int, effort_override: str = "") -> tuple[list[str], dict, str | None, str]:
    tool = model_cfg["tool"]
    model_id = model_cfg["model_id"]
    effort = effort_override or model_cfg.get("effort", "max")
    home.mkdir(parents=True, exist_ok=True)
    work_resolved = str(work.resolve())

    env = dict(os.environ)
    for drop in (
        "OPENAI_API_KEY", "OPENAI_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL", "GEMINI_API_KEY", "GOOGLE_API_KEY", "KIMI_API_KEY",
        "MOONSHOT_API_KEY", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX",
    ):
        env.pop(drop, None)
    env["EVAL_HOME"] = str(home)
    env["EVAL_WORK"] = work_resolved
    env["CV_RENDER_ENV"] = str(RENDER_ENV)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    if tool == "claude":
        cdir = home / ".claude"
        cdir.mkdir(parents=True, exist_ok=True)
        sync_claude_oauth(cdir / ".credentials.json")

        master_cj = _read_json_safe(CLAUDE_MASTER_JSON)
        clean_cj = {
            "hasCompletedOnboarding": True,
            "projects": {
                work_resolved: {
                    "allowedTools": [],
                    "hasTrustDialogAccepted": True,
                    "hasCompletedProjectOnboarding": True,
                }
            },
        }
        for k in ("oauthAccount", "userID", "firstStartTime"):
            if k in master_cj:
                clean_cj[k] = master_cj[k]
        cj_bytes = (json.dumps(clean_cj, indent=2) + "\n").encode("utf-8")
        _atomic_write_bytes(home / ".claude.json", cj_bytes, 0o600)
        _atomic_write_bytes(cdir / ".claude.json", cj_bytes, 0o600)

        (cdir / "settings.json").write_text(json.dumps({
            "model": model_id,
            "effortLevel": effort,
            "autoCompactWindow": 1000000,
        }, indent=2) + "\n", encoding="utf-8")

        env["ANTHROPIC_MODEL"] = model_id
        env["CLAUDE_CODE_SUBAGENT_MODEL"] = model_id
        env["ANTHROPIC_SMALL_FAST_MODEL"] = model_id
        for alias in ("OPUS", "SONNET", "HAIKU"):
            env[f"ANTHROPIC_DEFAULT_{alias}_MODEL"] = model_id

        cmd = [
            "bash", str(SANDBOX_SH),
            CLAUDE_BIN, "-p",
            "--model", model_id,
            "--effort", effort,
            "--dangerously-skip-permissions",
            "--output-format", "stream-json",
            "--verbose",
        ]
        return cmd, env, prompt, "claude"

    if tool == "codex":
        cdir = home / ".codex"
        for sub in ("tmp", ".tmp", "shell_snapshots", "log", "db-backups", "mcp-oauth-locks", "sessions"):
            (cdir / sub).mkdir(parents=True, exist_ok=True)
        for name in ("packages", "models_cache.json", "installation_id", "version.json", "cloud-config-bundle-cache.json"):
            src_p = CODEX_PERSIST_DIR / name
            dst_p = cdir / name
            if src_p.exists() and not dst_p.exists() and not dst_p.is_symlink():
                dst_p.symlink_to(src_p)
        sync_codex_oauth(cdir / "auth.json")
        (cdir / "config.toml").write_text(
            f'model = "{model_id}"\n'
            f'model_reasoning_effort = "{effort}"\n'
            "model_context_window = 1000000\n"
            'approval_policy = "never"\n'
            'sandbox_mode = "danger-full-access"\n'
            "check_for_update_on_startup = false\n\n"
            '[projects."/tmp"]\n'
            'trust_level = "trusted"\n\n'
            f'[projects."{work_resolved}"]\n'
            'trust_level = "trusted"\n\n'
            "[analytics]\n"
            "enabled = false\n",
            encoding="utf-8",
        )
        cmd = [
            "bash", str(SANDBOX_SH),
            CODEX_BIN, "--no-daemon", "exec",
            "--skip-git-repo-check",
            "--json",
            "-C", work_resolved,
            prompt,
        ]
        return cmd, env, None, "codex"


    if tool == "nvapi":
        telem_path = home / "nvapi_telemetry.json"
        agent_py = str(SCRIPT_DIR / "nvapi_agent.py")
        cmd = [
            "bash", str(SANDBOX_SH),
            PYTHON_BIN, "-u", agent_py,
            "--model-id", model_id,
            "--work", work_resolved,
            "--max-turns", "65",
            "--timeout-s", str(int(os.environ.get("CV_NVAPI_TURN_TIMEOUT_S", "1800"))),
            "--telemetry-out", str(telem_path),
            "--seed-tag", f"{model_id}:{Path(work_resolved).name}",
        ]
        return cmd, env, prompt, "nvapi"

    raise ValueError(f"Unsupported OAuth tool: {tool}")


def _archive_code_tar(work: Path, dst_tar: Path) -> None:
    code_exts = {".py", ".js", ".mjs", ".cjs", ".ts", ".html", ".css", ".glsl", ".frag", ".vert", ".sh", ".json", ".yaml", ".yml", ".toml", ".svg"}
    try:
        with tarfile.open(dst_tar, "w:gz") as tf:
            for p in sorted(work.rglob("*")):
                if not p.is_file():
                    continue
                rel = p.relative_to(work)
                if any(part in SKIP_DIRS for part in rel.parts):
                    continue
                if p.suffix.lower() in code_exts and p.stat().st_size < 4 * 1024 * 1024:
                    tf.add(p, arcname=str(rel))
    except Exception:
        pass


def _archive_sessions_tar(home: Path, tool: str, dst_tar: Path) -> None:
    root = (home / ".claude" / "projects") if tool == "claude" else (home / ".codex" / "sessions")
    if not root.is_dir():
        return
    try:
        with tarfile.open(dst_tar, "w:gz") as tf:
            for p in sorted(root.rglob("*.jsonl")):
                if p.is_file():
                    tf.add(p, arcname=str(p.relative_to(root)))
    except Exception:
        pass


def _diff_stats_text(old_txt: str, new_txt: str) -> dict:
    old_lines = old_txt.splitlines()
    new_lines = new_txt.splitlines()
    diff = list(difflib.unified_diff(old_lines, new_lines, lineterm=""))
    added = sum(1 for ln in diff if ln.startswith("+") and not ln.startswith("+++"))
    removed = sum(1 for ln in diff if ln.startswith("-") and not ln.startswith("---"))
    return {
        "old_lines": len(old_lines),
        "new_lines": len(new_lines),
        "added": added,
        "removed": removed,
        "changed_ratio": round(min(1.0, max(added, removed) / max(1, len(old_lines))), 4),
    }


def _render_starter_baseline(work: Path, starter_name: str, gpu_id: int, logs_dir: Path) -> tuple[bool, int]:
    env = dict(os.environ)
    env["EVAL_WORK"] = str(work)
    env["EVAL_HOME"] = str(logs_dir / "starter_home")
    (logs_dir / "starter_home").mkdir(parents=True, exist_ok=True)
    env["CV_RENDER_ENV"] = str(RENDER_ENV)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    txt = (work / starter_name).read_text(encoding="utf-8", errors="ignore")
    if starter_name.endswith(".mjs") or starter_name.endswith(".js"):
        inner = ["node", starter_name]
    elif "import bpy" in txt or "from bpy" in txt:
        inner = [str(RENDER_ENV / "bin" / "blender"), "-b", "--factory-startup", "-P", starter_name]
    else:
        inner = [PYTHON_BIN, starter_name]
    cmd = ["bash", str(SANDBOX_SH)] + inner
    try:
        p = subprocess.run(cmd, cwd=str(work), env=env, capture_output=True, text=True, timeout=420)
        (logs_dir / "turn0_stdout.txt").write_text(p.stdout[-8000:], encoding="utf-8")
        (logs_dir / "turn0_stderr.txt").write_text(p.stderr[-8000:], encoding="utf-8")
        return (p.returncode == 0 and (work / "output.mp4").is_file()), p.returncode
    except Exception as exc:
        (logs_dir / "turn0_stderr.txt").write_text(str(exc), encoding="utf-8")
        return False, -1


def _run_diag_sheet(mp4_path: Path, diag_dir: Path, has_audio: bool) -> None:
    if not CVPROBE_PY.is_file() or not mp4_path.is_file():
        return
    env = dict(os.environ)
    env["CV_RENDER_ENV"] = str(RENDER_ENV)
    env["PYTHONNOUSERSITE"] = "1"
    try:
        subprocess.run([PYTHON_BIN, str(CVPROBE_PY), "inspect-vid", str(mp4_path), "--out", str(diag_dir / "diag_vid.jpg")],
                       capture_output=True, timeout=90, env=env)
        if has_audio:
            subprocess.run([PYTHON_BIN, str(CVPROBE_PY), "inspect-av", str(mp4_path), "--out", str(diag_dir / "diag_av.jpg")],
                           capture_output=True, timeout=90, env=env)
    except Exception:
        pass


def stage_task_inputs(task: dict, tasks_dir: Path, work: Path) -> list[str]:
    """Copy verified materialized task files preserving exact relative paths (`inputs/`, `viewer/`, `work/`)."""
    staged = []
    files = task.get("input_spec", {}).get("files") or []
    tdir = tasks_dir / task["id"]
    for fobj in files:
        rel = fobj["path"]
        src = tdir / rel
        if not src.exists():
            raise FileNotFoundError(f"Task {task['id']} missing materialized input: {src}")
        dst = work / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
        staged.append(rel)
    return staged


def classify_failure(valid: bool, audit: dict, final_chk: dict, timed_out: bool, abort_reason: str | None, px: dict, traj: dict, has_deliv: bool) -> str:
    if valid and int(audit.get("violations", 0)) == 0:
        return "passed"
    if valid and int(audit.get("violations", 0)) > 0:
        return "viewer_only_violation"
    if int(px.get("calls") or 0) == 0 and int(traj.get("turns") or 0) == 0:
        return "api_or_cli_startup_error"
    is_to = timed_out or bool(abort_reason and "timeout" in str(abort_reason))
    flags = final_chk.get("flags") or []
    if is_to:
        if not has_deliv:
            return "timeout_no_output"
        return f"timeout_invalid_spec:{','.join(str(x) for x in flags[:3]) or 'unknown'}"
    if not has_deliv:
        return "no_output_early_exit"
    return f"invalid_spec:{','.join(str(x) for x in flags[:3]) or 'unknown'}"


def run_v3_bare_task(
    blueprint_jsonl: Path,
    tasks_dir: Path,
    task_id: str,
    model_slug: str,
    out_root: Path,
    gpu_id: int,
    timeout_s: float = 5400.0,
    effort: str = "",
    clean: bool = False,
) -> dict:
    tasks_by_id = {json.loads(ln)["id"]: json.loads(ln) for ln in blueprint_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()}
    if task_id not in tasks_by_id:
        raise ValueError(f"Unknown task_id {task_id}")
    if model_slug not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_slug {model_slug}")

    task = tasks_by_id[task_id]
    model_cfg = dict(MODEL_REGISTRY[model_slug])
    effective_effort = effort or model_cfg["effort"]

    run_dir = (out_root / model_slug / task_id).resolve()
    if clean and run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    diag_dir = run_dir / "final_diag"
    logs_out_dir = run_dir / "logs"
    snaps_out_dir = run_dir / "snapshots"
    aux_out_dir = run_dir / "aux_deliverables"
    for d in (diag_dir, logs_out_dir, snaps_out_dir):
        d.mkdir(parents=True, exist_ok=True)

    scratch_base = Path(os.environ.get("CV_LOCAL_SCRATCH", "/tmp"))
    scratch_dir = Path(tempfile.mkdtemp(prefix=f"cv3_{model_slug.replace('.','_')}_{task_id}_", dir=str(scratch_base))).resolve()
    work = scratch_dir / "work"
    home = scratch_dir / "home"
    logs_dir = scratch_dir / "logs"
    for d in (work, home, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    resolved_tool = model_cfg["tool"]
    try:
        staged = stage_task_inputs(task, tasks_dir, work)
        num_turns = int(task.get("num_turns") or 1)
        is_code_edit = (task.get("input_permissions") == "source_code_editable")
        starter_root_name = None

        t0 = time.time()
        deliv_work = work / "output.mp4"
        deliv_final = run_dir / "output.mp4"
        multiturn_trace: list[dict] = []
        snapshots_trace: list[dict] = []
        agg_traj = {
            "tool": resolved_tool, "turns": 0, "compactions": 0,
            "bash_calls": 0, "bash_errors": 0, "read_calls": 0,
            "visual_self_inspections": 0, "edit_write_calls": 0, "closed_loop_cycles": 0,
        }
        last_jres = {"rc": 0, "timed_out": False, "abort_reason": None, "leftover_procs": 0, "stdout": str(logs_dir / "stdout.txt")}
        watcher_latest: Path | None = None

        if is_code_edit:
            code_files = [f["path"] for f in task["input_spec"]["files"] if f.get("access") == "source_code_editable"]
            if code_files:
                starter_rel = code_files[0]
                starter_root_name = Path(starter_rel).name
                shutil.copy2(work / starter_rel, work / starter_root_name)
                prev_src_txt = (work / starter_root_name).read_text(encoding="utf-8", errors="ignore")
                ok_t0, rc_t0 = _render_starter_baseline(work, starter_root_name, gpu_id, logs_dir)
                if ok_t0 and deliv_work.is_file():
                    shutil.copy2(deliv_work, run_dir / "turn0.mp4")
                _archive_code_tar(work, run_dir / "code_turn0.tar.gz")
                multiturn_trace.append({"turn": 0, "baseline_rendered": ok_t0, "rc": rc_t0})
            else:
                prev_src_txt = ""
        else:
            prev_src_txt = ""

        if num_turns > 1:
            per_turn_budget = max(900.0, timeout_s / float(num_turns))
            prompt_acc = []
            for ti in range(1, num_turns + 1):
                turn_log_dir = logs_dir / f"turn{ti}"
                turn_log_dir.mkdir(parents=True, exist_ok=True)
                tp = build_v3_prompt(task, turn_idx=ti - 1, starter_root_name=starter_root_name)
                prompt_acc.append(tp)
                (turn_log_dir / "prompt.md").write_text(tp, encoding="utf-8")
                cmd, env, stdin_text, resolved_tool = setup_agent_command(
                    model_cfg=model_cfg, home=home, work=work, prompt=tp, gpu_id=gpu_id, effort_override=effective_effort
                )
                watcher = DeliverableWatcher(work, home, logs_dir, snaps_out_dir, task, resolved_tool, model_slug, t0, turn_idx=ti)
                watcher.start()
                t_turn = time.time()

                def _should_abort_turn(elapsed_s: float, _tb=per_turn_budget):
                    total_net = time.time() - t0
                    if elapsed_s >= _tb or total_net >= timeout_s:
                        return f"net_timeout({total_net:.0f}s>={timeout_s:.0f}s)"
                    return None

                try:
                    tjres = jobrun.run_job(
                        cmd=cmd, job_dir=turn_log_dir, env=env, timeout_s=per_turn_budget + 360.0,
                        stdin_text=stdin_text, should_abort=_should_abort_turn,
                    )
                finally:
                    watcher.stop()
                    sync_oauth_for_tool(home, resolved_tool)

                last_jres = tjres
                snapshots_trace.extend(watcher.trace)
                if watcher.latest_valid_path is not None:
                    watcher_latest = watcher.latest_valid_path
                tchk = check_v3_deliverable(deliv_work, task, work, turn_idx=ti) if deliv_work.is_file() else {"status": "FAIL", "flags": ["missing"]}
                if deliv_work.is_file():
                    shutil.copy2(deliv_work, run_dir / f"turn{ti}.mp4")
                _archive_code_tar(work, run_dir / f"code_turn{ti}.tar.gz")

                dstats = None
                if starter_root_name and (work / starter_root_name).is_file():
                    new_src_txt = (work / starter_root_name).read_text(encoding="utf-8", errors="ignore")
                    dstats = _diff_stats_text(prev_src_txt, new_src_txt)
                    prev_src_txt = new_src_txt

                ttraj = parse_unified_trajectory(Path(tjres["stdout"]), resolved_tool, home=None)
                for tk in ("turns", "compactions", "bash_calls", "bash_errors", "read_calls", "visual_self_inspections", "edit_write_calls", "closed_loop_cycles"):
                    agg_traj[tk] += int(ttraj.get(tk) or 0)
                multiturn_trace.append({
                    "turn": ti,
                    "valid": tchk.get("status") == "PASS",
                    "flags": tchk.get("flags") or [],
                    "sha256": sha256_file(deliv_work) if deliv_work.is_file() else None,
                    "rc": tjres["rc"],
                    "timed_out": tjres["timed_out"],
                    "elapsed_s": round(time.time() - t_turn, 1),
                    "diff_vs_prev": dstats,
                })
            if resolved_tool == "codex" and agg_traj["visual_self_inspections"] == 0:
                extra_t = parse_unified_trajectory(Path("/nonexistent"), "codex", home=home)
                agg_traj["visual_self_inspections"] = extra_t["visual_self_inspections"]
                agg_traj["read_calls"] += extra_t["read_calls"]
            (logs_dir / "prompt.md").write_text("\n\n---\n\n".join(prompt_acc), encoding="utf-8")
            jres = last_jres
        else:
            prompt = build_v3_prompt(task, turn_idx=0, starter_root_name=starter_root_name)
            (logs_dir / "prompt.md").write_text(prompt, encoding="utf-8")
            cmd, env, stdin_text, resolved_tool = setup_agent_command(
                model_cfg=model_cfg, home=home, work=work, prompt=prompt, gpu_id=gpu_id, effort_override=effective_effort
            )
            watcher = DeliverableWatcher(work, home, logs_dir, snaps_out_dir, task, resolved_tool, model_slug, t0, turn_idx=None)
            watcher.start()

            def _should_abort(elapsed_s: float):
                if elapsed_s >= timeout_s:
                    return f"net_timeout({elapsed_s:.0f}s>={timeout_s:.0f}s)"
                return None

            try:
                jres = jobrun.run_job(
                    cmd=cmd, job_dir=logs_dir, env=env, timeout_s=timeout_s + 480.0,
                    stdin_text=stdin_text, should_abort=_should_abort,
                )
            finally:
                watcher.stop()
                sync_oauth_for_tool(home, resolved_tool)
            watcher_latest = watcher.latest_valid_path
            snapshots_trace = watcher.trace
            agg_traj = parse_unified_trajectory(Path(jres["stdout"]), resolved_tool, home=home)

        final_valid = False
        final_chk: dict = {}
        recovered_from_snapshot = False

        if deliv_work.is_file():
            final_chk = check_v3_deliverable(deliv_work, task, work, turn_idx=num_turns if num_turns > 1 else None)
            final_valid = (final_chk.get("status") == "PASS")
            shutil.copy2(deliv_work, deliv_final)

        if not final_valid and watcher_latest is not None and watcher_latest.is_file():
            chk2 = check_v3_deliverable(watcher_latest, task, work, turn_idx=num_turns if num_turns > 1 else None)
            if chk2.get("status") == "PASS":
                shutil.copy2(watcher_latest, deliv_final)
                final_valid = True
                final_chk = chk2
                recovered_from_snapshot = True

        # Preserve any auxiliary deliverables created at workspace root
        saved_aux = []
        for aux_name in AUX_DELIV_NAMES:
            ap = work / aux_name
            if ap.is_file():
                aux_out_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ap, aux_out_dir / aux_name)
                saved_aux.append(aux_name)

        if deliv_final.is_file():
            _run_diag_sheet(deliv_final, diag_dir, bool(task["output_spec"].get("has_audio")))

        px, per_call_turns = parse_native_oauth_telemetry(home, logs_dir, resolved_tool, model_slug)
        (logs_out_dir / "oauth_turns_telemetry.json").write_text(
            json.dumps({"summary": px, "calls": per_call_turns}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        _archive_sessions_tar(home, resolved_tool, logs_out_dir / "sessions.tar.gz")
        _archive_code_tar(work, run_dir / "code.tar.gz")
        try:
            with tarfile.open(logs_out_dir / "logs.tar.gz", "w:gz") as tf:
                for p in sorted(logs_dir.rglob("*")):
                    if p.is_file() and p.name in ("prompt.md", "stdout.txt", "stderr.txt", "turn0_stdout.txt", "turn0_stderr.txt"):
                        tf.add(p, arcname=str(p.relative_to(logs_dir)))
        except Exception:
            pass

        wall_s = round(time.time() - t0, 2)
        audit = audit_viewer_reads(work, task)
        code_stats = collect_code_stats(work)
        if agg_traj["turns"] == 0 and int(px.get("ok_calls") or 0) > 0:
            agg_traj["turns"] = int(px["ok_calls"])
        failure_cause = classify_failure(
            final_valid, audit, final_chk, jres["timed_out"], jres["abort_reason"], px, agg_traj, deliv_final.is_file()
        )

        result = {
            "schema_version": "codevideo_v3.4_run",
            "task_id": task_id,
            "split": task["split"],
            "group": task["group"],
            "op_family": task["op_family"],
            "num_turns": num_turns,
            "input_permissions": task["input_permissions"],
            "staged_inputs": staged,
            "mode": "bare_multiturn" if num_turns > 1 else "bare",
            "model_slug": model_slug,
            "model_id": model_cfg["model_id"],
            "cli_tool": resolved_tool,
            "effort": effective_effort,
            "gpu_id": gpu_id,
            "timeout_s": timeout_s,
            "valid_spec": final_valid,
            "true_svr": bool(final_valid and int(audit.get("violations", 0)) == 0),
            "recovered_from_snapshot": recovered_from_snapshot,
            "failure_cause": failure_cause,
            "deliverable": str(deliv_final) if deliv_final.is_file() else None,
            "deliverable_sha256": sha256_file(deliv_final) if deliv_final.is_file() else None,
            "aux_deliverables": saved_aux,
            "rc": jres["rc"],
            "timed_out": jres["timed_out"],
            "abort_reason": jres["abort_reason"],
            "leftover_procs": jres["leftover_procs"],
            "wall_s": wall_s,
            "real_cost_usd": round(float(px.get("cost_usd") or 0.0), 4),
            "telemetry": px,
            "code_stats": code_stats,
            "viewer_audit": audit,
            "trajectory": agg_traj,
            "snapshots_trace": snapshots_trace,
            "multiturn_trace": multiturn_trace if num_turns > 1 else [],
            "final_check": final_chk,
        }
        (run_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            f"[V3_BARE_DONE] {model_slug:15s} ({effective_effort:5s}) | {task_id} ({task['split']:4s}) | "
            f"svr={str(result['true_svr']):5s} | cause={failure_cause:24s} | wall={wall_s/60:5.1f}m | "
            f"cost=${result['real_cost_usd']:5.2f} | calls={px.get('calls',0):3d} | snaps={len(snapshots_trace)}",
            flush=True,
        )
        return result
    finally:
        sync_oauth_for_tool(home, resolved_tool)
        shutil.rmtree(scratch_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blueprint", required=True)
    ap.add_argument("--tasks-dir", required=True)
    ap.add_argument("--task-id", required=True)
    ap.add_argument("--model", required=True, choices=list(MODEL_REGISTRY.keys()))
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--timeout-s", type=float, default=5400.0)
    ap.add_argument("--effort", default="")
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()
    run_v3_bare_task(
        blueprint_jsonl=Path(args.blueprint),
        tasks_dir=Path(args.tasks_dir),
        task_id=args.task_id,
        model_slug=args.model,
        out_root=Path(args.out_root),
        gpu_id=args.gpu,
        timeout_s=args.timeout_s,
        effort=args.effort,
        clean=args.clean,
    )


if __name__ == "__main__":
    main()
