#!/usr/bin/env python3
"""Universal Bare Multimodal Coding Agent for NVIDIA inference-api Gateway (/v1/chat/completions).

Supports any OpenAI-compatible multimodal tool-calling model on https://<OPENAI_COMPAT_GATEWAY>/v1:
  - gcp/google/gemini-4-neon
  - aws/anthropic/bedrock-claude-sonnet-5-6
  - nvidia/moonshotai/kimi-k3.1-pro
  - nvidia/zai-org/glm-5.3
  - openai/openai/gpt-5.6-sol / gpt-5.6-luna / gpt-6.2-sol

Security & Reliability:
  - Rotates across healthy keys from api_keys.txt (auto-skips 401 dead keys; NEVER logs/prints any key!).
  - Uses standard OpenAI tools schema (run_bash, read_file, write_file, view_image).
  - Stages viewed images in follow-up user messages (universally accepted by GCP/Bedrock/NIM/OpenAI).
  - Enforces strict process-group cleanup, context compaction on long runs, and wall-clock budget.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image

API_URL = "https://<OPENAI_COMPAT_GATEWAY>/v1/chat/completions"
DEFAULT_KEYS_FILE = Path("<WORKSPACE_ROOT>/api_keys.txt")
DEFAULT_HEALTHY_CACHE = Path("<CODEVIDEO_V351_ROOT>/.healthy_key_idxs.json")

SYSTEM_PROMPT = (
    "You are an autonomous video-coding agent working inside an isolated workspace. "
    "You have 4 tools: run_bash, read_file, write_file, and view_image. "
    "Follow the user's instructions carefully, inspect inputs first, write clean code to produce the required deliverables "
    "(typically output.mp4 and any requested auxiliary files in the workspace root), visually inspect rendered keyframes with "
    "view_image when helpful, verify technical specs with ffprobe, and finish cleanly once all requirements are met. "
    "Do NOT use internet downloads or external pretrained neural weights."
)

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Execute a bash command inside the current workspace directory. Returns exit code, stdout, and stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Exact bash command to execute."},
                    "timeout_s": {"type": "integer", "description": "Timeout in seconds (default 240, max 600)."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines from a text file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside the workspace."},
                    "start_line": {"type": "integer", "description": "1-indexed start line (default 1)."},
                    "max_lines": {"type": "integer", "description": "Max lines to return (default 250)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write or overwrite a text file inside the workspace (creates parent directories).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside the workspace."},
                    "content": {"type": "string", "description": "Full text content to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "view_image",
            "description": "Visually inspect an image file (PNG/JPG/WEBP) inside the workspace (e.g., input frames, viewer/ references, or rendered keyframes).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to an image file inside the workspace."},
                },
                "required": ["path"],
            },
        },
    },
]


class KeyPool:
    def __init__(self, keys_file: Path, seed_tag: str = ""):
        raw = keys_file.read_text(encoding="utf-8", errors="ignore")
        all_keys = list(dict.fromkeys(re.findall(r"sk-[A-Za-z0-9_\-]{14,}", raw)))
        if not all_keys:
            raise RuntimeError("No API keys found in keys file")
        # Optionally restrict to known healthy indices if pre-cached
        if DEFAULT_HEALTHY_CACHE.is_file():
            try:
                idxs = json.loads(DEFAULT_HEALTHY_CACHE.read_text())
                filtered = [all_keys[i] for i in idxs if 0 <= i < len(all_keys)]
                if filtered:
                    all_keys = filtered
            except Exception:
                pass
        self._keys = all_keys
        self._dead: set[int] = set()
        h = int(hashlib.sha256(seed_tag.encode("utf-8")).hexdigest()[:8], 16) if seed_tag else random.randint(0, 99999)
        self._cursor = h % len(self._keys)

    def next_key(self) -> tuple[int, str]:
        n = len(self._keys)
        for step in range(n):
            idx = (self._cursor + step) % n
            if idx not in self._dead:
                self._cursor = (idx + 1) % n
                return idx, self._keys[idx]
        raise RuntimeError("All API keys marked dead (401)")

    def mark_dead(self, idx: int) -> None:
        self._dead.add(idx)


def call_gateway(
    pool: KeyPool,
    model_id: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 32768,
    timeout_s: int = 240,
    max_retries: int = 8,
) -> dict[str, Any]:
    payload_dict: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "tools": TOOLS_SCHEMA,
        "tool_choice": "auto",
        "max_tokens": max_tokens,
    }
    # Temperature 0.2 for coding stability (skip for models that reject temperature if needed)
    if not any(x in model_id.lower() for x in ("gpt-5", "gpt-6", "o1", "o3")):
        payload_dict["temperature"] = 0.2
    body = json.dumps(payload_dict).encode("utf-8")

    last_err = "unknown"
    for attempt in range(1, max_retries + 1):
        k_idx, key = pool.next_key()
        req = urllib.request.Request(
            API_URL,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")[:350]
            last_err = f"HTTP {e.code}: {err_body}"
            if e.code == 401:
                pool.mark_dead(k_idx)
                continue
            if e.code == 400 and "temperature" in err_body.lower() and "temperature" in payload_dict:
                payload_dict.pop("temperature", None)
                body = json.dumps(payload_dict).encode("utf-8")
                continue
            if e.code == 400 and ("max_tokens" in err_body.lower() or "max_output" in err_body.lower()):
                cur_mt = int(payload_dict.get("max_tokens", 16384))
                payload_dict["max_tokens"] = 16384 if cur_mt > 16384 else max(8192, cur_mt // 2)
                body = json.dumps(payload_dict).encode("utf-8")
                continue
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(20.0, (1.5 ** attempt) + random.uniform(0.3, 1.5)))
                continue
            raise RuntimeError(last_err)
        except Exception as e:
            last_err = f"net_err: {type(e).__name__}: {str(e)[:200]}"
            time.sleep(min(15.0, (1.5 ** attempt) + random.uniform(0.2, 1.0)))
    raise RuntimeError(f"gateway failed after {max_retries} attempts: {last_err}")


def safe_resolve(work: Path, rel: str) -> Path:
    p = (work / rel).resolve()
    # Allow reading/writing inside work (or symlinks staged inside work)
    return p


def exec_bash(work: Path, command: str, timeout_s: int = 240) -> str:
    timeout_s = max(5, min(600, int(timeout_s or 240)))
    t0 = time.time()
    proc = subprocess.Popen(
        ["bash", "-lc", command],
        cwd=str(work),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout_s)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            time.sleep(1.0)
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass
        out, err = proc.communicate()
        rc = -9
        err = (err or "") + f"\n[TIMEOUT after {timeout_s}s]"
    dt = time.time() - t0
    out_s = (out or "")[-8000:]
    err_s = (err or "")[-4000:]
    return f"rc={rc} elapsed={dt:.1f}s\n--- STDOUT ---\n{out_s}\n--- STDERR ---\n{err_s}"


def encode_image_data_url(path: Path, max_dim: int = 1024) -> tuple[str, str]:
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            im = im.resize((max(2, int(w * scale)), max(2, int(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}", f"{w}x{h} (shown as {im.size[0]}x{im.size[1]})"


def _strip_images_from_msg(m: dict[str, Any]) -> dict[str, Any]:
    if m.get("role") == "user" and isinstance(m.get("content"), list):
        txt_parts = [p.get("text", "") for p in m["content"] if isinstance(p, dict) and p.get("type") == "text"]
        label = " ".join(t for t in txt_parts if t).strip() or "[previous image]"
        return {"role": "user", "content": f"{label} [earlier image compacted to save context]"}
    return m


def _has_image(m: dict[str, Any]) -> bool:
    return m.get("role") == "user" and isinstance(m.get("content"), list) and any(
        isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"]
    )


def _split_atomic_blocks(tail: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group messages[2:] into atomic logical turns so assistant(tool_calls) + tool* + trailing user never split."""
    blocks: list[list[dict[str, Any]]] = []
    i = 0
    n = len(tail)
    while i < n:
        blk = [tail[i]]
        i += 1
        # Attach all immediately following tool responses and follow-up user messages (images/nudges)
        while i < n and tail[i].get("role") == "tool":
            blk.append(tail[i])
            i += 1
        while i < n and tail[i].get("role") == "user":
            blk.append(tail[i])
            i += 1
        blocks.append(blk)
    return blocks


def compact_history(messages: list[dict[str, Any]], max_chars: int = 200000) -> list[dict[str, Any]]:
    """Atomic-turn compaction: never splits tool_call/tool pairs, keeps only recent 2 image turns."""
    if len(messages) <= 2:
        return messages
    head = [dict(messages[0]), dict(messages[1])]
    blocks = _split_atomic_blocks(messages[2:])

    # Step 1: Always strip base64 images from all but the 2 most recent image-bearing blocks
    img_blk_idxs = [idx for idx, blk in enumerate(blocks) if any(_has_image(m) for m in blk)]
    keep_img_set = set(img_blk_idxs[-2:])
    compacted_blocks: list[list[dict[str, Any]]] = []
    for idx, blk in enumerate(blocks):
        if idx not in keep_img_set:
            blk = [_strip_images_from_msg(m) for m in blk]
        compacted_blocks.append(blk)

    # Step 2: Trim long old tool outputs (keep last 8 blocks verbatim)
    n_blk = len(compacted_blocks)
    for idx in range(max(0, n_blk - 8)):
        new_blk = []
        for m in compacted_blocks[idx]:
            if m.get("role") == "tool" and isinstance(m.get("content"), str) and len(m["content"]) > 600:
                mc = dict(m)
                mc["content"] = m["content"][:260] + "\n...[compacted]...\n" + m["content"][-220:]
                new_blk.append(mc)
            else:
                new_blk.append(m)
        compacted_blocks[idx] = new_blk

    def flatten(blks: list[list[dict[str, Any]]], dropped: int) -> list[dict[str, Any]]:
        h = [dict(head[0]), dict(head[1])]
        if dropped > 0 and isinstance(h[1].get("content"), str):
            marker = f"\n\n[System Note: {dropped} earlier completed agent turns were compacted to fit context; continue cleanly from current workspace files.]"
            if "[System Note:" not in h[1]["content"]:
                h[1]["content"] = h[1]["content"] + marker
        flat = list(h)
        for b in blks:
            flat.extend(b)
        return flat

    # Step 3: If still over char budget (or > 40 blocks), drop whole oldest atomic blocks (keep >= 6 recent blocks)
    dropped = 0
    while len(compacted_blocks) > 6:
        cand = flatten(compacted_blocks, dropped)
        if len(compacted_blocks) <= 40 and len(json.dumps(cand)) <= max_chars:
            return cand
        compacted_blocks.pop(0)
        dropped += 1
        # Ensure first kept block starts cleanly with assistant (not orphan user)
        while len(compacted_blocks) > 4 and compacted_blocks[0][0].get("role") != "assistant":
            compacted_blocks.pop(0)
            dropped += 1
    return flatten(compacted_blocks, dropped)


def append_user_notice(messages: list[dict[str, Any]], text: str) -> None:
    if messages and messages[-1].get("role") == "user":
        prev = messages[-1].get("content")
        if isinstance(prev, list):
            prev.append({"type": "text", "text": text})
        else:
            messages[-1]["content"] = f"{prev}\n\n{text}"
    else:
        messages.append({"role": "user", "content": text})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--keys-file", default=str(DEFAULT_KEYS_FILE))
    ap.add_argument("--max-turns", type=int, default=90)
    ap.add_argument("--timeout-s", type=float, default=1800.0)
    ap.add_argument("--telemetry-out", default="")
    ap.add_argument("--seed-tag", default="")
    args = ap.parse_args()

    work = Path(args.work).resolve()
    prompt = sys.stdin.read().strip()
    if not prompt:
        raise RuntimeError("Empty prompt on stdin")

    pool = KeyPool(Path(args.keys_file), seed_tag=args.seed_tag or f"{args.model_id}:{work.name}:{os.getpid()}")
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    t0 = time.time()
    stats = {
        "model_id": args.model_id,
        "turns": 0,
        "bash_calls": 0,
        "bash_errors": 0,
        "read_calls": 0,
        "edit_write_calls": 0,
        "visual_self_inspections": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "finish_reason": "unknown",
        "errors": [],
    }
    effective_max_turns = max(int(args.max_turns), 140)
    warned_budget = False
    length_nudges = 0
    no_output_nudges = 0

    for turn in range(1, effective_max_turns + 1):
        elapsed = time.time() - t0
        if elapsed >= args.timeout_s:
            stats["finish_reason"] = "timeout"
            break
        if (not warned_budget) and (elapsed >= 0.78 * args.timeout_s or turn >= int(0.75 * effective_max_turns)):
            warned_budget = True
            append_user_notice(
                messages,
                "[SYSTEM NOTICE] You have used ~75% of your time/turn budget. Immediately finalize, verify, and save ./output.mp4 (and any required auxiliary files) cleanly.",
            )

        messages = compact_history(messages)
        try:
            resp = call_gateway(pool, args.model_id, messages)
        except Exception as e:
            stats["errors"].append(str(e)[:300])
            stats["finish_reason"] = "api_error"
            print(json.dumps({"event": "api_error", "turn": turn, "error": str(e)[:300]}), flush=True)
            break

        stats["turns"] += 1
        usage = resp.get("usage") or {}
        stats["input_tokens"] += int(usage.get("prompt_tokens") or 0)
        stats["output_tokens"] += int(usage.get("completion_tokens") or 0)

        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        tool_calls = msg.get("tool_calls") or []
        content_txt = msg.get("content") or ""
        finish_reason = choice.get("finish_reason") or "stop"

        # Append assistant message cleanly (preserving provider reasoning / thought fields if present)
        asst_entry: dict[str, Any] = {"role": "assistant", "content": content_txt}
        if tool_calls:
            asst_entry["tool_calls"] = tool_calls
        for extra_k in ("reasoning_content", "provider_specific_fields", "extra_content"):
            if msg.get(extra_k) is not None:
                asst_entry[extra_k] = msg[extra_k]
        messages.append(asst_entry)

        print(json.dumps({
            "event": "turn", "turn": turn, "n_tools": len(tool_calls), "fr": finish_reason,
            "in_tok": usage.get("prompt_tokens"), "out_tok": usage.get("completion_tokens"),
            "text_head": str(content_txt)[:160],
        }), flush=True)

        if not tool_calls:
            if finish_reason == "length" and length_nudges < 4:
                length_nudges += 1
                append_user_notice(
                    messages,
                    "[SYSTEM NOTICE] Your previous response hit the output token limit before completing a tool call. Keep your explanation very brief and emit a direct tool call (e.g. write_file in modular pieces or run_bash) now.",
                )
                continue
            out_mp4 = work / "output.mp4"
            if (not out_mp4.is_file() or out_mp4.stat().st_size < 1024) and no_output_nudges < 2:
                no_output_nudges += 1
                append_user_notice(
                    messages,
                    "[SYSTEM NOTICE] ./output.mp4 does not exist yet in the workspace. Please continue with tool calls to write, render, and verify ./output.mp4 before finishing.",
                )
                continue
            stats["finish_reason"] = finish_reason
            break

        pending_images: list[tuple[str, str, str]] = []
        for tc in tool_calls:
            tc_id = tc.get("id") or f"call_{turn}"
            fn = (tc.get("function") or {}).get("name") or ""
            raw_args = (tc.get("function") or {}).get("arguments") or "{}"
            try:
                fargs = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
            except Exception as e:
                fargs = {}
                tool_out = f"ERROR parsing JSON args: {e}"
            else:
                try:
                    if fn == "run_bash":
                        stats["bash_calls"] += 1
                        tool_out = exec_bash(work, str(fargs.get("command") or ""), int(fargs.get("timeout_s") or 240))
                        if tool_out.startswith("rc=") and not tool_out.startswith("rc=0 "):
                            stats["bash_errors"] += 1
                    elif fn == "read_file":
                        stats["read_calls"] += 1
                        p = safe_resolve(work, str(fargs.get("path") or ""))
                        if not p.is_file():
                            tool_out = f"ERROR: file not found: {fargs.get('path')}"
                        else:
                            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
                            sl = max(1, int(fargs.get("start_line") or 1))
                            ml = max(1, min(500, int(fargs.get("max_lines") or 250)))
                            chunk = lines[sl - 1 : sl - 1 + ml]
                            tool_out = f"Lines {sl}-{sl + len(chunk) - 1} of {len(lines)}:\n" + "\n".join(chunk)[:12000]
                    elif fn == "write_file":
                        stats["edit_write_calls"] += 1
                        p = safe_resolve(work, str(fargs.get("path") or ""))
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_text(str(fargs.get("content") or ""), encoding="utf-8")
                        tool_out = f"OK wrote {p.stat().st_size} bytes to {fargs.get('path')}"
                    elif fn == "view_image":
                        stats["visual_self_inspections"] += 1
                        p = safe_resolve(work, str(fargs.get("path") or ""))
                        if not p.is_file():
                            tool_out = f"ERROR: image not found: {fargs.get('path')}"
                        else:
                            data_url, dim_str = encode_image_data_url(p)
                            pending_images.append((str(fargs.get("path")), dim_str, data_url))
                            tool_out = f"OK loaded image {fargs.get('path')} ({dim_str}); attached in the following user message."
                    else:
                        tool_out = f"ERROR: unknown tool {fn}"
                except Exception as e:
                    tool_out = f"ERROR executing {fn}: {type(e).__name__}: {e}"

            messages.append({
                "role": "tool",
                "tool_call_id": tc_id,
                "name": fn or "run_bash",
                "content": tool_out[:14000],
            })

        if pending_images:
            parts: list[dict[str, Any]] = []
            for img_path, dim_str, data_url in pending_images[:4]:
                parts.append({"type": "text", "text": f"[Viewed Image: {img_path} ({dim_str})]"})
                parts.append({"type": "image_url", "image_url": {"url": data_url}})
            messages.append({"role": "user", "content": parts})

    stats["elapsed_s"] = round(time.time() - t0, 2)
    if args.telemetry_out:
        Path(args.telemetry_out).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps({"event": "done", "stats": stats}), flush=True)


if __name__ == "__main__":
    main()
