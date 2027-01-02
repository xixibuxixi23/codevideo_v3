#!/usr/bin/env python3
"""Linux process-group & /proc tag-verified job runner for CodeVideo-v3.4."""
from __future__ import annotations
import os
import secrets
import signal
import subprocess
import time
from pathlib import Path


def _find_tagged_pids(tag: str) -> list[int]:
    my_pid = os.getpid()
    needle = f"CV_JOB_TAG={tag}".encode("ascii")
    pids = []
    proc = Path("/proc")
    if not proc.is_dir():
        return pids
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == my_pid:
            continue
        try:
            raw = (entry / "environ").read_bytes()
            if needle in raw:
                pids.append(pid)
        except Exception:
            continue
    return pids


def reap_tagged_processes(tag: str, pgid: int | None = None) -> int:
    killed = set()
    if pgid is not None:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except Exception:
            pass
    for pid in _find_tagged_pids(tag):
        try:
            os.kill(pid, signal.SIGTERM)
            killed.add(pid)
        except Exception:
            pass
    if killed or pgid is not None:
        time.sleep(1.0)
    if pgid is not None:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except Exception:
            pass
    for pid in _find_tagged_pids(tag):
        try:
            os.kill(pid, signal.SIGKILL)
            killed.add(pid)
        except Exception:
            pass
    return len(killed)


def run_job(
    cmd: list[str],
    job_dir: Path,
    env: dict,
    timeout_s: float,
    stdin_text: str | None = None,
    should_abort=None,
) -> dict:
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = job_dir / "stdout.txt"
    stderr_path = job_dir / "stderr.txt"

    tag = f"cv3_{os.getpid()}_{secrets.token_hex(6)}"
    run_env = dict(env)
    run_env["CV_JOB_TAG"] = tag

    t0 = time.time()
    timed_out = False
    abort_reason = None
    rc = -1

    with stdout_path.open("wb") as f_out, stderr_path.open("wb") as f_err:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
            stdout=f_out,
            stderr=f_err,
            env=run_env,
            start_new_session=True,
        )
        pgid = proc.pid
        if stdin_text is not None and proc.stdin is not None:
            try:
                proc.stdin.write(stdin_text.encode("utf-8"))
                proc.stdin.close()
            except Exception:
                pass

        while True:
            ret = proc.poll()
            elapsed = time.time() - t0
            if ret is not None:
                rc = ret
                break
            if should_abort is not None:
                reason = should_abort(elapsed)
                if reason:
                    abort_reason = str(reason)
                    break
            if timeout_s and elapsed >= timeout_s:
                timed_out = True
                break
            time.sleep(1.5)

        leftover = reap_tagged_processes(tag, pgid=pgid)
        try:
            proc.wait(timeout=5)
            if rc == -1 and not timed_out and not abort_reason:
                rc = proc.returncode
        except Exception:
            pass

    return {
        "rc": rc,
        "timed_out": timed_out,
        "abort_reason": abort_reason,
        "seconds": round(time.time() - t0, 2),
        "leftover_procs": leftover,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
    }
