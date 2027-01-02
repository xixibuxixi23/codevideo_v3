#!/usr/bin/env python3
"""Distributed Lock-Free OAuth Bare Sweep Scheduler for CodeVideo-v3.4 on CW H100.

Features:
  - Automatically filters to tasks whose materialized inputs are verified ready on disk
    (all files in `task['input_spec']['files']` exist under `tasks_dir/<TID>/`).
  - Prioritizes Dev 27 first, then Test 135 interleaved across Groups A..J.
  - Lock-free multi-node coordination via atomic `.locks/<model>__<task>.lock` files + `--resume`
    so multiple agile `--gres=gpu:2` Slurm workers share `--out-root` safely.
  - Defaults to maximum reasoning effort: `claude-opus-5.6` (`max`) and `gpt-6.3-astra` (`ultra`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import run_v3_bare_oauth as runner  # noqa: E402


def parse_models_spec(spec: str) -> list[tuple[str, int]]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            slug, w_str = part.split(":", 1)
            w = max(1, int(w_str))
        else:
            slug, w = part, 2
        slug = slug.strip()
        if slug not in runner.MODEL_REGISTRY:
            raise ValueError(f"Unknown model slug {slug!r}")
        out.append((slug, w))
    return out


def is_task_materialized(task: dict, tasks_dir: Path) -> bool:
    if task.get("is_bespoke_shoot"):
        # Only run bespoke tasks if their files were explicitly placed on disk
        files = task.get("input_spec", {}).get("files") or []
        return bool(files) and all((tasks_dir / task["id"] / f["path"]).exists() for f in files)
    files = task.get("input_spec", {}).get("files") or []
    if not files:
        return True
    tdir = tasks_dir / task["id"]
    return all((tdir / f["path"]).exists() for f in files)


def order_tasks(tasks: list[dict], dev_first: bool = True) -> list[dict]:
    def key(t: dict):
        split_rank = 0 if (dev_first and t["split"] == "dev") else 1
        num = int(t["id"][1:])
        return (split_rank, num, t["group"], t["id"])
    return sorted(tasks, key=key)


def should_skip_resume(res_path: Path, retry_api_errors: bool) -> bool:
    if not res_path.is_file():
        return False
    try:
        d = json.loads(res_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if retry_api_errors and d.get("failure_cause") == "api_or_cli_startup_error":
        return False
    return True


def try_acquire_lock(lock_path: Path, tag: str) -> bool:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    # Reap stale locks older than 4h
    if lock_path.is_file():
        try:
            if (time.time() - lock_path.stat().st_mtime) > 14400:
                lock_path.unlink(missing_ok=True)
        except Exception:
            pass
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        os.write(fd, f"{socket.gethostname()}:{os.getpid()}:{tag}:{time.time():.0f}\n".encode("utf-8"))
        os.close(fd)
        return True
    except FileExistsError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blueprint", required=True)
    ap.add_argument("--tasks-dir", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--models-spec", default="claude-opus-5.6:2,gpt-6.3-astra:2")
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--split", default="all", choices=["all", "dev", "test"])
    ap.add_argument("--tasks", default="all", help="all or comma-separated task IDs")
    ap.add_argument("--timeout-s", type=float, default=5400.0)
    ap.add_argument("--effort-override", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--retry-api-errors", action="store_true")
    ap.add_argument("--stagger-s", type=float, default=5.0)
    ap.add_argument("--stop-launching-after-s", type=float, default=8700.0)
    ap.add_argument("--tag", default="v3_sweep")
    args = ap.parse_args()
    sweep_t0 = time.time()

    bp_path = Path(args.blueprint).resolve()
    tasks_dir = Path(args.tasks_dir).resolve()
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    lock_dir = out_root / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)

    all_tasks = [json.loads(ln) for ln in bp_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.split != "all":
        all_tasks = [t for t in all_tasks if t["split"] == args.split]
    if args.tasks.strip() and args.tasks.strip() != "all":
        allow = {x.strip() for x in args.tasks.split(",") if x.strip()}
        all_tasks = [t for t in all_tasks if t["id"] in allow]

    ready_tasks = [t for t in all_tasks if is_task_materialized(t, tasks_dir)]
    skipped_unready = [t["id"] for t in all_tasks if not is_task_materialized(t, tasks_dir)]
    ordered = order_tasks(ready_tasks, dev_first=True)
    models_spec = parse_models_spec(args.models_spec)
    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()] or [0]

    print(
        f"[V3_SWEEP_START] host={socket.gethostname()} | tag={args.tag} | ready={len(ordered)}/{len(all_tasks)} "
        f"(unready={len(skipped_unready)}) | first8={[t['id'] for t in ordered[:8]]} | models={models_spec} | gpus={gpus}",
        flush=True,
    )

    gpu_lock = threading.Lock()
    gpu_rr = [0]

    def next_gpu() -> int:
        with gpu_lock:
            g = gpus[gpu_rr[0] % len(gpus)]
            gpu_rr[0] += 1
            return g

    def worker_model(slug: str, n_workers: int):
        idx_lock = threading.Lock()
        cursor = [0]

        def one_worker(wid: int):
            if args.stagger_s > 0:
                time.sleep(wid * args.stagger_s)
            while True:
                if args.stop_launching_after_s > 0 and (time.time() - sweep_t0) >= args.stop_launching_after_s:
                    print(f"[STOP_WINDOW] {slug}:w{wid} reached stop_launching_after_s={args.stop_launching_after_s:.0f}s", flush=True)
                    return
                with idx_lock:
                    if cursor[0] >= len(ordered):
                        return
                    task = ordered[cursor[0]]
                    cursor[0] += 1

                tid = task["id"]
                res_path = out_root / slug / tid / "result.json"
                if args.resume and should_skip_resume(res_path, args.retry_api_errors):
                    continue
                lp = lock_dir / f"{slug}__{tid}.lock"
                if not try_acquire_lock(lp, f"{args.tag}:w{wid}"):
                    continue
                gpu_id = next_gpu()
                try:
                    if args.resume and should_skip_resume(res_path, args.retry_api_errors):
                        continue
                    print(f"[LAUNCH] {slug}:w{wid} -> {tid} ({task['split']}, {task['group']}) on GPU {gpu_id}", flush=True)
                    runner.run_v3_bare_task(
                        blueprint_jsonl=bp_path,
                        tasks_dir=tasks_dir,
                        task_id=tid,
                        model_slug=slug,
                        out_root=out_root,
                        gpu_id=gpu_id,
                        timeout_s=args.timeout_s,
                        effort=args.effort_override,
                    )
                except Exception as exc:
                    print(f"[ERROR] {slug}:w{wid} {tid}: {exc}", flush=True)
                finally:
                    lp.unlink(missing_ok=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(one_worker, i) for i in range(n_workers)]
            for f in futs:
                f.result()

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(models_spec)) as mpool:
        mfuts = [mpool.submit(worker_model, slug, nw) for slug, nw in models_spec]
        for f in mfuts:
            f.result()

    print(f"[V3_SWEEP_DONE] tag={args.tag} elapsed_m={(time.time()-sweep_t0)/60:.1f}", flush=True)


if __name__ == "__main__":
    main()
