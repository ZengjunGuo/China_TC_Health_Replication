#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the approved STORM catalogue as isolated, resumable block processes.

Each dataset-block pair starts a fresh ``compute_storm_catalogue_block.py`` process.
This releases all CLIMADA objects and process memory before the next 1000-year
file. The launcher never skips a file itself: the block worker must reopen and fully validate
schema, input hashes, axes, completed loss rows and annual wind output before it
returns ``already_complete_validated``.

The safe default is one worker, 50 tracks per H08 batch and a 2 GiB CLIMADA
internal memory cap. ``--max-workers 2`` is available for a later, separately
approved resource test; the current formal run should start with one worker.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
WORKER = ROOT / "workflows/future_scenario/compute_storm_catalogue_block.py"
DEFAULT_OUTPUT_ROOT = Path(
    os.environ.get(
        "CHINA_TC_HEALTH_STORM_ROOT",
        Path(
            os.environ.get(
                "CHINA_TC_HEALTH_T9_DATA",
                ROOT / "external_data/China_TC_Health_data",
            )
        )
        / "04_model_future/storm_10000_h08_1h_1000km_citygrid",
    )
).expanduser()
DATASETS = [
    "IBTRACS",
    "EC-Earth3P-HR",
    "CMCC-CM2-VHR4",
    "HadGEM3-GC31-HM",
    "CNRM-CM6-1-HR",
]
N_BLOCKS = 10


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_datasets(text: str) -> list[str]:
    if text.strip().lower() == "all":
        return DATASETS.copy()
    values = [value.strip() for value in text.split(",") if value.strip()]
    unknown = sorted(set(values) - set(DATASETS))
    if not values or unknown:
        raise ValueError(f"Invalid dataset list; unknown={unknown}, choices={DATASETS}")
    return values


def parse_blocks(text: str) -> list[int]:
    if text.strip().lower() == "all":
        return list(range(N_BLOCKS))
    values = sorted({int(value.strip()) for value in text.split(",") if value.strip()})
    if not values or min(values) < 0 or max(values) >= N_BLOCKS:
        raise ValueError(f"Blocks must be in 0..{N_BLOCKS - 1}")
    return values


def append_jsonl(path: Path, payload: dict, lock: threading.Lock) -> None:
    line = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()


def worker_command(args: argparse.Namespace, dataset: str, block: int) -> list[str]:
    return [
        str(args.python),
        str(WORKER),
        "--mode",
        "formal",
        "--confirm-formal-run",
        "YES",
        "--datasets",
        dataset,
        "--blocks",
        str(block),
        "--batch-size",
        str(args.batch_size),
        "--max-memory-gb",
        str(args.max_memory_gb),
        "--output-root",
        str(args.output_root),
    ]


def run_one(
    args: argparse.Namespace,
    dataset: str,
    block: int,
    queue_log: Path,
    log_lock: threading.Lock,
) -> dict:
    command = worker_command(args, dataset, block)
    start = time.perf_counter()
    start_record = {
        "event": "job_start",
        "dataset": dataset,
        "block_index": block,
        "utc": utc_now(),
        "command": command,
        "launcher_pid": os.getpid(),
    }
    append_jsonl(queue_log, start_record, log_lock)
    print(f"[queue {dataset} block {block:02d}] start", flush=True)
    if args.dry_run_queue:
        result = {
            "event": "job_dry_run",
            "dataset": dataset,
            "block_index": block,
            "utc": utc_now(),
            "command": command,
            "elapsed_seconds": 0.0,
            "returncode": 0,
        }
        append_jsonl(queue_log, result, log_lock)
        print(" ".join(command), flush=True)
        return result

    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(f"[{dataset} b{block:02d}] {line.rstrip()}", flush=True)
    returncode = process.wait()
    result = {
        "event": "job_complete" if returncode == 0 else "job_failed",
        "dataset": dataset,
        "block_index": block,
        "utc": utc_now(),
        "command": command,
        "child_pid": process.pid,
        "elapsed_seconds": time.perf_counter() - start,
        "returncode": returncode,
    }
    append_jsonl(queue_log, result, log_lock)
    print(
        f"[queue {dataset} block {block:02d}] returncode={returncode}; "
        f"elapsed={result['elapsed_seconds']/60:.1f} min",
        flush=True,
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-run", default="")
    parser.add_argument("--datasets", default="all")
    parser.add_argument("--blocks", default="all")
    parser.add_argument("--max-workers", type=int, choices=[1, 2], default=1)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--max-memory-gb", type=float, default=2.0)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--queue-log", type=Path)
    parser.add_argument("--dry-run-queue", action="store_true")
    args = parser.parse_args()
    if not args.dry_run_queue and args.confirm_run != "YES":
        parser.error("formal queue execution requires --confirm-run YES")
    if args.batch_size <= 0 or args.max_memory_gb <= 0:
        parser.error("--batch-size and --max-memory-gb must be positive")
    try:
        args.datasets_parsed = parse_datasets(args.datasets)
        args.blocks_parsed = parse_blocks(args.blocks)
    except ValueError as exc:
        parser.error(str(exc))
    args.python = args.python.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    if not args.python.exists():
        parser.error(f"Python runtime does not exist: {args.python}")
    if not WORKER.exists():
        parser.error(f"Worker script does not exist: {WORKER}")
    if args.queue_log is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.queue_log = (
            args.output_root / "queue_logs" / f"storm_queue_{timestamp}_pid{os.getpid()}.jsonl"
        )
    else:
        args.queue_log = args.queue_log.expanduser().resolve()
    return args


def main() -> None:
    args = parse_args()
    jobs = [(dataset, block) for dataset in args.datasets_parsed for block in args.blocks_parsed]
    args.output_root.mkdir(parents=True, exist_ok=True)
    log_lock = threading.Lock()
    append_jsonl(
        args.queue_log,
        {
            "event": "queue_start",
            "utc": utc_now(),
            "launcher_pid": os.getpid(),
            "n_jobs": len(jobs),
            "datasets": args.datasets_parsed,
            "blocks": args.blocks_parsed,
            "max_workers": args.max_workers,
            "batch_size": args.batch_size,
            "max_memory_gb": args.max_memory_gb,
            "output_root": str(args.output_root),
            "dry_run_queue": args.dry_run_queue,
        },
        log_lock,
    )
    print(
        f"queue jobs={len(jobs)}; workers={args.max_workers}; batch={args.batch_size}; "
        f"max_memory={args.max_memory_gb} GiB; log={args.queue_log}",
        flush=True,
    )

    failures: list[dict] = []
    for wave_start in range(0, len(jobs), args.max_workers):
        wave = jobs[wave_start : wave_start + args.max_workers]
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            futures = {
                executor.submit(run_one, args, dataset, block, args.queue_log, log_lock): (
                    dataset,
                    block,
                )
                for dataset, block in wave
            }
            for future in as_completed(futures):
                result = future.result()
                if result["returncode"] != 0:
                    failures.append(result)
        if failures:
            break

    append_jsonl(
        args.queue_log,
        {
            "event": "queue_complete" if not failures else "queue_failed",
            "utc": utc_now(),
            "launcher_pid": os.getpid(),
            "n_jobs_requested": len(jobs),
            "n_failures": len(failures),
            "failures": failures,
        },
        log_lock,
    )
    if failures:
        raise SystemExit(
            f"Queue stopped after {len(failures)} failed job(s); inspect {args.queue_log}"
        )
    print(f"queue complete; log={args.queue_log}", flush=True)


if __name__ == "__main__":
    main()
