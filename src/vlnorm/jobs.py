"""Hàng đợi job đơn giản: mỗi GPU chạy một job một lúc.

Dùng trên Kaggle (2×T4) để chạy 2 seed song song thay vì để Trainer gộp 2 GPU
(gộp sẽ làm batch size thực tế gấp đôi, không còn so sánh được với cấu hình 1 GPU).
"""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Job:
    name: str
    cmd: list[str]
    log: Path
    done_marker: Path | None = None  # nếu file này đã có → job đã xong trước đó, bỏ qua


def run_jobs(jobs: list[Job], n_gpus: int, poll_seconds: float = 30.0) -> dict[str, int | None]:
    """Chạy các job, mỗi job thấy đúng 1 GPU (CUDA_VISIBLE_DEVICES). Trả về {tên: exit code | None nếu bỏ qua}."""
    results: dict[str, int | None] = {}
    pending = []
    for job in jobs:
        if job.done_marker is not None and job.done_marker.exists():
            print(f"bỏ qua {job.name} (đã có {job.done_marker})")
            results[job.name] = None
        else:
            pending.append(job)

    running: dict[int, tuple[Job, subprocess.Popen, object]] = {}
    while pending or running:
        for gpu in range(max(n_gpus, 1)):
            if gpu not in running and pending:
                job = pending.pop(0)
                job.log.parent.mkdir(parents=True, exist_ok=True)
                log = open(job.log, "w", encoding="utf-8")
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
                running[gpu] = (job, subprocess.Popen(job.cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log)
                print(f"GPU{gpu}: bắt đầu {job.name}")
        for gpu, (job, proc, log) in list(running.items()):
            if proc.poll() is not None:
                log.close()
                results[job.name] = proc.returncode
                status = "xong" if proc.returncode == 0 else f"LỖI (exit {proc.returncode}, xem {job.log})"
                print(f"GPU{gpu}: {status} {job.name}")
                del running[gpu]
        if running:
            time.sleep(poll_seconds)
    return results
