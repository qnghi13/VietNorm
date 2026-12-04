import sys

from vlnorm.jobs import Job, run_jobs

# Mỗi job in ra GPU nó được gán rồi ngủ một chút để các job chạy chồng lên nhau.
PRINT_GPU = "import os, time; print(os.environ['CUDA_VISIBLE_DEVICES']); time.sleep(0.3)"


def test_runs_jobs_on_separate_gpus_in_parallel(tmp_path):
    jobs = [Job(f"j{i}", [sys.executable, "-c", PRINT_GPU], log=tmp_path / f"j{i}.log") for i in range(3)]
    codes = run_jobs(jobs, n_gpus=2, poll_seconds=0.05)
    assert codes == {"j0": 0, "j1": 0, "j2": 0}
    gpus = [(tmp_path / f"j{i}.log").read_text().strip() for i in range(3)]
    assert gpus[0] != gpus[1]  # 2 job đầu chạy cùng lúc trên 2 GPU khác nhau
    assert set(gpus) <= {"0", "1"}


def test_skips_job_whose_done_marker_exists(tmp_path):
    marker = tmp_path / "done.json"
    marker.write_text("{}")
    job = Job("x", [sys.executable, "-c", "raise SystemExit(3)"], log=tmp_path / "x.log", done_marker=marker)
    assert run_jobs([job], n_gpus=1, poll_seconds=0.05) == {"x": None}
    assert not (tmp_path / "x.log").exists()


def test_reports_failure_exit_code(tmp_path):
    job = Job("bad", [sys.executable, "-c", "raise SystemExit(3)"], log=tmp_path / "bad.log")
    assert run_jobs([job], n_gpus=1, poll_seconds=0.05) == {"bad": 3}
