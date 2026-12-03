"""Quy ước marker:
- @pytest.mark.data: tự bỏ qua nếu chưa tải dữ liệu thật.
- @pytest.mark.slow: chỉ chạy khi gọi `pytest -m slow` (train model thật).
"""

from pathlib import Path

import pytest

from vlnorm import DATA_DIR

FIXTURES = Path(__file__).parent / "fixtures"


def _have_data() -> bool:
    return all((DATA_DIR / f"{s}.csv").exists() for s in ("train", "dev", "test"))


def pytest_collection_modifyitems(config, items):
    run_slow = "slow" in (config.option.markexpr or "")
    have_data = _have_data()
    for item in items:
        if "slow" in item.keywords and not run_slow:
            item.add_marker(pytest.mark.skip(reason="test chậm: chạy bằng `pytest -m slow`"))
        if "data" in item.keywords and not have_data:
            item.add_marker(pytest.mark.skip(reason=f"chưa có dữ liệu trong {DATA_DIR}: chạy download_data()"))
