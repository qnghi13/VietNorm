"""Metric ERR / Precision / Recall. ── PHẦN BẠN VIẾT (Task 3) ──

Kiểm tra: pytest tests/test_metrics.py -v

Định nghĩa (với mỗi token gốc i):  o_i = token gốc, g_i = output gold, p_i = output pred
(g_i, p_i lấy từ align.token_outputs)
- đúng:        p_i == g_i               → accuracy
- LAI đúng:    g_i == o_i               → lai_accuracy
- cần sửa:     g_i != o_i
- model đã sửa: p_i != o_i
- TP:          cần sửa VÀ đã sửa VÀ p_i == g_i
- precision = TP / số token đã sửa (0.0 nếu = 0);  recall = TP / số token cần sửa (0.0 nếu = 0)
- ERR = (accuracy - lai_accuracy) / (1 - lai_accuracy);  = 0.0 nếu lai_accuracy == 1
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Scores:
    accuracy: float
    lai_accuracy: float
    err: float
    precision: float
    recall: float
    n_tokens: int


def score(originals: list[str], golds: list[str], preds: list[str]) -> Scores:
    """Chấm toàn bộ tập (gộp token của mọi câu). ValueError nếu 3 list khác độ dài."""
    raise NotImplementedError("Task 3: bạn viết hàm này")


def bootstrap_err(
    originals: list[str], golds: list[str], preds: list[str], n: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """Khoảng tin cậy 95% của ERR: lấy mẫu lại CÂU (có hoàn lại) n lần, lấy phân vị 2.5% và 97.5%.

    Gợi ý: random.Random(seed) để kết quả lặp lại được.
    Mẹo tăng tốc: tính sẵn đếm theo từng câu (số token, số đúng, số LAI đúng) một lần,
    rồi mỗi vòng bootstrap chỉ cộng các con số đó.
    """
    raise NotImplementedError("Task 3: bạn viết hàm này")


def focus_accuracy(
    originals: list[str], golds: list[str], preds: list[str], focus: set[str]
) -> tuple[float, int]:
    """Accuracy chỉ trên các token gốc nằm trong `focus`. Trả về (accuracy, số token) hoặc (0.0, 0)."""
    raise NotImplementedError("Task 3: bạn viết hàm này")
