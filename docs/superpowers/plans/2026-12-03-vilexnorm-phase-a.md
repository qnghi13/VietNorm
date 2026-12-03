# Giai đoạn A: ViLexNorm Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Cho người học:** Kế hoạch này viết để **bạn tự code**. Mỗi task cho sẵn tên file, chữ ký hàm, test với giá trị cụ thể và lệnh kiểm tra. Phần thân hàm do bạn viết. Bí thì hỏi Claude giải thích, đừng chép lời giải.

**Goal:** Xây pipeline đánh giá và huấn luyện, so sánh BARTpho / ViT5 / LLM + QLoRA trên ViLexNorm, phát hành model v1 kèm demo.

**Architecture:** Package Python `vlnorm` (trong `src/`) có các module nhỏ: đọc dữ liệu, căn chỉnh token, metric ERR, prompt, train seq2seq, train LoRA, inference, tăng cường dữ liệu. Mọi model đều ghi prediction ra JSONL theo cùng format, rồi được chấm bằng **một** evaluator duy nhất. Code viết và test ở máy local, rồi chạy thật trên Kaggle bằng cách clone repo từ GitHub.

**Tech Stack:** Python 3.12, PyTorch (CUDA), transformers, datasets, peft, trl, bitsandbytes, unsloth (từ Task 8), pytest, pandas, gradio.

**Spec:** [PLAN-vilexnorm.md](../../../PLAN-vilexnorm.md) (mục 1–3 và 7)

## Phân công (chế độ kết hợp, chốt ngày 2026-12-03)

| Ai | Phần việc |
|---|---|
| **Claude** (hạ tầng, ít giá trị học) | Task 0 (trừ tạo tài khoản GitHub/Kaggle) · `data.py` của Task 1 · `io_utils.py`, `evaluate.py`, `lai.py` · **mọi file test** và file khung (stub) cho phần của bạn · notebook Kaggle mẫu · `run_ablation.py` (Task 8) · phần tải Wikipedia trong `make_synthetic.py` (Task 9) · `sample_errors.py` (Task 10) · `app/app.py` + khung model card (Task 11) |
| **Bạn** (phần lõi) | L1–L4 · EDA notebook · `align.py` · `metrics.py` · `prompts.py` · `train_seq2seq.py` · `infer_llm.py` · `train_lora.py` · `augment.py` · chọn cấu hình ablation · gán nhãn error analysis · nội dung README kết quả + blog |

Quy trình mỗi task của bạn: chạy test (đang đỏ) → viết code → test xanh → nhờ Claude review → commit.

## Global Constraints

- Lịch: 6 ngày/tuần × 5 giờ/ngày, tổng **8 tuần (48 ngày học)**. Mỗi tuần nghỉ 1 ngày.
- Metric: **ERR = (Acc_system − Acc_LAI) / (1 − Acc_LAI)**. Nếu Acc_LAI = 1 thì ERR = 0.0.
- Đơn vị đánh giá: **âm tiết**, tách theo khoảng trắng (`str.split()`), sau khi chuẩn hóa Unicode **NFC**. Phân biệt hoa/thường. Dấu câu giữ nguyên như một phần của token.
- Thay thế n-1: token gốc đầu tiên của đoạn nhận toàn bộ chuỗi đích, các token gốc còn lại nhận `""`.
- Dữ liệu: `https://raw.githubusercontent.com/ngxtnhi/ViLexNorm/main/data/{train,dev,test}.csv`. Số câu đúng: **8372 / 1050 / 1045**. Không commit CSV vào repo.
- Format prediction: JSONL, mỗi dòng `{"id": int, "pred": str, "raw": str}`. `id` là thứ tự dòng (bắt đầu từ 0) trong split. `raw` là output thô của model.
- Seed: **42, 43, 44** cho mọi thí nghiệm được báo cáo.
- BARTpho baseline: `vinai/bartpho-syllable`, 10 epoch, lr 5e-5 (giống paper).
- Prompt LLM **luôn có ô từ điển**: `Từ điển: (không có)` khi không dùng từ điển.
- **Chọn cấu hình chỉ dựa trên dev.** Test chỉ chạy cho cấu hình cuối cùng của mỗi dòng trong bảng kết quả.
- GPU local 4GB: chỉ chạy model ≤1.5B (QLoRA 4-bit) và smoke test. Còn lại chạy trên Kaggle.
- Model phát hành: license **CC BY-NC-SA 4.0**.

## Review Focus

1. **CSV có field chứa dấu phẩy hoặc xuống dòng trong ngoặc kép.** `load_split` phải đọc đúng số câu và giữ nguyên nội dung. Test nằm ở Task 1.
2. **Unicode NFC và NFD** (ví dụ "không" dạng tổ hợp và dạng tách dấu) phải được coi là giống nhau. Test ở Task 2.
3. **LLM thêm hoặc bớt từ, output rỗng, hoặc thêm lời dẫn** ("Câu chuẩn hóa: …", nhiều dòng). Evaluator vẫn chấm được (ERR có thể âm). `postprocess` lấy dòng đầu và bỏ tiền tố. Test ở Task 3 và Task 4.
4. **File prediction thiếu hoặc thừa dòng, hoặc sai `id`.** Evaluator phải báo lỗi, không được âm thầm cắt bớt. Test ở Task 3.
5. **Kiểu đặt dấu thanh cũ/mới** ("hoà" và "hòa") được tính là sai dù NFC giống nhau. Không sửa trong evaluator, nhưng phải đếm riêng trong error analysis. Bước kiểm tra nằm ở Task 10.

---

## Lịch tổng

| Tuần | Ngày | Task |
|---|---|---|
| 1 | 1–6 | L1 PyTorch cơ bản (1–3), L2 GPT ký tự (4–6) |
| 2 | 7–12 | L3 HF + PhoBERT (7–9), L4 LoRA/QLoRA (10), Task 0 setup (11), Task 1 dữ liệu + EDA (12) |
| 3 | 13–18 | Task 2 căn chỉnh (13–14), Task 3 metric + CLI (15–16), Task 4 prompt (17–18) |
| 4 | 19–24 | Task 5 baseline seq2seq (19–24, chạy Kaggle) |
| 5 | 25–30 | Task 6 LLM zero/few-shot (25–26), Task 7 QLoRA SFT (27–30) |
| 6 | 31–36 | Task 8 ablation |
| 7 | 37–42 | Task 9 tăng cường dữ liệu (37–39), Task 10 error analysis (40–42) |
| 8 | 43–48 | Task 11 phát hành v1 (43–46), dự phòng / Task 12 downstream (47–48) |

Ngân sách GPU Kaggle (30 giờ/tuần) ước tính: tuần 4 khoảng 4 giờ, tuần 5 khoảng 6 giờ, tuần 6 khoảng 15 giờ, tuần 7 khoảng 6 giờ.

---

## Phần học nền (tuần 1–2)

Các task học nền không theo quy trình TDD. Mỗi task có **sản phẩm kiểm tra được**. Code để trong `learning/`, gõ lại bằng tay, không copy-paste.

### Task L1: PyTorch cơ bản (ngày 1–3)

**Files:** Create `learning/01_fashion_mnist.py`, `learning/notes.md`

- [ ] **Bước 1:** Làm tutorial "Learn the Basics" trên pytorch.org (Tensors, Datasets & DataLoaders, Transforms, Build Model, Autograd, Optimization, Save & Load).
- [ ] **Bước 2:** Tự viết `01_fashion_mnist.py`: MLP, training loop thủ công (`zero_grad`, `backward`, `step`), chạy trên GPU nếu có.
  Chạy: `python learning/01_fashion_mnist.py`. Kết quả mong đợi: in test accuracy **≥ 0.85** sau ≤10 epoch.
- [ ] **Bước 3:** Trong `notes.md`, tự trả lời: `requires_grad` để làm gì? Vì sao phải `zero_grad()`? `model.eval()` và `torch.no_grad()` khác nhau thế nào?

### Task L2: Transformer từ bên trong (ngày 4–6)

**Files:** Create `learning/02_char_gpt.py`

- [ ] **Bước 1:** Xem Karpathy "Neural Networks: Zero to Hero": makemore phần 1 và video "Let's build GPT: from scratch".
- [ ] **Bước 2:** Viết GPT mức ký tự, train trên **cột `normalized` của ViLexNorm train**. Tải CSV vào `data/raw/` theo URL ở Global Constraints. Cấu hình vừa 4GB VRAM: `n_layer=4, n_head=4, n_embd=128, block_size=128`.
  Kết quả mong đợi: val loss giảm rõ so với bước đầu, sinh 300 ký tự trông giống tiếng Việt.
- [ ] **Bước 3:** Ghi vào `notes.md`: self-attention tính gì, vì sao cần causal mask.

### Task L3: Hugging Face cơ bản (ngày 7–9)

**Files:** Create `learning/03_phobert_vsfc.py`

- [ ] **Bước 1:** HF LLM Course, chương 1–3 (pipeline, tokenizer, fine-tune với `Trainer`).
- [ ] **Bước 2:** Fine-tune `vinai/phobert-base` phân loại cảm xúc trên UIT-VSFC (tìm dataset trên HF Hub, ví dụ `uitnlp/vietnamese_students_feedback`). Cấu hình: fp16, batch 16, max_len 128, 3 epoch.
  Kết quả mong đợi: in **macro-F1 trên test ≥ 0.80** (mức tham chiếu khoảng 0.83). Nếu không tách từ thì điểm có thể thấp hơn một chút; ghi lại điều đó.
- [ ] **Bước 3:** Ghi vào `notes.md`: tokenizer của PhoBERT cần input đã tách từ, điều đó ảnh hưởng gì.

### Task L4: LoRA và QLoRA (ngày 10)

**Files:** Modify `learning/notes.md`

- [ ] **Bước 1:** Đọc mục 1–4 paper LoRA, mục 2 paper QLoRA, tài liệu PEFT `LoraConfig` và tài liệu TRL `SFTTrainer`.
- [ ] **Bước 2:** Chạy một notebook Unsloth mẫu trên Colab (model nhỏ, khoảng 60 bước train).
- [ ] **Bước 3:** Trả lời trong `notes.md`:
  - Với ma trận 2048×2048 và r=16, LoRA thêm bao nhiêu tham số? (Đáp án: 65,536)
  - `lora_alpha` ảnh hưởng thế nào?
  - NF4 là gì?
  - Vì sao QLoRA cần gradient checkpointing?

---

## Phần xây dựng (tuần 2–8)

### Task 0: Khung repo và môi trường (ngày 11)

**Files:**
- Create: `pyproject.toml`, `src/vlnorm/__init__.py`, `.gitignore`, `README.md`, `tests/__init__.py`

**Interfaces:**
- Produces: package `vlnorm` cài được bằng `pip install -e ".[dev]"`. Hằng số `vlnorm.DATA_DIR: Path` trỏ tới `data/raw`, đọc từ biến môi trường `VLNORM_DATA_DIR` nếu có (để Kaggle dùng thư mục khác).

- [ ] **Bước 1:** `git init`, tạo `.venv` (`python3 -m venv .venv`). Cài torch theo lệnh trên pytorch.org (bản CUDA).
- [ ] **Bước 2:** `pyproject.toml`:
  - dependencies: `transformers datasets peft trl bitsandbytes accelerate pandas sentencepiece`
  - extra `dev`: `pytest`
  - `.gitignore`: `.venv/ data/ results/**/*.safetensors outputs/ __pycache__/`
- [ ] **Bước 3:** Kiểm tra.
  Chạy: `python -c "import torch, vlnorm; print(torch.cuda.is_available(), vlnorm.DATA_DIR)"`
  Kết quả mong đợi: `True .../data/raw`
- [ ] **Bước 4:** `pip freeze > requirements.lock`. Tạo repo **public** trên GitHub (để Kaggle clone được) và push.
- [ ] **Bước 5:** Tạo tài khoản Kaggle, xác minh số điện thoại (để bật Internet và GPU). Tạo notebook `kaggle_smoke`: clone repo, chạy `pip install -e .`, in `torch.cuda.get_device_name()`.
  Kết quả mong đợi: `Tesla T4`.
- [ ] **Bước 6:** Commit: `git commit -m "chore: scaffold vlnorm package"`

### Task 1: Đọc dữ liệu và EDA (ngày 12)

**Files:**
- Create: `src/vlnorm/data.py`, `tests/test_data.py`, `tests/fixtures/tricky.csv`, `notebooks/01_eda.ipynb`

**Interfaces:**
- Produces:
  - `class Pair(NamedTuple): original: str; normalized: str`
  - `download_data(data_dir: Path = DATA_DIR) -> None`: tải 3 CSV, bỏ qua file đã có.
  - `load_split(split: str, data_dir: Path = DATA_DIR) -> list[Pair]`: `split` thuộc `{"train","dev","test"}`, nếu không thì `ValueError`.

- [ ] **Bước 1:** Tạo fixture `tests/fixtures/tricky.csv` (3 dòng, có header `,original,normalized`): một dòng thường, một dòng có `"a, b k","a, b không"`, một dòng có xuống dòng trong ngoặc kép.
- [ ] **Bước 2:** Viết test:

```python
def test_tricky_csv_parsed(tmp_path):
    shutil.copy(FIXTURES / "tricky.csv", tmp_path / "train.csv")
    pairs = load_split("train", data_dir=tmp_path)
    assert len(pairs) == 3
    assert pairs[1] == Pair("a, b k", "a, b không")
    assert "\n" in pairs[2].original

def test_bad_split_raises(tmp_path):
    with pytest.raises(ValueError):
        load_split("validation", data_dir=tmp_path)

@pytest.mark.data  # chỉ chạy khi đã tải dữ liệu thật
def test_real_split_sizes():
    assert [len(load_split(s)) for s in ("train", "dev", "test")] == [8372, 1050, 1045]
```

- [ ] **Bước 3:** Chạy `pytest tests/test_data.py -v`. Kết quả mong đợi: FAIL (chưa có `load_split`).
- [ ] **Bước 4:** Viết `data.py`. Dùng module `csv` với `newline=""` và `encoding="utf-8"` (không dùng `str.split(",")`).
- [ ] **Bước 5:** Chạy `python -c "from vlnorm.data import download_data; download_data()"` rồi `pytest tests/test_data.py -v -m "data or not data"`. Kết quả mong đợi: 3 PASS.
- [ ] **Bước 6:** Notebook EDA với pandas:
  - Phân bố độ dài câu
  - Top 30 cặp (từ gốc → từ chuẩn)
  - Tỉ lệ câu có token không dấu
  - Tỉ lệ từ có trong test nhưng chưa thấy trong train (OOV)

  Ghi 5 nhận xét vào cuối notebook.
- [ ] **Bước 7:** Commit `feat: data loading + EDA`.

### Task 2: Căn chỉnh token (ngày 13–14)

**Files:**
- Create: `src/vlnorm/align.py`, `tests/test_align.py`

**Interfaces:**
- Produces:
  - `tokenize(text: str) -> list[str]`: chuẩn hóa NFC rồi `split()`.
  - `token_outputs(original: str, target: str) -> list[str]`: trả về **mỗi token gốc nhận chuỗi nào** trong target. Độ dài kết quả luôn bằng `len(tokenize(original))`.

- [ ] **Bước 1:** Viết test:

```python
def test_identity():
    assert token_outputs("anh ơi", "anh ơi") == ["anh", "ơi"]

def test_one_to_many():
    assert token_outputs("z anh mua dthoai", "vậy anh mua điện thoại") == ["vậy", "anh", "mua", "điện thoại"]

def test_many_to_one():
    assert token_outputs("k h ô n g biết", "không biết") == ["không", "", "", "", "", "biết"]

def test_equal_length_replace_is_split_per_token():
    assert token_outputs("k ko biết", "không không biết") == ["không", "không", "biết"]

def test_insertion_attaches_to_previous_token():
    assert token_outputs("đi ăn", "đi ăn cơm") == ["đi", "ăn cơm"]

def test_insertion_at_start_attaches_to_first_token():
    assert token_outputs("ăn cơm", "đi ăn cơm") == ["đi ăn", "cơm"]

def test_deletion_gives_empty():
    # difflib khớp đoạn dài nhất "anh ơi" ở cuối, nên token đầu bị xóa
    assert token_outputs("anh anh ơi", "anh ơi") == ["", "anh", "ơi"]

def test_nfd_equals_nfc():
    nfd = unicodedata.normalize("NFD", "không biết")
    assert token_outputs("k biết", nfd) == ["không", "biết"]

def test_length_always_matches_original():
    assert len(token_outputs("a b c", "")) == 3
```

- [ ] **Bước 2:** Chạy `pytest tests/test_align.py -v`. Kết quả mong đợi: FAIL.
- [ ] **Bước 3:** Viết `token_outputs` dựa trên `difflib.SequenceMatcher(a=src, b=tgt, autojunk=False).get_opcodes()`:

```
out = [None] * len(src)
equal:   out[i] = src[i] cho từng i
replace: nếu (i2-i1) == (j2-j1): ghép từng cặp 1-1
         ngược lại: out[i1] = " ".join(tgt[j1:j2]); out[i1+1:i2] = ""
delete:  out[i1:i2] = ""
insert:  ghi nhớ " ".join(tgt[j1:j2]) để nối vào CUỐI out[i1-1];
         nếu i1 == 0 thì nối vào ĐẦU out[0]
         (xử lý sau khi duyệt hết opcode, vì out[i1-1] phải có giá trị trước)
```

- [ ] **Bước 4:** Chạy `pytest tests/test_align.py -v`. Kết quả mong đợi: 9 PASS.
- [ ] **Bước 5:** Kiểm tra trên dữ liệu thật: với mọi cặp train, `token_outputs(o, g)` nối lại (bỏ chuỗi rỗng) phải bằng `" ".join(tokenize(g))`. Thêm vào test như `@pytest.mark.data test_roundtrip_train`.
- [ ] **Bước 6:** Commit `feat: token alignment`.

### Task 3: Metric ERR và CLI đánh giá (ngày 15–16)

**Files:**
- Create: `src/vlnorm/metrics.py`, `src/vlnorm/evaluate.py`, `tests/test_metrics.py`

**Interfaces:**
- Consumes: `token_outputs`, `tokenize` (Task 2), `load_split` (Task 1)
- Produces:
  - `@dataclass class Scores: accuracy: float; lai_accuracy: float; err: float; precision: float; recall: float; n_tokens: int`
  - `score(originals: list[str], golds: list[str], preds: list[str]) -> Scores`
  - `bootstrap_err(originals, golds, preds, n: int = 1000, seed: int = 0) -> tuple[float, float]`: khoảng tin cậy 95%, lấy mẫu lại **theo câu**.
  - `focus_accuracy(originals, golds, preds, focus: set[str]) -> tuple[float, int]`: accuracy chỉ trên các token gốc thuộc `focus` (ví dụ `{"dt", "k"}`). Trả về `(accuracy, số token)`, hoặc `(0.0, 0)` nếu không có token nào. Dùng lại ở giai đoạn B/C cho các từ viết tắt nhập nhằng.
  - (Claude đã viết) `vlnorm.io_utils.read_preds(path, n_expected) -> list[str]` và `write_preds(path, preds, raws=None)`: đọc/ghi JSONL, báo `ValueError` nếu thiếu dòng hoặc sai `id`. Test nằm trong `tests/test_io_utils.py`.
  - (Claude đã viết) CLI: `python -m vlnorm.evaluate --split dev --pred results/<run>/dev.jsonl` in JSON của `Scores` kèm `err_ci`, và ghi ra `results/<run>/dev_metrics.json`.

Định nghĩa: với token gốc i, `g_i` là output gold và `p_i` là output pred (lấy từ `token_outputs`), `o_i` là token gốc.
- Token đúng: `p_i == g_i`. LAI đúng: `g_i == o_i`.
- Cần sửa: `g_i != o_i`. Model đã sửa: `p_i != o_i`. TP: cần sửa, đã sửa, và `p_i == g_i`.
- precision = TP / số token model đã sửa (0.0 nếu không sửa token nào). recall = TP / số token cần sửa (0.0 nếu không có).

- [ ] **Bước 1:** Viết test:

```python
def test_perfect():
    s = score(["k biết"], ["không biết"], ["không biết"])
    assert (s.accuracy, s.lai_accuracy, s.err, s.precision, s.recall) == (1.0, 0.5, 1.0, 1.0, 1.0)

def test_leave_as_is_is_zero():
    s = score(["k biết"], ["không biết"], ["k biết"])
    assert s.err == 0.0 and s.precision == 0.0 and s.recall == 0.0

def test_partial_one_to_many():
    s = score(["z anh mua dthoai"], ["vậy anh mua điện thoại"], ["vậy anh mua điện"])
    assert s.accuracy == 0.75 and s.err == pytest.approx(0.5)
    assert s.precision == 0.5 and s.recall == 0.5

def test_negative_err():
    s = score(["k anh ơi"], ["không anh ơi"], ["k em ơi"])
    assert s.err == pytest.approx(-1.0)

def test_lai_perfect_gives_zero_err():
    assert score(["a b"], ["a b"], ["a b"]).err == 0.0

def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        score(["a"], ["a", "b"], ["a"])

def test_llm_adds_words_still_scored():
    s = score(["k biết"], ["không biết"], ["tôi không biết đâu"])
    assert s.n_tokens == 2 and s.accuracy < 1.0

def test_bootstrap_ci_contains_point_and_is_deterministic():
    o, g, p = ["k biết", "ko đi"] * 20, ["không biết", "không đi"] * 20, ["không biết", "ko đi"] * 20
    lo, hi = bootstrap_err(o, g, p, n=200, seed=0)
    assert lo <= score(o, g, p).err <= hi
    assert (lo, hi) == bootstrap_err(o, g, p, n=200, seed=0)

def test_focus_accuracy():
    acc, n = focus_accuracy(["dt k biết", "mua dt"], ["doanh thu không biết", "mua điện thoại"],
                            ["doanh thu không biết", "mua doanh thu"], focus={"dt"})
    assert (acc, n) == (0.5, 2)

def test_focus_accuracy_empty():
    assert focus_accuracy(["a b"], ["a b"], ["a b"], focus={"dt"}) == (0.0, 0)
```

- [ ] **Bước 2:** Chạy `pytest tests/test_metrics.py -v`. Kết quả mong đợi: FAIL.
- [ ] **Bước 3:** Viết `score`, `bootstrap_err`, `focus_accuracy` trong `metrics.py`. Class `Scores` và `evaluate.py` đã có sẵn.
- [ ] **Bước 4:** Chạy `pytest tests/test_metrics.py -v`. Kết quả mong đợi: 10 PASS.
- [ ] **Bước 5:** Chạy kiểm tra trên dữ liệu thật: `python -m vlnorm.lai --split dev` rồi `python -m vlnorm.evaluate --split dev --pred results/lai/dev.jsonl`.
  Kết quả mong đợi: `err` = 0.0, `lai_accuracy` = **0.8435** trên dev (13,650 token) và **0.8377** trên test (13,241 token), đã kiểm tra bằng bản cài đặt tham khảo. Ghi vào README.
- [ ] **Bước 6:** Commit `feat: ERR metric + evaluate CLI`.

### Task 4: Prompt, định dạng danh sách sửa, hậu xử lý (ngày 17–18)

**Files:**
- Create: `src/vlnorm/prompts.py`, `tests/test_prompts.py`

**Interfaces:**
- Consumes: `token_outputs`, `tokenize`, `Pair`
- Produces:
  - `SYSTEM_PROMPT: str` = `"Bạn là công cụ chuẩn hóa bình luận mạng xã hội tiếng Việt. Chỉ sửa từ viết tắt, teencode, sai chính tả và thiếu dấu. Giữ nguyên mọi từ khác, giữ nguyên dấu câu và chữ hoa."`
  - `build_messages(original: str, glossary: str | None = None, output_format: str = "sentence") -> list[dict]`: messages system + user. Nội dung user là `f"Từ điển: {glossary or '(không có)'}\nCâu: {original}"`. Khi `output_format == "edits"`, system prompt có thêm câu `"Chỉ liệt kê các chỗ sửa theo dạng: gốc → chuẩn, các mục ngăn cách bằng dấu |. Nếu không cần sửa, trả lời: (không sửa)"`.
  - `format_edits(original: str, normalized: str) -> str`: ví dụ `"z → vậy | dthoai → điện thoại"`, theo thứ tự vị trí. Trả về `"(không sửa)"` nếu không có thay đổi.
  - `apply_edits(original: str, edits: str) -> str`: áp lần lượt từ trái sang phải, mỗi lần tìm token khớp tiếp theo tính từ con trỏ hiện tại. Bỏ qua mục không khớp được.
  - `build_sft_example(pair: Pair, output_format: str = "sentence") -> dict`: trả về `{"messages": [system, user, assistant]}`.
  - `postprocess(original: str, raw: str, output_format: str = "sentence", max_ratio: float = 1.5) -> str`: lấy dòng không rỗng đầu tiên, bỏ tiền tố `"Câu chuẩn hóa:"` / `"Câu:"` / `"Output:"` nếu có. Với `"edits"` thì gọi `apply_edits`. Fallback về `original` nếu kết quả rỗng hoặc số token nằm ngoài khoảng `[len/max_ratio, len*max_ratio]`.

- [ ] **Bước 1:** Viết test:

```python
def test_glossary_slot_empty_by_default():
    assert "Từ điển: (không có)\nCâu: k biết" == build_messages("k biết")[-1]["content"]

def test_format_edits():
    assert format_edits("z anh mua dthoai", "vậy anh mua điện thoại") == "z → vậy | dthoai → điện thoại"
    assert format_edits("anh ơi", "anh ơi") == "(không sửa)"

def test_apply_edits_repeated_token_uses_position():
    assert apply_edits("k k biết", "k → không | k → có") == "không có biết"

@pytest.mark.data
def test_edits_roundtrip_dev():
    for o, g in load_split("dev"):
        assert apply_edits(o, format_edits(o, g)) == " ".join(tokenize(g))

def test_postprocess_strips_prefix_and_extra_lines():
    assert postprocess("k biết", "Câu chuẩn hóa: không biết\nGiải thích: ...") == "không biết"

def test_postprocess_falls_back_on_runaway_output():
    assert postprocess("k biết", "không biết " * 10) == "k biết"
    assert postprocess("k biết", "   ") == "k biết"
```

- [ ] **Bước 2:** Chạy `pytest tests/test_prompts.py -v`. Kết quả mong đợi: FAIL.
- [ ] **Bước 3:** Viết `prompts.py`. Lưu ý: khi một đoạn sửa gồm nhiều token gốc (n-1), vế trái của mục sửa là các token gốc nối bằng dấu cách.
- [ ] **Bước 4:** Chạy `pytest tests/test_prompts.py -v -m "data or not data"`. Kết quả mong đợi: 6 PASS.
- [ ] **Bước 5:** Commit `feat: prompts, edit format, postprocess`.

### Task 5: Baseline seq2seq: BARTpho và ViT5 (ngày 19–24)

**Files:**
- Create: `src/vlnorm/train_seq2seq.py`, `tests/test_train_seq2seq_smoke.py`, `notebooks/kaggle_seq2seq.ipynb`

**Interfaces:**
- Consumes: `load_split`, `Pair`
- Produces: CLI
  ```
  python -m vlnorm.train_seq2seq --model vinai/bartpho-syllable --seed 42 --epochs 10 --lr 5e-5 \
      --batch_size 16 --max_len 128 --out results/bartpho_s42 [--max_train N] [--max_eval N]
  ```
  Ghi ra `results/<run>/dev.jsonl`, `test.jsonl` (format chuẩn) và `config.json` (lưu mọi tham số). Checkpoint lưu ở `outputs/<run>/` (không commit).

- [ ] **Bước 1:** Viết smoke test (chạy local, model tí hon):

```python
@pytest.mark.slow
def test_smoke_writes_predictions(tmp_path):
    subprocess.run([sys.executable, "-m", "vlnorm.train_seq2seq", "--model", "google/t5-efficient-tiny",
                    "--epochs", "1", "--max_train", "32", "--max_eval", "8", "--out", str(tmp_path)], check=True)
    lines = (tmp_path / "dev.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 8 and json.loads(lines[0])["id"] == 0
```

- [ ] **Bước 2:** Chạy `pytest -m slow tests/test_train_seq2seq_smoke.py -v`. Kết quả mong đợi: FAIL.
- [ ] **Bước 3:** Viết `train_seq2seq.py`:
  - Dùng `Seq2SeqTrainer` với `predict_with_generate=True`, `fp16` khi có CUDA, `set_seed(seed)`.
  - Chọn checkpoint tốt nhất theo `eval_loss` trên dev.
  - Sinh output bằng `num_beams=1` (greedy).
  - Với ViT5 **không** thêm tiền tố task.
- [ ] **Bước 4:** Chạy lại smoke test. Kết quả mong đợi: PASS. Commit `feat: seq2seq trainer`.
- [ ] **Bước 5 (Kaggle):** Notebook `kaggle_seq2seq` chạy `vinai/bartpho-syllable` với seed 42, 43, 44, sau đó chạy evaluate trên dev và test. Tải `results/` về và commit (chỉ JSONL và metrics).
  Kết quả mong đợi: ERR test trung bình **khoảng 0.58**. Nếu lệch quá 0.05, ghi lý do có thể (căn chỉnh khác paper) vào `README.md` mục "Khác biệt với paper".
- [ ] **Bước 6 (Kaggle):** Lặp lại với `VietAI/vit5-base` (3 seed).
- [ ] **Bước 7:** Tạo `results/summary.md`: bảng model × (ERR trung bình ± độ lệch chuẩn, khoảng tin cậy, P, R). Commit `exp: seq2seq baselines`.

### Task 6: LLM zero-shot và few-shot (ngày 25–26)

**Files:**
- Create: `src/vlnorm/infer_llm.py`, `tests/test_infer_llm.py`

**Interfaces:**
- Consumes: `build_messages`, `postprocess`, `format_edits`, `load_split`
- Produces:
  - `few_shot_messages(train: list[Pair], k: int, seed: int, output_format: str) -> list[dict]`: chọn ngẫu nhiên (cố định theo seed) k cặp train làm các lượt user/assistant mẫu.
  - CLI:
    ```
    python -m vlnorm.infer_llm --model Qwen/Qwen2.5-1.5B-Instruct [--adapter outputs/<run>] \
        --split dev --few_shot 0 --output_format sentence --load_in_4bit --batch_size 16 --out results/<run>
    ```
    Dùng greedy decoding, `max_new_tokens = 2 * số token input + 16`, padding trái.

- [ ] **Bước 1:** Viết test:

```python
def test_few_shot_deterministic_and_sized():
    train = [Pair(f"k {i}", f"không {i}") for i in range(50)]
    a = few_shot_messages(train, k=5, seed=0, output_format="sentence")
    assert a == few_shot_messages(train, k=5, seed=0, output_format="sentence")
    assert len(a) == 10 and a[0]["role"] == "user" and a[1]["role"] == "assistant"
```

- [ ] **Bước 2:** Chạy, thấy FAIL. Viết code. Chạy lại, thấy PASS.
- [ ] **Bước 3 (local, 4-bit):** Chạy `Qwen2.5-1.5B-Instruct` trên dev với few-shot 0 và 5, format `sentence`.
  Kết quả mong đợi: hai file `results/qwen1.5b_zs/dev.jsonl` và `results/qwen1.5b_5shot/dev.jsonl`, chấm được bằng evaluate.
- [ ] **Bước 4 (Kaggle):** Lặp lại với `Qwen2.5-7B-Instruct` (4-bit). Ghi ERR, P, R vào `results/summary.md`. Kỳ vọng precision thấp hơn BARTpho vì LLM sửa quá tay. Ghi lại thực tế quan sát được.
- [ ] **Bước 5:** Commit `exp: zero/few-shot LLM`.

### Task 7: QLoRA SFT (ngày 27–30)

**Files:**
- Create: `src/vlnorm/train_lora.py`, `tests/test_train_lora_smoke.py`, `notebooks/kaggle_lora.ipynb`

**Interfaces:**
- Consumes: `build_sft_example`, `load_split`
- Produces: CLI
  ```
  python -m vlnorm.train_lora --model Qwen/Qwen2.5-1.5B-Instruct --seed 42 --r 16 --alpha 32 --lr 2e-4 \
      --epochs 2 --max_len 256 --batch_size 8 --grad_accum 2 --output_format sentence --load_in_4bit \
      --out outputs/<run> [--max_train N] [--extra_train path.jsonl]
  ```
  Lưu adapter vào `outputs/<run>/adapter/` và `train_log.json` (loss từng bước, VRAM tối đa, thời gian). Inference dùng `infer_llm --adapter`.
- Cấu hình: `target_modules` là mọi lớp linear của attention và MLP (`q,k,v,o,gate,up,down_proj`), `lora_dropout=0.05`, gradient checkpointing bật, **loss chỉ tính trên phần trả lời của assistant**.

- [ ] **Bước 1:** Viết smoke test:

```python
@pytest.mark.slow
def test_lora_smoke(tmp_path):
    subprocess.run([sys.executable, "-m", "vlnorm.train_lora", "--model", "Qwen/Qwen2.5-0.5B-Instruct",
                    "--epochs", "1", "--max_train", "16", "--load_in_4bit", "--out", str(tmp_path)], check=True)
    assert (tmp_path / "adapter" / "adapter_config.json").exists()
    log = json.loads((tmp_path / "train_log.json").read_text())
    assert log["peak_vram_gb"] < 4.0
```

- [ ] **Bước 2:** Chạy `pytest -m slow tests/test_train_lora_smoke.py -v`. Kết quả mong đợi: FAIL.
- [ ] **Bước 3:** Viết `train_lora.py` dùng TRL `SFTTrainer` + PEFT `LoraConfig` + bitsandbytes NF4. Đo VRAM bằng `torch.cuda.max_memory_allocated()`. Kiểm tra lại cách cấu hình "loss chỉ trên assistant" trong tài liệu TRL của phiên bản bạn đã cài (tên tham số thay đổi giữa các phiên bản).
- [ ] **Bước 4:** Chạy lại smoke test. Kết quả mong đợi: PASS. Commit `feat: QLoRA trainer`.
- [ ] **Bước 5 (local):** Train `Qwen2.5-1.5B-Instruct` với seed 42 trên toàn bộ train, sau đó infer và evaluate trên dev.
  Kết quả mong đợi: ERR dev cao hơn zero-shot của Task 6. Nếu ERR < 0, kiểm tra lại phần loss mask và chat template trước khi làm tiếp.
- [ ] **Bước 6 (Kaggle):** Chạy `Qwen2.5-7B-Instruct` với seed 42 (cùng cấu hình), evaluate trên dev. Ghi vào `results/summary.md`. Commit `exp: first QLoRA runs`.

### Task 8: Ablation (ngày 31–36)

**Files:**
- Create: `configs/ablation.yaml`, `scripts/run_ablation.py`, `notebooks/02_ablation_plots.ipynb`

**Interfaces:**
- Consumes: CLI của `train_lora`, `infer_llm`, `evaluate`
- Produces: `scripts/run_ablation.py --config configs/ablation.yaml --only <name>` chạy lần lượt train, infer dev, evaluate, rồi ghi `results/<name>/dev_metrics.json`. **Bỏ qua run đã có metrics**, để chạy lại an toàn khi Kaggle ngắt giữa chừng.

Ma trận thí nghiệm (đánh giá trên dev, seed 42; cấu hình tốt nhất của mỗi nhóm chạy thêm seed 43, 44):

| Nhóm | Các giá trị | Cố định |
|---|---|---|
| Kích thước | 1.5B / 3B / 7B | r=16, sentence |
| Rank | 8 / 16 / 64 | 1.5B, sentence |
| Định dạng output | sentence / edits | 1.5B, r=16 |
| Lượng tử hóa | QLoRA 4-bit / LoRA bf16 | 1.5B, r=16 (chạy trên Kaggle) |
| Thư viện | TRL / Unsloth | 1.5B, r=16. So sánh thời gian và VRAM, ERR phải tương đương |

- [ ] **Bước 1:** Viết `configs/ablation.yaml` theo bảng trên và `run_ablation.py`. Chạy thử `--only rank_8` với `--max_train 64` ở local để kiểm tra pipeline.
- [ ] **Bước 2:** Thêm cờ `--use_unsloth` vào `train_lora.py` (nhánh dùng `FastLanguageModel`). Chạy lại smoke test của Task 7 với cờ này.
- [ ] **Bước 3 (Kaggle):** Chạy toàn bộ ma trận.
- [ ] **Bước 4:** Chọn **cấu hình tốt nhất theo ERR dev**. Chạy seed 43, 44, rồi chạy **test một lần** cho cấu hình đó và cho BARTpho (đã có).
- [ ] **Bước 5:** Notebook vẽ biểu đồ: ERR theo kích thước model, ERR theo rank, precision/recall của sentence và edits, bảng VRAM và thời gian. Cập nhật `results/summary.md`.
- [ ] **Bước 6:** Với cấu hình final, chấm lại từ cột `raw` với `postprocess(..., max_ratio=float("inf"))`, tức tắt fallback. Báo cáo ERR, P, R **có và không có fallback** trong `results/summary.md`.
- [ ] **Bước 7:** Commit `exp: ablations`.

### Task 9: Tăng cường dữ liệu (ngày 37–39)

**Files:**
- Create: `src/vlnorm/augment.py`, `tests/test_augment.py`, `scripts/make_synthetic.py`

**Interfaces:**
- Consumes: `token_outputs`, `load_split`, `Pair`
- Produces:
  - `strip_diacritics(text: str, ratio: float, rng: random.Random) -> str`: bỏ dấu ở `ratio` phần âm tiết (tách NFD, bỏ ký tự tổ hợp, `đ→d`, `Đ→D`).
  - `build_variant_lexicon(pairs: list[Pair]) -> dict[str, Counter[str]]`: ánh xạ từ chuẩn sang các biến thể nhiễu, **chỉ lấy các đoạn 1-1 mà token gốc khác token chuẩn, trong tập được truyền vào**.
  - `noisify(text: str, lexicon: dict[str, Counter[str]], rng: random.Random, p_sub: float = 0.3, p_strip: float = 0.3, p_repeat: float = 0.05, p_dots: float = 0.02) -> str`
  - `scripts/make_synthetic.py --source {train_gold,wiki} --n 8000 --seed 42 --out data/synthetic/<name>.jsonl`, mỗi dòng có dạng `{"original", "normalized"}`. Nguồn `wiki`: các câu 4–30 âm tiết từ `wikimedia/wikipedia` (`20231101.vi`).

- [ ] **Bước 1:** Viết test:

```python
def test_strip_all():
    assert strip_diacritics("Đường đi khó", 1.0, random.Random(0)) == "Duong di kho"

def test_strip_none():
    assert strip_diacritics("Đường đi", 0.0, random.Random(0)) == "Đường đi"

def test_lexicon_from_pairs_only():
    lex = build_variant_lexicon([Pair("k biết", "không biết")])
    assert lex == {"không": Counter({"k": 1})}

def test_noisify_deterministic_and_changes_something():
    lex = {"không": Counter({"k": 3, "ko": 1})}
    a = noisify("tôi không biết", lex, random.Random(1), p_sub=1.0, p_strip=0.0)
    assert a == noisify("tôi không biết", lex, random.Random(1), p_sub=1.0, p_strip=0.0)
    assert a.split()[1] in {"k", "ko"}
```

- [ ] **Bước 2:** Chạy, thấy FAIL. Viết code. Chạy lại, thấy 4 PASS. Commit `feat: augmentation`.
- [ ] **Bước 3:** Tạo `train_gold` 8000 câu và `wiki` 8000 câu. **Lexicon chỉ dựng từ train.**
- [ ] **Bước 4 (Kaggle):** Train cấu hình tốt nhất của Task 8 với `--extra_train` theo 3 cách:
  - (a) không có dữ liệu tổng hợp
  - (b) thêm 8000 câu `train_gold`
  - (c) thêm 8000 câu `train_gold` và 8000 câu `wiki`

  Evaluate trên dev và **dev đã bỏ dấu 100%** (`strip_diacritics(original, 1.0)`, gold giữ nguyên).
- [ ] **Bước 5:** Ghi kết quả vào `results/summary.md`. Nếu (b) hoặc (c) tốt hơn trên dev, đó là cấu hình final, chạy 3 seed và test. Commit `exp: augmentation`.

### Task 10: Error analysis (ngày 40–42)

**Files:**
- Create: `scripts/sample_errors.py`, `notebooks/03_error_analysis.ipynb`, `results/error_analysis/*.csv`

**Interfaces:**
- Consumes: `token_outputs`, `read_preds`, `load_split`
- Produces: `scripts/sample_errors.py --split test --pred <jsonl> --n 100 --seed 0 --out <csv>` ghi các cột `id, original, gold, pred, wrong_tokens, category, note` (hai cột cuối để trống cho bạn tự điền).

- [ ] **Bước 1:** Viết script. Chỉ chọn những câu có ít nhất 1 token sai.
- [ ] **Bước 2:** Lấy mẫu 100 lỗi của model final và 100 lỗi của BARTpho (seed 42).
- [ ] **Bước 3:** Gán nhãn tay cột `category`, dùng một trong các nhãn: `phuong_ngu`, `tieng_long`, `bien_dang`, `nhap_nhang`, `sua_qua_tay`, `bo_sot`, `gold_sai`, `dau_thanh_cu_moi`.
- [ ] **Bước 4:** Đếm riêng trên toàn bộ test số token sai **chỉ vì kiểu đặt dấu thanh** (ví dụ `hoà` và `hòa`): bỏ dấu thanh khỏi pred và gold và kiểm tra hai bên có trùng nhau không. Báo cáo con số này, nhưng **không** sửa metric.
- [ ] **Bước 5:** Trong notebook, vẽ biểu đồ phân bố nhãn lỗi của 2 model, và ERR theo nhóm "% token cần sửa trong câu" (0–10, 10–20, 20–30, >30%).
- [ ] **Bước 6:** Commit `analysis: error analysis`.

### Task 11: Phát hành v1 (ngày 43–46)

**Files:**
- Create: `app/app.py`, `app/requirements.txt`, `MODEL_CARD.md`
- Modify: `README.md`

**Interfaces:**
- Consumes: adapter final, `build_messages`, `postprocess`, `token_outputs`
- Produces:
  - Model trên HF Hub (adapter đã merge, hoặc adapter kèm tên base model), license `cc-by-nc-sa-4.0`.
  - Space Gradio: ô nhập câu, output câu chuẩn hóa, các token đã sửa được highlight (dùng `token_outputs(original, pred)`).

- [ ] **Bước 1:** Merge adapter (`merge_and_unload`), push lên Hub. Model card gồm: dataset, metric (ERR theo định nghĩa của repo), bảng kết quả, giới hạn (dữ liệu mạng xã hội, chưa có từ ngành, license NC).
- [ ] **Bước 2:** Viết `app/app.py`, chạy thử local: `python app/app.py`. Kết quả mong đợi: nhập "z anh mua dthoai k" ra "vậy anh mua điện thoại không", các từ đã sửa được tô màu.
- [ ] **Bước 3:** Deploy lên HF Spaces (CPU free). Nếu model 7B quá chậm trên CPU, dùng bản 1.5B cho demo và ghi chú điều đó trong README.
- [ ] **Bước 4:** README:
  - Mô tả bài toán
  - Bảng kết quả test (trung bình ± độ lệch chuẩn qua 3 seed, khoảng tin cậy): LAI, BARTpho (paper), BARTpho (tái hiện), ViT5, LLM zero/few-shot, LLM QLoRA final
  - Ablation, error analysis
  - "Khác biệt với paper"
  - Cách tái hiện (lệnh cho từng bước), link model và demo
- [ ] **Bước 5:** Viết blog số 1 (tiếng Việt hoặc tiếng Anh), khoảng 1500 từ: vấn đề, cách đánh giá, kết quả, bài học.
- [ ] **Bước 6:** Commit, tag `v1.0`.

### Task 12 (tùy chọn): Downstream UIT-VSMEC (ngày 47–48)

**Files:** Create `scripts/downstream_vsmec.py`

- [ ] **Bước 1:** Tái sử dụng code PhoBERT từ L3. Cấu hình theo paper: 2 epoch, lr 5e-5, batch 16, len 256, 3 lần chạy.
- [ ] **Bước 2:** So sánh 3 cách: không chuẩn hóa, chuẩn hóa bằng BARTpho, chuẩn hóa bằng model final. Báo cáo macro-F1 trung bình. Mức tham chiếu của paper: 59.15 → 62.03.
- [ ] **Bước 3:** Thêm vào README. Commit.

---

## Tiêu chí hoàn thành giai đoạn A

- [ ] `pytest -m "not slow"` pass toàn bộ, kể cả các test có đánh dấu `data` sau khi đã tải dữ liệu.
- [ ] `results/summary.md` có đủ các dòng trong bảng README, mỗi dòng có 3 seed (trừ zero/few-shot) và khoảng tin cậy.
- [ ] Model trên HF Hub, Space chạy được, README và blog đã đăng, tag `v1.0`.
