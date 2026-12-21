# VietNorm: chuẩn hóa văn bản mạng xã hội tiếng Việt bằng LLM nhỏ + QLoRA

**Tiếng Việt** · [English](README.md)

[![tests](https://github.com/qnghi13/VietNorm/actions/workflows/tests.yml/badge.svg)](https://github.com/qnghi13/VietNorm/actions/workflows/tests.yml)
[![demo](https://img.shields.io/badge/🤗%20demo-VietNorm-yellow)](https://huggingface.co/spaces/qnghi13/VietNorm)
[![model](https://img.shields.io/badge/🤗%20model-Gemma--4--E2B%20LoRA%20%2B%20GGUF-blue)](https://huggingface.co/qnghi13/vilexnorm-gemma4-e2b-gguf)

Chuẩn hóa bình luận mạng xã hội tiếng Việt (teencode, viết tắt, thiếu dấu, phương ngữ…) về dạng chuẩn:

```
z anh mua dthoai mới cho em nha   →   vậy anh mua điện thoại mới cho em nha
```

Dự án so sánh các baseline seq2seq (BARTpho, ViT5) với LLM nhỏ (Qwen2.5, Qwen3.5, Gemma 4) fine-tune bằng QLoRA trên
[ViLexNorm (EACL 2024)](https://aclanthology.org/2024.eacl-long.85), với một evaluator mở duy nhất cho mọi model, rồi
đưa model nhỏ nhất đủ tốt lên một demo chạy miễn phí.

**Demo:** [huggingface.co/spaces/qnghi13/VietNorm](https://huggingface.co/spaces/qnghi13/VietNorm), có hai chế độ: Mạng
xã hội và Kinh doanh (câu hỏi phân tích dữ liệu bán hàng, xem [Giai đoạn B](#giai-đoạn-b-câu-hỏi-phân-tích-dữ-liệu-bán-hàng)).

## Kết quả chính

- **Gemma-4-E4B + QLoRA đạt ERR 0.843 ± 0.002 trên test** (3 seed). BARTpho-syllable, model tốt nhất của paper, đạt
  0.643 ± 0.014 khi tái hiện và chấm bằng cùng evaluator.
- **Model nhỏ ngang model 7B:** Gemma-4-E2B (~2B tham số hiệu dụng) đạt 0.809, ngang Qwen2.5-7B (0.811), và là model
  chạy trong demo (bản train thêm ở giai đoạn B, ViLexNorm test 0.808).
- **Không fine-tune thì LLM tệ hơn để nguyên câu:** Qwen2.5-7B zero-shot có ERR −0.27 trên dev, 5-shot 0.19.
  Sau QLoRA (2 epoch, ~2 giờ trên một T4) lên 0.78.

![ERR trên test theo model](results/test_err.png)

| model (test, 3 seed) | cách train | ERR | precision | recall |
|---|---|---|---|---|
| Gemma-4-E4B-it | QLoRA 4-bit, r=16 | **0.8435 ± 0.0018** | 0.899 | 0.873 |
| Qwen2.5-7B-Instruct | QLoRA 4-bit, r=16 | 0.8108 ± 0.0033 | 0.873 | 0.838 |
| Gemma-4-E2B-it (demo) | QLoRA 4-bit, r=16 | 0.8091 ± 0.0022 | 0.872 | 0.842 |
| Qwen2.5-1.5B-Instruct | QLoRA 4-bit, r=16 | 0.7492 ± 0.0078 | 0.835 | 0.781 |
| ViT5-base | fine-tune toàn bộ | 0.6833 ± 0.0119 | 0.790 | 0.759 |
| BARTpho-syllable | fine-tune toàn bộ | 0.6429 ± 0.0145 | 0.767 | 0.743 |
| giữ nguyên câu (LAI) | — | 0 | — | — |

Bảng đầy đủ (cả dev, zero/few-shot và các ablation): [results/summary.md](results/summary.md). Mọi prediction,
metric và config đều được commit trong [results/](results/).

**Metric.** ERR = (Acc − Acc_LAI) / (1 − Acc_LAI) ở mức âm tiết, sau chuẩn hóa Unicode NFC, phân biệt hoa/thường.
Giữ nguyên câu (LAI) đã đúng 84.35% token trên dev và 83.77% trên test, nên ERR chỉ đo phần cần sửa. Paper không công bố
script chấm (BARTpho 0.5774 trong paper), nên chỉ các số chấm bằng evaluator của repo này mới so được với nhau.

**Quy trình.** Chọn cấu hình chỉ trên dev, mỗi cấu hình cuối chạy test đúng một lần, báo trung bình ± độ lệch chuẩn qua
seed 42/43/44. So sánh hai cấu hình dùng paired bootstrap ([metrics.paired_bootstrap](src/vlnorm/metrics.py)).
Ngưỡng quyết định (dùng hay bỏ một thay đổi) được ghi ra trước khi chạy.

## Giai đoạn B: câu hỏi phân tích dữ liệu bán hàng

Chủ shop hỏi trợ lý phân tích dữ liệu bằng câu viết tắt, không dấu, mà viết tắt nghiệp vụ lại nhập nhằng: `dt` là doanh
thu, điện thoại hay diện tích? Model giai đoạn A chưa từng thấy kiểu câu này. Ví dụ (câu tự đặt):

```
dt thang nay cua shop tang bn %   →   doanh thu tháng này của shop tăng bao nhiêu %
```

**Dữ liệu.** Câu hỏi lấy từ bộ câu hỏi public của một cuộc thi DA-Agent (không công bố lại câu hỏi), chia theo cửa
hàng: 100 câu dev và **625 câu test** gán nhãn tay theo [quy tắc gán nhãn](docs/annotation-guidelines.md). Ở test, để
nguyên câu chỉ đúng 72% token (ViLexNorm: 84%), nên câu hỏi kinh doanh nhiễu hơn bình luận mạng xã hội. Từ điển
[domains/ban_hang.yaml](domains/ban_hang.yaml) (54 viết tắt, 30 cái có nhiều nghĩa) chỉ dựng từ các cửa hàng của dev,
và chỉ những mục có trong câu mới được đưa vào ô `Từ điển:` của prompt.

**Bốn cấu hình** (Gemma-4-E2B, chọn trên dev bằng luật quyết định ghi trước, rồi chạy test đúng một lần):

| cấu hình (test, 3 seed) | ERR | precision | recall | viết tắt nhập nhằng đúng |
|---|---|---|---|---|
| 1. adapter giai đoạn A, không từ điển | 0.636 ± 0.011 | 0.777 | 0.652 | 39% |
| 2. adapter giai đoạn A + từ điển trong prompt | 0.704 ± 0.015 | 0.824 | 0.721 | 50% |
| 4. train thêm dữ liệu tổng hợp + từ điển (demo) | **0.883 ± 0.008** | 0.895 | 0.913 | 88% |

- **Train thêm cộng từ điển: +0.179 ERR** so với chỉ thêm từ điển (từng seed +0.155 / +0.202 / +0.179, CI 95% đều trên 0).
  Dữ liệu tổng hợp ([da_synth.py](src/vlnorm/da_synth.py)): 1 500 câu ViLexNorm bỏ hết dấu, và 270 câu biến thể của 45
  câu hỏi sạch chọn tự động từ các cửa hàng dev, được viết tắt ngược theo từ điển, bỏ dấu hoặc thêm teencode.
- **Từ điển giúp cả trên cửa hàng chưa thấy:** +0.067 ERR (E4B: +0.066), dù từ điển không lấy từ cửa hàng nào của test.
- **Không quên kỹ năng giai đoạn A:** ViLexNorm test 0.8075 ± 0.0054, so với 0.8091 ± 0.0022 trước khi train thêm
  (CI của từng seed đều chứa 0). Câu sạch bị sửa nhầm không tăng (khoảng 10/197 câu).
- Cấu hình 3 (train thêm, không từ điển) không chạy: cấu hình 4 đã vượt luật quyết định trên dev nên dừng train.

Chi tiết, luật quyết định và kết quả từng seed: [thiết kế giai đoạn B](docs/superpowers/specs/2026-12-15-da-queries-normalization-design.md),
số liệu trong [results/da/](results/da/).

## Những gì đã thử mà không giúp

Phần này quan trọng không kém bảng kết quả: mỗi thí nghiệm có luật quyết định đặt trước, và các kết quả âm được giữ lại.

- **Dữ liệu tổng hợp** ([augment.py](src/vlnorm/augment.py)). Thêm nhiễu (biến dạng âm tiết học từ train, bỏ dấu,
  lặp ký tự…) vào các token gold giữ nguyên. Với Gemma-4-E2B, ERR dev qua 3 seed là 0.7915 ± 0.0035, so với
  0.7903 ± 0.0094 khi không tăng cường. Recall tăng và lỗi trên token chưa gặp giảm, nhưng sửa quá tay tăng bù lại,
  nên theo luật đặt trước thì không dùng.
- **Output dạng danh sách sửa** (`k → không | dc → được`) thay cho cả câu. Gemma-4-E2B dev giảm từ 0.790 xuống 0.775.
  Qwen-1.5B tăng nhẹ trên dev (0.725 → 0.732) nhưng giảm trên test.
- **Model lớn hơn không chắc tốt hơn:** Qwen3.5-9B (dev 0.805, 1 seed, 2.9 giờ train) thấp hơn Gemma-4-E4B (dev 0.814).

## Phân tích lỗi

`python -m vlnorm.error_report --split dev` chia mỗi token sai thành *bỏ sót* (cần sửa mà giữ nguyên), *sửa quá tay*
(không cần sửa mà sửa) và *sửa sai* (sửa nhưng sai). Báo cáo đầy đủ:
[results/error_analysis/dev_report.md](results/error_analysis/dev_report.md).

![Loại lỗi theo model](results/error_analysis/dev_error_kinds.png)

- LLM + QLoRA **sửa quá tay ít hơn nhiều**: 82 token với Gemma-4-E4B, so với 261 với BARTpho. Seq2seq hay "viết lại"
  những từ vốn đã đúng.
- Trong các lỗi bỏ sót và sửa sai của model tốt nhất, 59% rơi vào token mà train chuẩn hóa nhất quán (một cách chiếm
  ≥ 70%), tức model chưa học hết những gì có sẵn trong dữ liệu. 24% là token chưa gặp, 18% là token mơ hồ.
- Gán nhãn tay 100 câu lỗi của Qwen2.5-7B: nhiều nhất là từ bị biến dạng (23), nhập nhằng theo ngữ cảnh (22) và
  **nhãn gold có vấn đề (16)**. Như vậy một phần đáng kể "lỗi" còn lại là nhiễu của nhãn, không phải lỗi của model.

![ERR theo độ khó của câu](results/error_analysis/dev_err_by_bucket.png)

## Triển khai

- **Demo ZeroGPU** ([space_app.py](src/vlnorm/space_app.py)): Gemma-4-E2B NF4 + LoRA giai đoạn B trên Gradio ZeroGPU
  miễn phí, hai chế độ dùng chung một adapter: Mạng xã hội (ô từ điển trống) và Kinh doanh (ô từ điển điền các mục khớp
  câu; trang hiện các mục đã dùng). Base và adapter ghim theo commit, adapter kiểm tra sha256. Thời gian GPU xin theo độ
  dài câu, và lỗi hết quota/bận được báo rõ cho người dùng.
- **GGUF trên CPU** ([gguf.py](src/vlnorm/gguf.py)). Gộp LoRA, lượng tử Q4_K_M (3.3 GB), chạy bằng `llama-server`
  với prompt token hóa bằng chính tokenizer HF lúc train. ERR dev giảm 0.005 so với bản HF (CI 95% chứa 0). Trên CPU
  2 luồng, tái sử dụng KV cache của phần prompt chung đưa độ trễ trung vị từ 5.6 s xuống 2.8 s
  ([results/gguf/run3_summary.md](results/gguf/run3_summary.md)).

## Cài đặt và tái hiện

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -c "from vlnorm.data import download_data; download_data()"   # → data/raw/
pytest                                                                 # test nhanh; pytest -m slow để train thật
```

Chấm một file prediction và dựng lại bảng, biểu đồ:

```bash
python -m vlnorm.evaluate --split dev --pred results/gemma4-e2b_r16_s42/dev.jsonl
python -m vlnorm.summary         # → results/summary.md
python -m vlnorm.plot_results    # → results/test_err.png (+ _en)
```

Train và chạy model (GPU 4 GB đủ cho model ≤1.5B; model lớn hơn chạy bằng `notebooks/kaggle_*.ipynb` trên Kaggle 2×T4):

```bash
# QLoRA
python -m vlnorm.train_lora --model Qwen/Qwen2.5-1.5B-Instruct --seed 42 --load_in_4bit --out outputs/qwen1.5b_r16_s42
python -m vlnorm.infer_llm --model Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/qwen1.5b_r16_s42/adapter \
    --split dev --load_in_4bit --out results/qwen1.5b_r16_s42

# Seq2seq (BARTpho / ViT5)
python -m vlnorm.train_seq2seq --model vinai/bartpho-syllable --seed 42 --out results/bartpho_s42

# Zero-shot / few-shot
python -m vlnorm.infer_llm --model Qwen/Qwen2.5-7B-Instruct --split dev --few_shot 5 --load_in_4bit --out results/qwen7b_5shot
```

Mọi model, dù là seq2seq hay LLM, đều xuất cùng một định dạng (`{"id", "pred", "raw"}` mỗi câu) và được chấm bởi cùng
một evaluator. `raw` giữ output gốc của model, nên khi đổi bước hậu xử lý có thể chấm lại mà không cần sinh lại
(`python -m vlnorm.rescore`).

## Cấu trúc

```
src/vlnorm/   align · metrics · evaluate · summary · plot_results · error_report    chấm điểm, báo cáo
              data · prompts · train_seq2seq · train_lora · infer_llm · augment      dữ liệu, train, sinh
              gguf · serving · space_app · demo_app · demo_bundle                    triển khai
tests/        test cho từng module (CI chạy bộ test nhanh; `pytest -m slow` train thật)
notebooks/    EDA, phân tích lỗi, các notebook Kaggle chạy thí nghiệm
results/      prediction, metric, config của mọi run
demo/         trang web demo, model card, file cho HF Space
```

## Tiếp theo

- **Đánh giá đầu–cuối:** chuẩn hóa câu hỏi trước khi gửi có làm DA-Agent trả lời đúng hơn không.
- **Giai đoạn C:** nhiều ngành; model được train để đọc từ điển trong prompt có chuẩn hóa tốt ở một ngành chưa thấy khi
  chỉ được đưa từ điển của ngành đó không.

Kế hoạch: [PLAN-vilexnorm.md](PLAN-vilexnorm.md).

## License

- Code: MIT.
- Dữ liệu ViLexNorm và mọi model train trên nó: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
  (không dùng cho mục đích thương mại).

Dữ liệu từ paper:

```bibtex
@inproceedings{nguyen-etal-2024-vilexnorm,
    title = "{V}i{L}ex{N}orm: A Lexical Normalization Corpus for {V}ietnamese Social Media Text",
    author = "Nguyen, Thanh-Nhi  and
      Le, Thanh-Phong  and
      Nguyen, Kiet",
    editor = "Graham, Yvette  and
      Purver, Matthew",
    booktitle = "Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics (Volume 1: Long Papers)",
    month = mar,
    year = "2024",
    address = "St. Julian{'}s, Malta",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2024.eacl-long.85",
    pages = "1421--1437",
}
```
