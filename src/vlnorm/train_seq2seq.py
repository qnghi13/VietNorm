"""Task 5: fine-tune model seq2seq (BARTpho, ViT5) cho chuẩn hóa văn bản.

python -m vlnorm.train_seq2seq --model vinai/bartpho-syllable --seed 42 --out results/bartpho_s42

Ghi ra:
- <out>/dev.jsonl, <out>/test.jsonl   prediction (format chung, xem io_utils); pred đã qua prompts.postprocess
- <out>/config.json                   mọi tham số + thời gian train + VRAM
- <out>/{dev,test}_metrics.json       điểm ERR (chỉ khi chạy trên toàn bộ split)
- <ckpt_dir>/<tên run>/               checkpoint (lớn, không commit)
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

from vlnorm.data import Pair, load_split
from vlnorm.evaluate import evaluate_file
from vlnorm.hf_utils import GREEDY_KWARGS, load_tokenizer
from vlnorm.io_utils import save_json, write_preds
from vlnorm.prompts import postprocess

# T5/ViT5 hay bị tràn số (loss = NaN) khi train fp16, nên giữ fp32 cho họ T5.
FP16_UNSAFE = {"t5", "mt5", "umt5"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="vd: vinai/bartpho-syllable, VietAI/vit5-base")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=float, default=10)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=256, help="số subword tối đa của input và output")
    ap.add_argument("--precision", choices=["auto", "fp16", "fp32"], default="auto")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt_dir", type=Path, default=Path("outputs"))
    ap.add_argument("--keep_ckpt", action="store_true", help="giữ checkpoint (mặc định xóa sau khi ghi prediction)")
    ap.add_argument("--max_train", type=int, help="chỉ dùng N câu train đầu (để thử nhanh)")
    ap.add_argument("--max_eval", type=int, help="chỉ dùng N câu dev/test đầu (để thử nhanh)")
    return ap.parse_args(argv)


def build_dataset(pairs: list[Pair], tokenizer, max_len: int) -> Dataset:
    """Chuyển cặp câu thành token id. `labels` là id của câu chuẩn (đáp án decoder phải sinh)."""
    enc = tokenizer(
        [p.original for p in pairs],
        text_target=[p.normalized for p in pairs],
        max_length=max_len,
        truncation=True,
    )
    return Dataset.from_dict(dict(enc))


@torch.no_grad()  # chỉ suy luận: không lưu đồ thị tính gradient → tiết kiệm bộ nhớ
def generate(model, tokenizer, texts: list[str], batch_size: int, max_len: int) -> list[str]:
    """Sinh câu chuẩn hóa theo từng batch, giữ nguyên thứ tự đầu vào. Greedy (num_beams=1)."""
    model.eval()  # tắt dropout
    outputs: list[str] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        ids = model.generate(**enc, max_new_tokens=max_len, **GREEDY_KWARGS)
        outputs.extend(t.strip() for t in tokenizer.batch_decode(ids, skip_special_tokens=True))
    return outputs


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)  # cố định seed cho python/numpy/torch → chạy lại ra cùng kết quả
    run_name = args.out.name

    train = load_split("train")[: args.max_train]
    dev = load_split("dev")[: args.max_eval]
    test = load_split("test")[: args.max_eval]

    tokenizer = load_tokenizer(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)
    use_fp16 = torch.cuda.is_available() and (
        args.precision == "fp16" or (args.precision == "auto" and model.config.model_type not in FP16_UNSAFE)
    )

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.ckpt_dir / run_name),
        seed=args.seed,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        fp16=use_fp16,
        eval_strategy="epoch",  # cuối mỗi epoch: tính loss trên dev
        save_strategy="epoch",
        load_best_model_at_end=True,  # xong thì nạp lại checkpoint có dev loss thấp nhất
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=1,
        save_only_model=True,  # không lưu trạng thái optimizer (nặng gấp đôi model)
        logging_steps=50,
        report_to="none",
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=build_dataset(train, tokenizer, args.max_len),
        eval_dataset=build_dataset(dev, tokenizer, args.max_len),
        # Ghép các câu dài ngắn khác nhau thành batch: pad input bằng pad_token, pad labels bằng -100
        # (-100 = vị trí bị bỏ qua khi tính loss).
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        processing_class=tokenizer,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    train_seconds = time.time() - t0

    for split, pairs in (("dev", dev), ("test", test)):
        raws = generate(trainer.model, tokenizer, [p.original for p in pairs], args.batch_size, args.max_len)
        # Cùng hậu xử lý với LLM để so sánh công bằng: output rỗng / dài-ngắn bất thường (vd lặp từ) → giữ câu gốc.
        preds = [postprocess(p.original, raw) for p, raw in zip(pairs, raws)]
        write_preds(args.out / f"{split}.jsonl", preds, raws=raws)

    save_json(
        args.out / "config.json",
        {
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "fp16": use_fp16,
            "train_seconds": round(train_seconds, 1),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
            "best_checkpoint": trainer.state.best_model_checkpoint,
        },
    )

    if not args.keep_ckpt:  # mỗi checkpoint BARTpho ~1.6GB: xóa để không đầy ổ đĩa Kaggle
        shutil.rmtree(training_args.output_dir, ignore_errors=True)

    if args.max_eval is None:  # chỉ chấm khi có đủ cả split
        for split in ("dev", "test"):
            metrics = evaluate_file(split, args.out / f"{split}.jsonl")
            save_json(args.out / f"{split}_metrics.json", metrics)
            print(f"{split}: ERR={metrics['err']:.4f} P={metrics['precision']:.4f} R={metrics['recall']:.4f}")


if __name__ == "__main__":
    main()
