"""Task 7: fine-tune LLM bằng (Q)LoRA để chuẩn hóa văn bản.

python -m vlnorm.train_lora --model Qwen/Qwen2.5-1.5B-Instruct --seed 42 --load_in_4bit \
    --out outputs/qwen1.5b_r16_s42
Sau đó chấm bằng:
python -m vlnorm.infer_llm --model Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/qwen1.5b_r16_s42/adapter \
    --split dev --load_in_4bit --out results/qwen1.5b_r16_s42

Ghi ra <out>/adapter/ (trọng số LoRA, vài chục MB) và <out>/train_log.json.
Với --save_steps N: lưu checkpoint mỗi N bước vào <out>/checkpoints/; chạy lại đúng lệnh đó sau khi bị ngắt
(ví dụ Colab mất kết nối) thì train tiếp từ checkpoint cuối thay vì từ đầu.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import set_seed
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer

from vlnorm.data import Pair, load_split
from vlnorm.hf_utils import compute_dtype, load_causal_lm, load_tokenizer
from vlnorm.io_utils import save_json
from vlnorm.prompts import build_sft_example

# Gắn LoRA vào mọi lớp Linear trong attention (q,k,v,o) và MLP (gate,up,down) của Qwen/Llama.
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def to_prompt_completion(pair: Pair, output_format: str) -> dict:
    """Tách hội thoại SFT thành prompt (system + user) và completion (assistant).
    Với dạng này TRL chỉ tính loss trên completion."""
    messages = build_sft_example(pair, output_format)["messages"]
    return {"prompt": messages[:-1], "completion": messages[-1:]}


def read_extra(path: Path) -> list[Pair]:
    """Dữ liệu tổng hợp (Task 9): JSONL mỗi dòng {"original", "normalized"}."""
    with open(path, encoding="utf-8") as f:
        return [Pair(r["original"], r["normalized"]) for r in map(json.loads, f) if r]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--r", type=int, default=16, help="rank của LoRA")
    ap.add_argument("--alpha", type=int, default=32, help="lora_alpha; độ lớn cập nhật ∝ alpha / r")
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--max_len", type=int, default=512, help="số token tối đa của prompt + câu trả lời")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2, help="batch hiệu dụng = batch_size × grad_accum")
    ap.add_argument("--output_format", choices=["sentence", "edits"], default="sentence")
    ap.add_argument("--load_in_4bit", action="store_true", help="QLoRA; bỏ cờ này = LoRA trên model bf16/fp16")
    ap.add_argument("--max_train", type=int)
    ap.add_argument("--extra_train", type=Path, action="append", default=[], help="JSONL dữ liệu tổng hợp (lặp lại được)")
    ap.add_argument("--save_steps", type=int, help="lưu checkpoint mỗi N bước để train tiếp nếu bị ngắt; mặc định không lưu")
    ap.add_argument("--keep_ckpt", action="store_true", help="giữ <out>/checkpoints/ sau khi train xong")
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)

    pairs = load_split("train")[: args.max_train]
    for path in args.extra_train:
        pairs += read_extra(path)
    dataset = Dataset.from_list([to_prompt_completion(p, args.output_format) for p in pairs])

    tokenizer = load_tokenizer(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = load_causal_lm(args.model, args.load_in_4bit)
    if args.load_in_4bit:
        # Chuẩn bị model 4-bit để train: bật gradient checkpointing (tính lại activation thay vì lưu → tiết kiệm VRAM)
        # và giữ một số lớp nhỏ (layernorm) ở fp32 cho ổn định.
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(
        r=args.r,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        target_modules=TARGET_MODULES,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)  # đóng băng model gốc, chỉ ma trận LoRA A, B được train
    trainable, total = model.get_nb_trainable_parameters()
    print(f"Tham số train được: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    use_bf16 = compute_dtype() == torch.bfloat16
    config = SFTConfig(
        output_dir=str(args.out / "checkpoints"),
        seed=args.seed,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        bf16=use_bf16,
        fp16=torch.cuda.is_available() and not use_bf16,
        max_length=args.max_len,
        completion_only_loss=True,  # chỉ tính loss trên phần trả lời của assistant
        # Checkpoint = trọng số LoRA + trạng thái optimizer/scheduler/RNG → train tiếp được đúng chỗ dừng.
        # Mặc định không lưu, chỉ lưu adapter cuối cùng (ở dưới).
        save_strategy="steps" if args.save_steps else "no",
        save_steps=args.save_steps or 500,
        save_total_limit=1,  # chỉ giữ checkpoint mới nhất
        logging_steps=10,
        report_to="none",
    )
    trainer = SFTTrainer(model=model, args=config, train_dataset=dataset, processing_class=tokenizer)
    if not use_bf16:
        # Với model lượng tử, TRL ép trọng số LoRA sang bf16 (theo paper QLoRA) bất kể ta train bf16 hay fp16.
        # Train fp16 (T4) dùng GradScaler, mà GradScaler không xử lý được gradient bf16 → crash ở bước đầu.
        # Cách chuẩn của mixed precision fp16: trọng số được train giữ ở fp32, phép tính chạy ở fp16.
        for param in trainer.model.parameters():
            if param.requires_grad:
                param.data = param.data.float()
    adapter_dtype = next(p.dtype for p in trainer.model.parameters() if p.requires_grad)

    # Kiểm tra loss mask: label = -100 ở vị trí bị che (không tính loss).
    # Dùng collator trên 8 ví dụ đầu theo thứ tự gốc (dataloader thì xáo trộn).
    sample = trainer.data_collator([trainer.train_dataset[i] for i in range(min(8, len(trainer.train_dataset)))])
    labels = sample["labels"]
    loss_fraction = (labels != -100).sum().item() / sample["attention_mask"].sum().item()
    first_target = tokenizer.decode(labels[0][labels[0] != -100])
    n_truncated = sum(len(ids) >= args.max_len for ids in trainer.train_dataset["input_ids"])

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    ckpt_dir = args.out / "checkpoints"
    resume = get_last_checkpoint(str(ckpt_dir)) if ckpt_dir.is_dir() else None
    if resume:
        print(f"Train tiếp từ {resume}")
    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume)
    train_seconds = time.time() - t0  # nếu train tiếp: chỉ tính lần chạy này

    trainer.save_model(str(args.out / "adapter"))  # với PeftModel: chỉ lưu trọng số LoRA
    if not args.keep_ckpt:
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    save_json(
        args.out / "train_log.json",
        {
            **{k: str(v) if isinstance(v, Path) else ([str(x) for x in v] if isinstance(v, list) else v)
               for k, v in vars(args).items()},
            "precision": "bf16" if use_bf16 else ("fp16" if torch.cuda.is_available() else "fp32"),
            "adapter_dtype": str(adapter_dtype),
            "resumed_from_step": int(Path(resume).name.split("-")[-1]) if resume else None,
            "n_train": len(pairs),
            "trainable_params": trainable,
            "total_params": total,
            "loss_token_fraction": round(loss_fraction, 4),
            "first_example_target": first_target,
            "n_truncated": n_truncated,
            "train_seconds": round(train_seconds, 1),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
            "log_history": trainer.state.log_history,
        },
    )


if __name__ == "__main__":
    main()
