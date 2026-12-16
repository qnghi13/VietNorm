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
from torch import nn
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from peft.tuners.lora import LoraLayer
from transformers import set_seed
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer

from vlnorm.data import Pair, load_split
from vlnorm.hf_utils import compute_dtype, load_causal_lm, load_tokenizer
from vlnorm.io_utils import save_json
from vlnorm.prompts import CHAT_TEMPLATE_KWARGS, build_sft_example

# Gắn LoRA vào MỌI lớp Linear của phần ngôn ngữ (trừ lớp đầu ra lm_head).
# - Qwen2.5: đúng bằng q,k,v,o (attention) + gate,up,down (MLP) như các run cũ.
# - Qwen3.5: thêm các phép chiếu của lớp linear attention (in_proj_qkv, out_proj, ...), 18/24 lớp.
# - Gemma 4: model nạp kèm phần xử lý ảnh/âm thanh → loại trừ chúng, chỉ train phần ngôn ngữ.
LORA_TARGETS = "all-linear"
LORA_EXCLUDE = r".*(vision|audio).*"  # peft so khớp bằng re.fullmatch với tên đầy đủ của module


def lora_config(r: int, alpha: int, dropout: float) -> LoraConfig:
    return LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=LORA_TARGETS,
                      exclude_modules=LORA_EXCLUDE, task_type="CAUSAL_LM")


def lora_modules(model) -> list[str]:
    """Tên ngắn các lớp THẬT SỰ được gắn LoRA. (peft_config.target_modules không dùng được: với "all-linear"
    nó liệt kê mọi lớp Linear trước khi áp exclude_modules, kể cả tháp vision/audio của Gemma.)"""
    return sorted({name.split(".")[-1] for name, module in model.named_modules() if isinstance(module, LoraLayer)})


def _to_fp32(module, inputs, output):
    return output.float()


def prepare_kbit(model):
    """peft.prepare_model_for_kbit_training, trừ một điểm: các BẢNG LỚN (mọi nn.Embedding và lm_head) giữ
    nguyên fp16/bf16 thay vì bị ép lên fp32.

    Hàm của peft đóng băng model, ép mọi tham số chưa lượng tử sang fp32 (cho ổn định) và bật gradient
    checkpointing. Các bảng lớn không vừa T4 ở fp32: embedding/lm_head của Qwen3.5-9B mỗi cái ~3,8 GiB,
    bảng embedding theo từng lớp của Gemma 4 ~9–10 GiB (OOM thật trên Kaggle). Chúng bị đóng băng nên
    fp32 không giúp gì, và kết quả tính toán vẫn y hệt peft:
    - lm_head: khi train fp16/bf16, autocast ép trọng số về fp16/bf16 trước phép nhân → fp32 không đổi gì.
    - embedding đầu vào: peft làm đầu ra của nó (dòng residual chảy qua mọi lớp) thành fp32; hook `_to_fp32`
      ép lại y như vậy (giá trị fp16 đổi sang fp32 là chính xác, không làm tròn).
    """
    main = model.get_input_embeddings()
    tables = [m for m in model.modules() if isinstance(m, nn.Embedding)]
    if model.get_output_embeddings() is not None:
        tables.append(model.get_output_embeddings())
    # Tạm tháo tham số `weight` khỏi các bảng để peft không thấy (và không ép kiểu); module, hook vẫn giữ nguyên.
    hidden = [(m, m._parameters.pop("weight")) for m in tables if m._parameters.get("weight") is not None]
    try:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    finally:
        for module, weight in hidden:
            module._parameters["weight"] = weight
            weight.requires_grad_(False)
    main.register_forward_hook(_to_fp32)
    return model


def to_prompt_completion(pair: Pair, output_format: str, glossary: str | None = None) -> dict:
    """Tách hội thoại SFT thành prompt (system + user) và completion (assistant).
    Với dạng này TRL chỉ tính loss trên completion."""
    messages = build_sft_example(pair, output_format, glossary)["messages"]
    # TRL truyền cột "chat_template_kwargs" của từng ví dụ vào apply_chat_template
    return {"prompt": messages[:-1], "completion": messages[-1:], "chat_template_kwargs": CHAT_TEMPLATE_KWARGS}


def read_extra(path: Path, use_glossary: bool = True) -> list[tuple[Pair, str | None]]:
    """Dữ liệu tổng hợp: JSONL mỗi dòng {"original", "normalized", "glossary"?}. "glossary" (giai đoạn B, da_synth)
    là nội dung ô "Từ điển"; thiếu, null hoặc use_glossary=False → ô trống như giai đoạn A."""
    with open(path, encoding="utf-8") as f:
        rows = [r for r in map(json.loads, f) if r]
    return [(Pair(r["original"], r["normalized"]), r.get("glossary") if use_glossary else None) for r in rows]


def sft_config(args: argparse.Namespace, use_bf16: bool) -> SFTConfig:
    """Cấu hình train của TRL (tách riêng để test được mà không cần model)."""
    return SFTConfig(
        output_dir=str(args.out / "checkpoints"),
        seed=args.seed,
        num_train_epochs=args.epochs,
        # max_steps > 0 thì Trainer bỏ qua num_train_epochs. Dùng khi thêm dữ liệu tổng hợp: giữ nguyên
        # tổng số bước như run gốc, để chênh lệch không đến từ việc "train lâu hơn".
        max_steps=args.max_steps or -1,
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
    ap.add_argument("--no_extra_glossary", action="store_true",
                    help="bỏ trường glossary của --extra_train, ô từ điển luôn trống (giai đoạn B, cấu hình 3)")
    ap.add_argument("--max_steps", type=int, help="tổng số bước train (thay cho --epochs); giữ bằng run gốc khi thêm --extra_train")
    ap.add_argument("--save_steps", type=int, help="lưu checkpoint mỗi N bước để train tiếp nếu bị ngắt; mặc định không lưu")
    ap.add_argument("--keep_ckpt", action="store_true", help="giữ <out>/checkpoints/ sau khi train xong")
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)

    examples: list[tuple[Pair, str | None]] = [(p, None) for p in load_split("train")[: args.max_train]]
    n_real = len(examples)
    for path in args.extra_train:
        examples += read_extra(path, use_glossary=not args.no_extra_glossary)
    pairs = [p for p, _ in examples]
    dataset = Dataset.from_list([to_prompt_completion(p, args.output_format, g) for p, g in examples])

    tokenizer = load_tokenizer(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = load_causal_lm(args.model, args.load_in_4bit)
    if args.load_in_4bit:
        # Chuẩn bị model 4-bit để train: bật gradient checkpointing (tính lại activation thay vì lưu → tiết kiệm VRAM)
        # và giữ một số lớp nhỏ (layernorm) ở fp32 cho ổn định.
        model = prepare_kbit(model)
    model = get_peft_model(model, lora_config(args.r, args.alpha, args.dropout))  # đóng băng model gốc, chỉ ma trận LoRA A, B được train
    trainable, total = model.get_nb_trainable_parameters()
    print(f"Tham số train được: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    use_bf16 = compute_dtype() == torch.bfloat16
    config = sft_config(args, use_bf16)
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
            "n_extra": len(pairs) - n_real,  # số cặp tổng hợp (--extra_train)
            "n_with_glossary": sum(g is not None for _, g in examples),
            "trainable_params": trainable,
            "lora_target_modules": lora_modules(model),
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
