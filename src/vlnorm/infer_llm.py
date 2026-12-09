"""Task 6: chạy LLM (zero-shot / few-shot / có adapter LoRA) để chuẩn hóa một split.

python -m vlnorm.infer_llm --model Qwen/Qwen2.5-1.5B-Instruct --split dev --few_shot 5 \
    --load_in_4bit --out results/qwen1.5b_5shot
python -m vlnorm.infer_llm --model Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/qwen1.5b_r16_s42/adapter \
    --split dev --load_in_4bit --out results/qwen1.5b_r16_s42
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import torch

from vlnorm.data import Pair, load_split
from vlnorm.evaluate import evaluate_file
from vlnorm.hf_utils import GREEDY_KWARGS, load_causal_lm, load_tokenizer
from vlnorm.io_utils import save_json, write_preds
from vlnorm.prompts import build_messages, build_sft_example, postprocess


def few_shot_messages(train: list[Pair], k: int, seed: int, output_format: str) -> list[dict]:
    """k ví dụ mẫu (user, assistant) chọn ngẫu nhiên cố định theo seed, chèn sau system prompt."""
    if k == 0:
        return []
    examples = random.Random(seed).sample(train, k)
    turns: list[dict] = []
    for pair in examples:
        turns.extend(build_sft_example(pair, output_format)["messages"][1:])  # bỏ system, giữ user + assistant
    return turns


def build_conversation(original: str, shots: list[dict], output_format: str) -> list[dict]:
    system, user = build_messages(original, output_format=output_format)
    return [system, *shots, user]


def stop_token_ids(model, tokenizer) -> list[int]:
    """Token dừng sinh = token dừng trong generation_config của model ∪ token kết thúc của tokenizer.
    Qwen3.5 không có generation_config.json, config đặt eos = <|endoftext|>, trong khi lượt trả lời trong
    chat template kết thúc bằng <|im_end|> (= tokenizer.eos_token) → thiếu thì model sinh tràn sang lượt sau.
    Với Qwen2.5 / Gemma 4, tập này trùng với danh sách sẵn có."""
    ids = model.generation_config.eos_token_id
    ids = [] if ids is None else ([ids] if isinstance(ids, int) else list(ids))
    return sorted({*ids, tokenizer.eos_token_id})


@torch.no_grad()
def chat_generate(model, tokenizer, conversations: list[list[dict]], originals: list[str], batch_size: int) -> list[str]:
    """Sinh câu trả lời cho từng hội thoại, giữ nguyên thứ tự. Greedy decoding."""
    model.eval()
    # Sắp theo độ dài để mỗi batch có độ dài gần nhau → ít padding, chạy nhanh hơn.
    order = sorted(range(len(conversations)), key=lambda i: len(originals[i]))
    outputs: list[str] = [""] * len(conversations)
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        prompts = [
            tokenizer.apply_chat_template(conversations[i], tokenize=False, add_generation_prompt=True) for i in idx
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        # Output thường dài ≈ input; cho dư gấp đôi số subword của câu gốc dài nhất trong batch.
        longest = max(len(tokenizer(originals[i], add_special_tokens=False).input_ids) for i in idx)
        gen = model.generate(
            **enc,
            max_new_tokens=2 * longest + 16,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=stop_token_ids(model, tokenizer),
            **GREEDY_KWARGS,  # greedy, không repetition_penalty (xem hf_utils)
        )
        new_tokens = gen[:, enc["input_ids"].shape[1] :]  # bỏ phần prompt, chỉ giữ phần model sinh thêm
        for i, text in zip(idx, tokenizer.batch_decode(new_tokens, skip_special_tokens=True)):
            outputs[i] = text.strip()
    return outputs


def config_path(out: Path, split: str) -> Path:
    """dev → config.json (rescore đọc output_format ở đây); split khác → <split>_config.json,
    để chạy test vào cùng thư mục run không ghi đè cấu hình của lần chạy dev."""
    return out / ("config.json" if split == "dev" else f"{split}_config.json")


def load_for_inference(model_name: str, adapter: Path | None, load_in_4bit: bool):
    tokenizer = load_tokenizer(model_name)
    tokenizer.padding_side = "left"  # model decoder-only sinh tiếp ở bên PHẢI → pad phải nằm bên trái
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_causal_lm(model_name, load_in_4bit)
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter))  # gắn trọng số LoRA đã train lên model gốc
    return model, tokenizer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", type=Path, help="thư mục adapter LoRA (từ train_lora)")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--few_shot", type=int, default=0)
    ap.add_argument("--shot_seed", type=int, default=0)
    ap.add_argument("--output_format", choices=["sentence", "edits"], default="sentence")
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_eval", type=int, help="chỉ chạy N câu đầu (để thử nhanh)")
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    pairs = load_split(args.split)[: args.max_eval]
    shots = few_shot_messages(load_split("train"), args.few_shot, args.shot_seed, args.output_format)
    conversations = [build_conversation(p.original, shots, args.output_format) for p in pairs]

    model, tokenizer = load_for_inference(args.model, args.adapter, args.load_in_4bit)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    raws = chat_generate(model, tokenizer, conversations, [p.original for p in pairs], args.batch_size)
    seconds = time.time() - t0

    preds = [postprocess(p.original, raw, args.output_format) for p, raw in zip(pairs, raws)]
    write_preds(args.out / f"{args.split}.jsonl", preds, raws=raws)
    save_json(
        config_path(args.out, args.split),
        {
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "infer_seconds": round(seconds, 1),
            "seconds_per_sentence": round(seconds / max(len(pairs), 1), 3),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
        },
    )
    if args.max_eval is None:
        metrics = evaluate_file(args.split, args.out / f"{args.split}.jsonl")
        save_json(args.out / f"{args.split}_metrics.json", metrics)
        print(f"{args.split}: ERR={metrics['err']:.4f} P={metrics['precision']:.4f} R={metrics['recall']:.4f}")


if __name__ == "__main__":
    main()
