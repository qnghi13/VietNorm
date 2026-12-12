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
from functools import partial
from pathlib import Path

import torch

from vlnorm.data import Pair, load_split
from vlnorm.evaluate import evaluate_file
from vlnorm.hf_utils import GREEDY_KWARGS, load_causal_lm, load_tokenizer
from vlnorm.io_utils import save_json, write_preds
from vlnorm.prompts import CHAT_TEMPLATE_KWARGS, build_messages, build_sft_example, postprocess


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


def max_new_tokens(longest: int, output_format: str) -> int:
    """Số token tối đa được sinh, theo số subword của câu gốc dài nhất trong batch.
    sentence: output thường dài ≈ input → cho dư gấp đôi (ngân sách của mọi run cũ, giữ nguyên).
    edits: câu gần như token nào cũng sửa thì "k → không | bt → biết" dài hơn cả câu chuẩn → gấp ba
    (gấp đôi cắt cụt 2 câu train và 1 câu dev). Sinh dừng ở token kết thúc, nên ngân sách lớn không làm chậm."""
    return (3 if output_format == "edits" else 2) * longest + 16


def generate_batch(
    model, tokenizer, conversations: list[list[dict]], originals: list[str], output_format: str = "sentence"
) -> list[str]:
    """Sinh một batch (greedy). Các prompt ngắn hơn được pad bên trái."""
    prompts = [
        tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, **CHAT_TEMPLATE_KWARGS)
        for conv in conversations
    ]
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    longest = max(len(tokenizer(o, add_special_tokens=False).input_ids) for o in originals)
    gen = model.generate(
        **enc,
        max_new_tokens=max_new_tokens(longest, output_format),
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=stop_token_ids(model, tokenizer),
        **GREEDY_KWARGS,  # greedy, không repetition_penalty (xem hf_utils)
    )
    new_tokens = gen[:, enc["input_ids"].shape[1] :]  # bỏ phần prompt, chỉ giữ phần model sinh thêm
    return [text.strip() for text in tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]


@torch.no_grad()
def chat_generate(
    model, tokenizer, conversations: list[list[dict]], originals: list[str], batch_size: int, generate=generate_batch
) -> tuple[list[str], int]:
    """Sinh câu trả lời cho từng hội thoại, giữ nguyên thứ tự. Trả về (outputs, số câu phải sinh lại).

    Câu nào ra rỗng trong một batch nhiều câu thì sinh lại riêng (batch 1 → không có padding): Gemma-4-E2B
    sinh rỗng cho MỌI câu bị pad trái (smoke Kaggle 12/2026), Gemma-4-E4B thì không. Các run Qwen2.5 / seq2seq
    cũ chưa từng ra rỗng → bước này không đổi kết quả cũ.
    """
    model.eval()
    # Sắp theo độ dài để mỗi batch có độ dài gần nhau → ít padding, chạy nhanh hơn.
    order = sorted(range(len(conversations)), key=lambda i: len(originals[i]))
    outputs: list[str] = [""] * len(conversations)
    regenerated = 0
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        texts = generate(model, tokenizer, [conversations[i] for i in idx], [originals[i] for i in idx])
        for i, text in zip(idx, texts):
            if not text and len(idx) > 1:
                text = generate(model, tokenizer, [conversations[i]], [originals[i]])[0]
                regenerated += 1
            outputs[i] = text
    if regenerated:
        print(f"CẢNH BÁO: {regenerated}/{len(outputs)} câu ra rỗng khi sinh theo batch → đã sinh lại từng câu")
    return outputs, regenerated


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
    generate = partial(generate_batch, output_format=args.output_format)
    raws, regenerated = chat_generate(
        model, tokenizer, conversations, [p.original for p in pairs], args.batch_size, generate=generate
    )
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
            "n_regenerated": regenerated,
        },
    )
    if args.max_eval is None:
        metrics = evaluate_file(args.split, args.out / f"{args.split}.jsonl")
        save_json(args.out / f"{args.split}_metrics.json", metrics)
        print(f"{args.split}: ERR={metrics['err']:.4f} P={metrics['precision']:.4f} R={metrics['recall']:.4f}")


if __name__ == "__main__":
    main()
