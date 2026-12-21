"""LoRA fine-tuning entrypoint for IndicTrans2 dist-200M (run on Kaggle, week 3).

Memory budget (README): fp16 + LoRA r=16 at max_len 128, batch 8, grad-accum 4
≈ 6-8 GB -> single T4/P100 (16 GB). ~3-5 h per direction for 150k pairs;
checkpoints push to HF Hub every epoch (Kaggle containers are ephemeral).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_pairs(path: Path, limit: int | None = None) -> list[dict[str, str]]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True, help="pair id, e.g. hi-en")
    ap.add_argument("--train-file", default="data/derived/{pair}.jsonl")
    ap.add_argument("--dev-file", default="data/gold/dev_{pair}.jsonl")
    ap.add_argument("--model-id", default=None, help="override base checkpoint")
    ap.add_argument("--push-to", default=None, help="HF repo id for epoch checkpoints")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=128)
    args = ap.parse_args()

    import importlib.util

    if importlib.util.find_spec("torch") is None:
        raise SystemExit("torch required — run this on Kaggle/Colab per the README compute plan")
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )

    from indic_mt.config import SUPPORTED_PAIRS, Settings

    spec = SUPPORTED_PAIRS[args.pair]
    settings = Settings.from_env()
    model_id = args.model_id or (
        settings.translator_model_id if spec.direction == "indic_to_en" else settings.translator_model_id_en_indic
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=settings.lora_r,
            lora_alpha=settings.lora_alpha,
            lora_dropout=0.05,
            target_modules=["q", "v", "k", "o", "fc"],
        ),
    )
    model.print_trainable_parameters()

    rows = load_pairs(Path(args.train_file.format(pair=args.pair)), settings.train_subsample_per_direction)

    def encode(batch: dict) -> dict:
        enc = tokenizer(batch["src"], truncation=True, max_length=args.max_len, padding="max_length")
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(batch["tgt"], truncation=True, max_length=args.max_len)
        enc["labels"] = labels["input_ids"]
        return enc

    ds = Dataset.from_list(rows).map(encode, batched=True, remove_columns=["src", "tgt"])
    args_ = Seq2SeqTrainingArguments(
        output_dir=f"checkpoints/{args.pair}",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        fp16=torch.cuda.is_available(),
        learning_rate=2e-4,
        logging_steps=100,
        save_strategy="epoch",
        push_to_hub=bool(args.push_to),
        hub_model_id=args.push_to,
        report_to=[],
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=args_,
        train_dataset=ds,
        data_collator=tokenizer.pad if hasattr(tokenizer, "pad") else None,
        tokenizer=tokenizer,
    )
    trainer.train()
    if args.push_to:
        trainer.push_to_hub()


if __name__ == "__main__":
    main()
