import argparse
import json
import math
from collections import Counter
from pathlib import Path

from train import DEFAULT_TARGET_MODULES, file_sha256, load_yaml, read_training_rows

IGNORE_INDEX = -100
TRUNCATION_HEAD_TOKENS = 512


def find_all(haystack, needle):
    n = len(needle)
    return [i for i in range(len(haystack) - n + 1) if haystack[i : i + n] == needle]


def build_labels(ids, response_ids, instruction_ids):
    """Supervise from each response marker up to the next instruction marker."""
    labels = [IGNORE_INDEX] * len(ids)
    instruction_starts = find_all(ids, instruction_ids)
    for start in find_all(ids, response_ids):
        begin = start + len(response_ids)
        end = next((i for i in instruction_starts if i > begin), len(ids))
        labels[begin:end] = ids[begin:end]
    return labels


def truncate(ids, max_length, n_assistant):
    """Cut dialogues at the end; cut single-answer rows in the middle so the answer survives."""
    if len(ids) <= max_length:
        return ids
    if n_assistant == 1:
        return ids[:TRUNCATION_HEAD_TOKENS] + ids[-(max_length - TRUNCATION_HEAD_TOKENS) :]
    return ids[:max_length]


def encode(rows, tokenizer, cfg):
    """Tokenize chat rows and mask everything but the assistant responses."""
    instruction_ids = tokenizer.encode(cfg["instruction_part"], add_special_tokens=False)
    response_ids = tokenizer.encode(cfg["response_part"], add_special_tokens=False)
    template_kwargs = cfg.get("chat_template_kwargs", {})

    samples, turns, dropped = [], Counter(), 0
    for row in rows:
        n_assistant = sum(m["role"] == "assistant" for m in row["messages"])
        text = tokenizer.apply_chat_template(row["messages"], tokenize=False, **template_kwargs)
        ids = tokenizer.encode(text, add_special_tokens=False)
        ids = truncate(ids, cfg["max_seq_length"], n_assistant)
        labels = build_labels(ids, response_ids, instruction_ids)
        if all(label == IGNORE_INDEX for label in labels):
            dropped += 1
            continue
        turns[n_assistant] += 1
        samples.append({"input_ids": ids, "labels": labels})
    return samples, turns, dropped


class Collator:
    """Right-pad a batch and count the supervised tokens."""

    def __init__(self, pad_id):
        self.pad_id = pad_id
        self.total = 0

    def __call__(self, features):
        import torch

        width = max(len(f["input_ids"]) for f in features)
        batch = {"input_ids": [], "labels": [], "attention_mask": []}
        for f in features:
            n = len(f["input_ids"])
            pad = width - n
            batch["input_ids"].append(f["input_ids"] + [self.pad_id] * pad)
            batch["labels"].append(f["labels"] + [IGNORE_INDEX] * pad)
            batch["attention_mask"].append([1] * n + [0] * pad)
        batch = {k: torch.tensor(v) for k, v in batch.items()}
        self.total += int((batch["labels"] != IGNORE_INDEX).sum())
        return batch


def load_model(cfg):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    quantization = None
    if cfg["load_in_4bit"]:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"],
        quantization_config=quantization,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    if cfg["load_in_4bit"]:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.enable_input_require_grads()
    lora = cfg["lora"]
    model = get_peft_model(
        model,
        LoraConfig(
            r=lora["r"],
            lora_alpha=lora["alpha"],
            lora_dropout=lora["dropout"],
            target_modules=lora.get("target_modules", DEFAULT_TARGET_MODULES),
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()
    return model


def warmup_steps(n_samples, cfg):
    steps_per_epoch = math.ceil(n_samples / (cfg["batch_size"] * cfg["grad_accum"]))
    return max(1, math.ceil(cfg["warmup_ratio"] * steps_per_epoch * cfg["epochs"]))


def train(cfg):
    data_path = Path(cfg["data"])
    if not data_path.is_file():
        raise FileNotFoundError(f"Training data not found: {data_path}")

    from datasets import Dataset
    from transformers import AutoTokenizer, Trainer, TrainingArguments

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    samples, turns, dropped = encode(read_training_rows(data_path), tokenizer, cfg)
    if not samples:
        raise ValueError(f"No row in {data_path} has a supervised response after truncation")
    print(
        f"{len(samples)} samples, {dropped} dropped, assistant turns: {dict(sorted(turns.items()))}"
    )

    out_dir = Path(cfg["output_dir"]) / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    collator = Collator(tokenizer.pad_token_id)
    trainer = Trainer(
        model=load_model(cfg),
        args=TrainingArguments(
            output_dir=str(out_dir),
            per_device_train_batch_size=cfg["batch_size"],
            gradient_accumulation_steps=cfg["grad_accum"],
            num_train_epochs=cfg["epochs"],
            learning_rate=cfg["lr"],
            warmup_steps=warmup_steps(len(samples), cfg),
            lr_scheduler_type=cfg["scheduler"],
            optim=cfg["optim"],
            weight_decay=cfg["weight_decay"],
            logging_steps=cfg["logging_steps"],
            save_steps=cfg["save_steps"],
            save_total_limit=cfg["save_total_limit"],
            seed=cfg["seed"],
            bf16=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            report_to=cfg["report_to"],
        ),
        train_dataset=Dataset.from_list(samples),
        data_collator=collator,
    )
    result = trainer.train()

    final_dir = out_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    meta = {
        "run_name": cfg["run_name"],
        "model": cfg["model"],
        "data_sha256": file_sha256(data_path),
        "num_samples": len(samples),
        "dropped_by_truncation": dropped,
        "assistant_turn_distribution": dict(sorted(turns.items())),
        "total_optimized_tokens": collator.total,
        "train_loss": result.metrics["train_loss"],
        "config": cfg,
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser(description="Response-only LoRA trainer (transformers + PEFT).")
    ap.add_argument("--config", required=True, help="Path to the YAML run config.")
    args = ap.parse_args()
    train(load_yaml(args.config))


if __name__ == "__main__":
    main()
