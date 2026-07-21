"""LoRA SFT training script for Gemma 3 270M on SVG logo pairs.

This script intentionally avoids TRL/ms-swift-specific dataset magic so the
prompt mask is explicit: labels are -100 for system/user tokens and active only
for the assistant SVG tokens.
"""

from __future__ import annotations

import argparse
import inspect
import json
import random
import shutil
from pathlib import Path
from typing import Any


def load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit("PyYAML is required. Install with: pip install pyyaml") from exc
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def get_nested(config: dict[str, Any], *keys: str, default: Any = None) -> Any:
    value: Any = config
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def prompt_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": message.get("role", ""), "content": message.get("content", "")}
        for message in record.get("messages", [])
        if message.get("role") in {"system", "user"}
    ]


def target_svg(record: dict[str, Any]) -> str:
    for message in record.get("messages", []):
        if message.get("role") == "assistant":
            return message.get("content", "")
    return ""


def format_prompt(tokenizer: Any, record: dict[str, Any]) -> str:
    messages = prompt_messages(record)
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    user = next((m["content"] for m in messages if m["role"] == "user"), "")
    return (
        "<|system|>\n"
        + system
        + "\n<|user|>\n"
        + user
        + "\n<|assistant|>\n"
    )


class SvgSftDataset:
    def __init__(self, records: list[dict[str, Any]], tokenizer: Any, max_seq_length: int):
        self.records = records
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        record = self.records[index]
        prompt = format_prompt(self.tokenizer, record)
        target = target_svg(record)
        eos = self.tokenizer.eos_token or ""

        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        full_ids = self.tokenizer(
            prompt + target + eos,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_seq_length,
        )["input_ids"]
        labels = list(full_ids)
        prompt_len = min(len(prompt_ids), len(labels))
        labels[:prompt_len] = [-100] * prompt_len

        if all(label == -100 for label in labels) and labels:
            labels[-1] = full_ids[-1]

        return {
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
        }


class CausalCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        max_len = max(len(item["input_ids"]) for item in features)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for item in features:
            pad_len = max_len - len(item["input_ids"])
            batch["input_ids"].append(item["input_ids"] + [self.pad_token_id] * pad_len)
            batch["attention_mask"].append(item["attention_mask"] + [0] * pad_len)
            batch["labels"].append(item["labels"] + [-100] * pad_len)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}


def choose_dtype(torch: Any, bf16_config: Any, fp16_config: Any) -> tuple[Any, bool, bool]:
    cuda = torch.cuda.is_available()
    bf16 = bool(cuda and torch.cuda.is_bf16_supported()) if bf16_config == "auto" else bool(bf16_config)
    fp16 = bool(cuda and not bf16) if fp16_config == "auto" else bool(fp16_config)
    dtype = torch.bfloat16 if bf16 else torch.float16 if fp16 else torch.float32
    return dtype, bf16, fp16


def resolve_target_modules(model: Any, requested: list[str]) -> list[str]:
    module_suffixes = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    chosen = [name for name in requested if name in module_suffixes]
    if chosen:
        return chosen
    fallback = [name for name in ("q_proj", "v_proj", "k_proj", "o_proj") if name in module_suffixes]
    if fallback:
        return fallback
    raise ValueError("Could not find LoRA target modules in the loaded model.")


def make_training_args(config: dict[str, Any], output_dir: Path, bf16: bool, fp16: bool) -> Any:
    from transformers import TrainingArguments

    training = config.get("training", {})
    eval_strategy_value = training.get("eval_strategy", "steps")
    do_eval = eval_strategy_value != "no"
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": training.get("per_device_train_batch_size", 1),
        "per_device_eval_batch_size": training.get("per_device_eval_batch_size", 1),
        "gradient_accumulation_steps": training.get("gradient_accumulation_steps", 8),
        "num_train_epochs": training.get("num_train_epochs", 6),
        "learning_rate": float(training.get("learning_rate", 2e-4)),
        "warmup_ratio": float(training.get("warmup_ratio", 0.05)),
        "weight_decay": float(training.get("weight_decay", 0.01)),
        "lr_scheduler_type": training.get("lr_scheduler_type", "cosine"),
        "logging_steps": training.get("logging_steps", 5),
        "eval_steps": training.get("eval_steps", 20),
        "save_steps": training.get("save_steps", 20),
        "save_total_limit": training.get("save_total_limit", 2),
        "bf16": bf16,
        "fp16": fp16,
        "gradient_checkpointing": bool(training.get("gradient_checkpointing", True)),
        "optim": training.get("optim", "adamw_torch"),
        "report_to": training.get("report_to", "none"),
        "remove_unused_columns": False,
        "prediction_loss_only": True,
        "load_best_model_at_end": bool(do_eval),
        "seed": int(training.get("seed", get_nested(config, "project", "seed", default=42))),
    }
    if do_eval:
        kwargs["metric_for_best_model"] = "eval_loss"
        kwargs["greater_is_better"] = False

    signature = inspect.signature(TrainingArguments.__init__)
    if "eval_strategy" in signature.parameters:
        kwargs["eval_strategy"] = eval_strategy_value
    else:
        kwargs["evaluation_strategy"] = eval_strategy_value
    if "save_strategy" in signature.parameters:
        kwargs["save_strategy"] = "steps"

    return TrainingArguments(**kwargs)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a Gemma 3 270M SVG LoRA adapter.")
    parser.add_argument("--config", type=Path, default=Path("train_config.yaml"))
    parser.add_argument("--base-model", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--limit-train", type=int, default=None)
    args = parser.parse_args()

    config = load_yaml(args.config)
    project_root = Path(__file__).resolve().parent
    data_dir = project_root / get_nested(config, "project", "data_dir", default=".")
    train_path = data_dir / get_nested(config, "project", "train_file", default="train.jsonl")
    valid_path = data_dir / get_nested(config, "project", "valid_file", default="valid.jsonl")
    base_model = args.base_model or project_root / get_nested(config, "project", "base_model", default="gemma3-270m")
    output_dir = args.output_dir or project_root / get_nested(config, "project", "output_dir", default="adapter")

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback, Trainer, set_seed

    seed = int(get_nested(config, "project", "seed", default=42))
    set_seed(seed)
    random.seed(seed)

    dtype, bf16, fp16 = choose_dtype(
        torch,
        get_nested(config, "training", "bf16", default="auto"),
        get_nested(config, "training", "fp16", default="auto"),
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    if bool(get_nested(config, "training", "gradient_checkpointing", default=True)):
        model.config.use_cache = False

    lora_cfg = config.get("lora", {})
    target_modules = resolve_target_modules(model, lora_cfg.get("target_modules", []))
    peft_config = LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("alpha", 32)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        target_modules=target_modules,
        bias=lora_cfg.get("bias", "none"),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    train_records = load_jsonl(train_path)
    if args.limit_train is not None:
        train_records = train_records[: args.limit_train]
    valid_records = load_jsonl(valid_path)

    max_seq_length = int(get_nested(config, "training", "max_seq_length", default=3072))
    train_dataset = SvgSftDataset(train_records, tokenizer, max_seq_length)
    valid_dataset = SvgSftDataset(valid_records, tokenizer, max_seq_length)
    collator = CausalCollator(tokenizer.pad_token_id)
    training_args = make_training_args(config, output_dir, bf16=bf16, fp16=fp16)

    callbacks = []
    patience = int(get_nested(config, "training", "early_stopping_patience", default=3))
    if patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=patience))

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=collator,
        callbacks=callbacks,
    )
    trainer.train()

    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    shutil.copy2(args.config, output_dir / "train_config.yaml")
    print(f"Saved LoRA adapter to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
