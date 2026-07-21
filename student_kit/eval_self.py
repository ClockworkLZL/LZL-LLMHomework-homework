"""Self-evaluation for base Gemma 3 270M versus the LoRA adapter.

Typical usage after training:

    python student_kit/eval_self.py \
      --base-model ./gemma3-270m \
      --adapter ./adapter \
      --valid valid.jsonl \
      --output results.json

For a fast pipeline check without a downloaded model:

    python student_kit/eval_self.py --dry-run-targets --valid valid.jsonl
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from reward import score_svg  # noqa: E402


SVG_CLOSE_RE = re.compile(r"</svg\s*>", re.IGNORECASE)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def user_prompt(record: dict[str, Any]) -> str:
    for message in record.get("messages", []):
        if message.get("role") == "user":
            return message.get("content", "")
    return ""


def target_svg(record: dict[str, Any]) -> str:
    for message in record.get("messages", []):
        if message.get("role") == "assistant":
            return message.get("content", "")
    return ""


def prompt_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": message.get("role", ""), "content": message.get("content", "")}
        for message in record.get("messages", [])
        if message.get("role") in {"system", "user"}
    ]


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


def summarize_examples(examples: list[dict[str, Any]]) -> dict[str, Any]:
    if not examples:
        return {
            "count": 0,
            "score_mean": 0.0,
            "score_median": 0.0,
            "score_min": 0.0,
            "score_max": 0.0,
            "component_means": {},
        }

    scores = [float(item["reward"]["score"]) for item in examples]
    component_names = examples[0]["reward"]["components"].keys()
    component_means = {
        name: round(
            statistics.fmean(float(item["reward"]["components"][name]) for item in examples),
            6,
        )
        for name in component_names
    }
    return {
        "count": len(examples),
        "score_mean": round(statistics.fmean(scores), 6),
        "score_median": round(statistics.median(scores), 6),
        "score_min": round(min(scores), 6),
        "score_max": round(max(scores), 6),
        "component_means": component_means,
    }


def score_predictions(records: list[dict[str, Any]], predictions: list[str], label: str) -> dict[str, Any]:
    examples = []
    for index, (record, prediction) in enumerate(zip(records, predictions)):
        reward = score_svg(user_prompt(record), prediction)
        examples.append(
            {
                "index": index,
                "prompt": user_prompt(record),
                "prediction": prediction,
                "reward": reward,
            }
        )
    return {"label": label, "summary": summarize_examples(examples), "examples": examples}


def load_model_and_tokenizer(base_model: Path | str, adapter: Path | str | None = None) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        else:
            dtype = torch.float16
        device_map: str | None = "auto"
    else:
        dtype = torch.float32
        device_map = None

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=dtype,
        device_map=device_map,
        trust_remote_code=True,
    )

    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)

    model.eval()
    return model, tokenizer


def generate_predictions(
    records: list[dict[str, Any]],
    base_model: Path,
    adapter: Path | None,
    max_new_tokens: int,
    repetition_penalty: float,
) -> list[str]:
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class StopOnSvgClose(StoppingCriteria):
        def __init__(self, start_length: int):
            self.start_length = start_length

        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
            generated = input_ids[0, self.start_length :]
            if generated.numel() < 4:
                return False
            tail = tokenizer.decode(generated[-80:], skip_special_tokens=False).lower()
            return "</svg>" in tail

    model, tokenizer = load_model_and_tokenizer(base_model, adapter)
    predictions: list[str] = []
    try:
        for record in records:
            prompt = format_prompt(tokenizer, record)
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            device = next(model.parameters()).device
            inputs = {key: value.to(device) for key, value in inputs.items()}
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    repetition_penalty=repetition_penalty,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    stopping_criteria=StoppingCriteriaList([StopOnSvgClose(inputs["input_ids"].shape[1])]),
                    use_cache=True,
                )
            new_tokens = output[0, inputs["input_ids"].shape[1] :]
            decoded = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            close_match = SVG_CLOSE_RE.search(decoded)
            if close_match:
                decoded = decoded[: close_match.end()]
            predictions.append(decoded)
    finally:
        del model
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return predictions


def compute_delta(base: dict[str, Any] | None, finetuned: dict[str, Any] | None) -> dict[str, Any] | None:
    if not base or not finetuned:
        return None
    base_mean = base["summary"]["score_mean"]
    tuned_mean = finetuned["summary"]["score_mean"]
    delta = {
        "score_mean": round(tuned_mean - base_mean, 6),
        "relative_score_mean_pct": round(100.0 * (tuned_mean - base_mean) / max(1e-9, base_mean), 3),
        "component_means": {},
    }
    for name, tuned_value in finetuned["summary"]["component_means"].items():
        base_value = base["summary"]["component_means"].get(name, 0.0)
        delta["component_means"][name] = round(tuned_value - base_value, 6)
    return delta


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate base and LoRA SVG-logo models.")
    parser.add_argument("--valid", type=Path, default=PROJECT_ROOT / "valid.jsonl")
    parser.add_argument("--base-model", type=Path, default=PROJECT_ROOT / "gemma3-270m")
    parser.add_argument("--adapter", type=Path, default=PROJECT_ROOT / "adapter")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results.json")
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--dry-run-targets",
        action="store_true",
        help="Score the gold validation SVGs instead of loading a model.",
    )
    args = parser.parse_args()

    records = load_jsonl(args.valid)
    if args.limit is not None:
        records = records[: args.limit]

    payload: dict[str, Any] = {
        "metadata": {
            "valid_file": str(args.valid),
            "num_examples": len(records),
            "decode": {
                "max_new_tokens": args.max_new_tokens,
                "do_sample": False,
                "repetition_penalty": args.repetition_penalty,
            },
            "reward_file": str(PROJECT_ROOT / "reward.py"),
        }
    }

    if args.dry_run_targets:
        gold_predictions = [target_svg(record) for record in records]
        payload["gold_reference"] = score_predictions(records, gold_predictions, "gold_reference")
        payload["metadata"]["mode"] = "dry_run_targets"
    else:
        payload["metadata"]["mode"] = "base_vs_adapter"
        if not args.base_model.exists():
            raise FileNotFoundError(
                f"Base model path not found: {args.base_model}. "
                "Download Gemma 3 270M from ModelScope or pass --base-model."
            )

        base_predictions = generate_predictions(
            records,
            args.base_model,
            adapter=None,
            max_new_tokens=args.max_new_tokens,
            repetition_penalty=args.repetition_penalty,
        )
        payload["base"] = score_predictions(records, base_predictions, "base")
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        if not args.adapter.exists():
            raise FileNotFoundError(
                f"Adapter path not found: {args.adapter}. Train first with train_peft.py or pass --adapter."
            )
        tuned_predictions = generate_predictions(
            records,
            args.base_model,
            adapter=args.adapter,
            max_new_tokens=args.max_new_tokens,
            repetition_penalty=args.repetition_penalty,
        )
        payload["finetuned"] = score_predictions(records, tuned_predictions, "finetuned")
        payload["delta"] = compute_delta(payload["base"], payload["finetuned"])

    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    compact = {"metadata": payload["metadata"]}
    for key in ("gold_reference", "base", "finetuned"):
        if key in payload:
            compact[key] = payload[key]["summary"]
    if "delta" in payload:
        compact["delta"] = payload["delta"]
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
