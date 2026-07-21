"""Compatibility wrapper around the project-level reward implementation."""

import importlib.util
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REWARD_PATH = PROJECT_ROOT / "reward.py"

spec = importlib.util.spec_from_file_location("_project_reward_impl", REWARD_PATH)
if spec is None or spec.loader is None:
    raise ImportError(f"Cannot load reward implementation from {REWARD_PATH}")

_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_module)

reward_score = _module.reward_score
score_chat_record = _module.score_chat_record
score_svg = _module.score_svg

__all__ = ["reward_score", "score_chat_record", "score_svg"]
