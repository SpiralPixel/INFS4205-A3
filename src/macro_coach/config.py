from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MACRO_NOTES_DIR = DATA_DIR / "macro_notes"
SCREENSHOT_CASES_PATH = DATA_DIR / "screenshot_cases" / "cases.jsonl"
EVAL_PATH = PROJECT_ROOT / "eval" / "benchmark.jsonl"


def load_environment() -> None:
    if load_dotenv:
        load_dotenv(PROJECT_ROOT / ".env")


def get_env(name: str, default: str) -> str:
    return os.getenv(name, default)

