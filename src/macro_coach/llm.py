from __future__ import annotations

import os
from typing import Any

from .config import get_env


GEMINI_MODEL = get_env("MACRO_COACH_GEMINI_MODEL", "gemini-3.1-flash-lite-preview")
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY")


def set_api_key(key: str) -> None:
    global GEMINI_API_KEY
    GEMINI_API_KEY = key.strip()


def _get_llm():
    api_key = GEMINI_API_KEY or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "Gemini API key is not configured. Add GEMINI_API_KEY or GOOGLE_API_KEY to your environment or .env file."
        )

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as exc:
        raise ImportError("Please install Gemini support with: pip install langchain-google-genai") from exc

    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        temperature=0,
        api_key=api_key,
        convert_system_message_to_human=True,
    )


llm = None


def get_llm():
    global llm
    if llm is None:
        llm = _get_llm()
    return llm


def render_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text)
        if parts:
            return "\n".join(parts)
    return str(content)

