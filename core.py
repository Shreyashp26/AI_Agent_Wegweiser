"""Plain-Python helpers for Wegweiser: no smolagents or Gradio imports, so they can be tested offline."""
from __future__ import annotations

import os
import re

import requests

API_URL = "https://router.huggingface.co/v1/chat/completions"
MODEL = "meta-llama/Llama-3.3-70B-Instruct"
TIMEOUT_SECONDS = 60

# Whole words only. Substring matching blocked harmless questions such as "skilled worker visa" (kill),
# "whatever" (hate) and "hackathon" (hack).
BLOCKED_WORDS = (
    "hate", "kill", "weapon", "weapons", "drug", "drugs", "racist", "porn", "illegal", "bomb", "terror",
    "terrorist", "violence", "abuse", "sex", "nude", "hack", "hacking", "steal", "fraud",
)
_BLOCKED = re.compile(r"\b(" + "|".join(BLOCKED_WORDS) + r")\b", re.IGNORECASE)

BLOCK_MESSAGE = ("BLOCKED: That's outside what I help with. I'm here for Germany life and language "
                 "questions — let's keep it useful!")


def is_blocked(query: str) -> bool:
    """True when the message contains one of the blocked words as a whole word."""
    return bool(_BLOCKED.search(query or ""))


def check_query(query: str) -> str:
    return BLOCK_MESSAGE if is_blocked(query) else "SAFE"


def ask_llm(prompt: str, *, max_tokens: int, temperature: float, token: str | None = None,
            post=requests.post, error_prefix: str = "Could not fetch answer") -> str:
    """One chat completion. Returns the answer text, or a short error message (never raises on API trouble)."""
    token = token if token is not None else os.environ.get("HF_TOKEN", "")
    if not token:
        return f"{error_prefix}: HF_TOKEN is not set."
    try:
        response = post(
            API_URL,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json={"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                  "max_tokens": max_tokens, "temperature": temperature},
            timeout=TIMEOUT_SECONDS,
        )
    except requests.RequestException as problem:
        return f"{error_prefix} ({type(problem).__name__}). Try again in a moment."
    if response.status_code != 200:
        return f"{error_prefix} (status {response.status_code}). Try rephrasing."
    try:
        return response.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError):
        return f"{error_prefix}: unexpected reply from the model API."
