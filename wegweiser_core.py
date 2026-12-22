"""Plain-Python helpers for Wegweiser (no smolagents import, so they are easy to test)."""

import os
import re
import time

import requests

HF_CHAT_URL = "https://router.huggingface.co/v1/chat/completions"
HF_MODEL = "meta-llama/Llama-3.3-70B-Instruct"

BLOCKED_MESSAGE = (
    "BLOCKED: That's outside what I help with. I'm here for Germany life and "
    "language questions, so let's keep it useful!"
)

# Whole words only. The old filter did a substring match, so it blocked
# "skilled worker visa" ("kill"), "whatever" ("hate"), "drugstore" and "hackathon".
# "illegal", "abuse" and "violence" are deliberately NOT blocked: newcomers
# legitimately ask "is it illegal to ...?" and need to find help for domestic violence.
_BLOCKED_PATTERN = re.compile(
    r"\b("
    r"hate|hating|kill|kills|killing|killed|"
    r"weapons?|drugs?|racist|racists|porn\w*|bombs?|terror\w*|"
    r"sex|nude|nudes|hack|hacks|hacking|hacker|hackers|"
    r"steal|steals|stealing|fraud"
    r")\b",
    re.IGNORECASE,
)


def is_blocked(query: str) -> bool:
    """True if the query contains a blocked word (whole-word match, any case)."""
    return bool(_BLOCKED_PATTERN.search(query))


def check_query(query: str) -> str:
    """Return 'SAFE', or the BLOCKED message shown to the user."""
    return BLOCKED_MESSAGE if is_blocked(query) else "SAFE"


def ask_llm(
    prompt: str,
    max_tokens: int,
    temperature: float,
    error_label: str = "answer",
    timeout: float = 30,
    retries: int = 2,
    sleep=time.sleep,
) -> str:
    """Send one prompt to the Hugging Face router and return the reply text.

    Retries on connection errors, timeouts, HTTP 429 and 5xx. Never raises:
    on failure it returns a short message the agent can show to the user.
    """
    headers = {
        "Authorization": f"Bearer {os.environ.get('HF_TOKEN', '')}",
        "Content-Type": "application/json",
    }
    body = {
        "model": HF_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    status = None
    for attempt in range(retries + 1):
        try:
            response = requests.post(HF_CHAT_URL, headers=headers, json=body, timeout=timeout)
            status = response.status_code
            if status == 200:
                return response.json()["choices"][0]["message"]["content"]
            retryable = status == 429 or status >= 500
        except requests.RequestException:
            status = "network error"
            retryable = True
        except (KeyError, IndexError, ValueError):
            return f"Could not read the {error_label} (unexpected reply). Try rephrasing."
        if not retryable or attempt == retries:
            break
        sleep(2 ** attempt)
    return f"Could not fetch the {error_label} (status {status}). Try again in a moment or rephrase."
