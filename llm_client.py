
"""Reliable chat-completion client for the Support Copilot."""

import os
import time
import warnings

import mock_llm


BASE_DELAY = 0.05
MAX_RETRIES = 3

STATS = {
    "requests": 0,
    "rate_limits": 0,
    "recovered_rate_limits": 0,
    "truncated_responses": 0
}


def reset_stats():
    """Reset client statistics before an independent run."""

    for key in STATS:
        STATS[key] = 0


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Call the chat model with retry and error handling."""

    mode = os.getenv(
        "LLM_MODE", "mock"
    ).lower()

    if mode == "live":

        import requests

        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:

            raise RuntimeError(
                "OPENROUTER_API_KEY is required in live mode."
            )

        post_function = requests.post

        url = mock_llm.URL

    else:

        api_key = "offline-mock"

        post_function = mock_llm.post

        url = mock_llm.URL

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    pending_rate_limits = 0

    for attempt in range(MAX_RETRIES + 1):

        STATS["requests"] += 1

        response = post_function(
            url,
            headers=headers,
            json=payload,
            timeout=30
        )

        if response.status_code == 200:

            STATS["recovered_rate_limits"] += (
                pending_rate_limits
            )

            choice = response.json()["choices"][0]

            if choice.get("finish_reason") == "length":

                STATS["truncated_responses"] += 1

                warnings.warn(
                    "LLM response truncated: "
                    "maximum token limit reached."
                )

            return choice["message"]["content"]

        if response.status_code == 429:

            STATS["rate_limits"] += 1

            pending_rate_limits += 1

            if attempt < MAX_RETRIES:

                delay = BASE_DELAY * (2 ** attempt)

                time.sleep(delay)

                continue

            raise RuntimeError(
                "HTTP 429: maximum retry limit exceeded."
            )

        raise RuntimeError(
            f"HTTP {response.status_code}: "
            f"{response.text}"
        )


def reset():
    """Reset the mock model counter and client statistics."""
    mock_llm.reset()
    reset_stats()


def prompt_call(prompt_value):
    """Convert LangChain prompt messages and call the LLM."""

    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    messages = [
        {
            "role": role_mapping[message.type],
            "content": message.content
        }
        for message in prompt_value.to_messages()
    ]

    return call_llm(messages)


def stats():
    """Return current language-model client statistics."""
    return STATS.copy()


# Standalone statistics compatibility
stats = STATS


# Backward-compatible statistics interface

class LegacyStats(dict):

    def snapshot(self):

        values = STATS.copy()

        values["retries"] = values[
            "recovered_rate_limits"
        ]

        return values

    def __getitem__(self, key):

        return self.snapshot()[key]

    def get(self, key, default=None):

        return self.snapshot().get(key, default)

    def copy(self):

        return self.snapshot()

    def __repr__(self):

        return repr(self.snapshot())

    def __contains__(self, key):

        return key in self.snapshot()

    def __call__(self):

        return self.snapshot()


stats = LegacyStats()
