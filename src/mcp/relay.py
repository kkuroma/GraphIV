"""
The public server's model, which replays the caller's answers and collects every prompt it lacks

A tool body runs once to gather its prompts, and again once the caller's model has answered them
"""

from __future__ import annotations

import json
from typing import Any

from src.core.llm import stamp

# the first line of a reply carrying prompts instead of a result
PROMPTS = "GRAPHIV_PROMPTS"


class Relay:
    """
    A model with no endpoint: it replays the caller's answers and notes each prompt left open
    """

    def __init__(self, answers: dict[str, str]) -> None:
        """
        Holds the answers one call carried

        Args:
            answers: Reply by prompt id.
        """
        self.answers = answers
        self.asked: dict[str, dict[str, Any]] = {}

    def ask(self, prompt: str, max_tokens: int = 512) -> str:
        """
        The caller's answer to a prompt, or empty when it has none yet

        Args:
            prompt: The user message.
            max_tokens: The completion budget.

        Returns:
            The answer, or empty.
        """
        k = stamp(prompt, max_tokens)
        if k in self.answers:
            return self.answers[k]
        self.asked[k] = {"key": k, "prompt": prompt, "max_tokens": max_tokens}
        return ""


def request(asked: dict[str, dict[str, Any]]) -> str:
    """
    The reply asking the caller to answer prompts and repeat the call with the answers

    Args:
        asked: The prompts left open, by id.

    Returns:
        The reply.
    """
    body = json.dumps({"prompts": list(asked.values())})
    return f"{PROMPTS}\n{body}"


def prompts_in(reply: str) -> list[dict[str, Any]] | None:
    """
    The prompts a reply asks for, or None when the reply is a result

    Args:
        reply: The tool reply.

    Returns:
        The prompts, or None.
    """
    if not reply.startswith(PROMPTS):
        return None
    return list(json.loads(reply[len(PROMPTS) :])["prompts"])


def answers_in(meta: Any) -> dict[str, str]:
    """
    The answers a call carried in its request metadata

    Args:
        meta: The request's _meta, or None.

    Returns:
        Reply by prompt id, empty when the call carried none.
    """
    given = meta.model_dump().get("answers") if meta is not None else None
    if not isinstance(given, dict):
        return {}
    return {str(k): str(v) for k, v in given.items()}
