"""
Generation stage: Send the augmented prompt to the LLM and return its answer.

Pipeline position: Phase 2, final step - runs after Augmenter.build_prompt()
produces the combined query+context prompt. This is where the RAG pipeline
actually produces the answer the user sees.

    prompt (from Augmenter) -> Generator.generate() -> answer string
"""

from __future__ import annotations

from config import get_completion

DEFAULT_SYSTEM_PROMPT = (
    """You are a precise question-answering assistant. Answer only what is asked,
using exclusively the information in the provided context. Be thorough —
include every relevant detail the context contains — but stay focused on
the question. Do not speculate or add information beyond what the context supports."""
)


class Generator:
    """Wraps the LLM call that turns a prompt into a final answer."""

    def __init__(self, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> None:
        self.system_prompt = system_prompt

    def generate(self, prompt: str) -> str:
        """Send the prompt to the generation LLM and return the answer text."""
        return get_completion(prompt, system_prompt=self.system_prompt)
