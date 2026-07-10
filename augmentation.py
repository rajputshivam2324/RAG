"""
Augmentation stage: Combine user query with retrieved chunks into a
single prompt for the generation model.

Pipeline position: Phase 2, step 2 - runs after Retreiver.semantic_search()
returns relevant chunks, and before Generator sends anything to the LLM.

    query + chunks (from Retreiver) -> build_prompt -> prompt string -> Generator
"""

from __future__ import annotations


DEFAULT_TEMPLATE = """Answer the question using only the context below. \
If the answer is not contained in the context, say you don't know.

Context:
{context}

Question:
{query}

Answer:"""


class Augmenter:
    """Builds an LLM-ready prompt from a query and its retrieved chunks"""

    def __init__(self, template: str = DEFAULT_TEMPLATE) -> None:
        self.template = template

    def build_prompt(self, query: str, chunks: list[str]) -> str:
        """Combine retrieved chunks and the user query into one prompt string."""
        context = "\n\n---\n\n".join(chunks) if chunks else "(no relevant context found)"
        return self.template.format(context=context, query=query)
