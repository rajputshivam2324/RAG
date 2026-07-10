"""
Query-time entry point: wires Retreiver -> Augmenter -> Generator together.

Pipeline position: Phase 2 (runs after ingestion.py has already populated
the vector DB). This is the script you run to actually ask a question.

    user query -> Retreiver.semantic_search -> Augmenter.build_prompt
               -> Generator.generate -> answer
"""

from retreiver import Retreiver
from augmentation import Augmenter
from generation import Generator


def answer_query(query: str, top_k: int = 3) -> str:
    retriever = Retreiver(collection_name="documents")
    augmenter = Augmenter()
    generator = Generator()

    chunks = retriever.semantic_search(query, top_k=top_k)
    print(f"Retrieved {len(chunks)} chunks for query: {query!r}")

    prompt = augmenter.build_prompt(query, chunks)
    answer = generator.generate(prompt)
    return answer


if __name__ == "__main__":
    query = "What is RaBitQ and what problem does it solve?"
    print(answer_query(query))
