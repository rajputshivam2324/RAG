"""
Ingestion stage: Extract text from a document -> chunk it -> embed and
store the chunks in the vector DB (via Retreiver).

Pipeline position: this file is Phase 1 (offline, run once per document,
before any user asks a question). It has no knowledge of queries.

    PDF -> extract_text -> chunk_text -> store_chunks (embeds + writes to Chroma)
"""

from __future__ import annotations

import fitz

from retreiver import Retreiver

DEFAULT_SEPARATORS: list[str] = ["\n\n", "\n", " ", ""]


class RecursiveTextSplitter:
    """Split text recursively by trying separators from most to least meaningful.

    Algorithm:
        1. Try splitting text using the highest-priority separator (e.g. "\n\n").
        2. Merge the resulting pieces into chunks that fit within `chunk_size`.
        3. For any piece that still exceeds `chunk_size`, recurse with the next
           separator in the hierarchy.
        4. Apply `chunk_overlap` characters from the tail of the previous chunk
           to the head of the next chunk to preserve cross-boundary context.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: list[str] | None = None,
        strip_whitespace: bool = True,
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or DEFAULT_SEPARATORS
        self.strip_whitespace = strip_whitespace

    def split_text(self, text: str) -> list[str]:
        """Split a single text string into chunks."""
        return self._split(text, self.separators)

    def split_documents(self, texts: list[str]) -> list[str]:
        """Split multiple texts and return a flat list of chunks."""
        chunks: list[str] = []
        for text in texts:
            chunks.extend(self.split_text(text))
        return chunks

    def _split(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split text using the separator hierarchy."""
        final_chunks: list[str] = []

        # Step 1: Find the appropriate separator
        separator = ""  # fallback: split every character
        remaining_separators: list[str] = []

        for i, sep in enumerate(separators):
            if sep == "":
                separator = sep
                remaining_separators = []
                break
            if sep in text:
                separator = sep
                remaining_separators = separators[i + 1 :]
                break

        # --- Step 2: Split the text ---
        splits = self._split_text_by_separator(text, separator)

        # --- Step 3: Merge small splits, recurse on oversized ones ---
        good_splits: list[str] = []  # accumulator for merge

        for piece in splits:
            if len(piece) < self.chunk_size:
                good_splits.append(piece)
            else:
                # First, flush any accumulated small splits
                if good_splits:
                    final_chunks.extend(self._merge_splits(good_splits, separator))
                    good_splits = []

                # Recurse with next-level separators if available
                if remaining_separators:
                    final_chunks.extend(self._split(piece, remaining_separators))
                else:
                    # No more separators — hard-cut by chunk_size
                    final_chunks.extend(self._hard_split(piece))

        # Flush remaining small splits
        if good_splits:
            final_chunks.extend(self._merge_splits(good_splits, separator))

        return final_chunks

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _split_text_by_separator(self, text: str, separator: str) -> list[str]:
        """Split text by separator, filtering out empty strings."""
        if separator == "":
            return list(text)  # character-level split
        parts = text.split(separator)
        return [p for p in parts if p != ""]

    def _merge_splits(self, splits: list[str], separator: str) -> list[str]:
        """
        Merge small splits into chunks <= chunk_size, applying overlap.

        Walks through `splits`, accumulating into a current chunk.
        When adding the next split would exceed chunk_size, the current
        chunk is finalized and a new one starts — with overlap pulled
        from the tail of the previous chunk.
        """
        chunks: list[str] = []
        current_parts: list[str] = []
        current_len: int = 0

        for split in splits:
            split_len = len(split)
            # +len(separator) accounts for the join character between parts
            projected_len = current_len + split_len + (len(separator) if current_parts else 0)

            if projected_len > self.chunk_size and current_parts:
                # Finalize current chunk
                chunk = separator.join(current_parts)
                if self.strip_whitespace:
                    chunk = chunk.strip()
                if chunk:
                    chunks.append(chunk)

                # Start new chunk with overlap from previous parts
                current_parts, current_len = self._get_overlap_parts(
                    current_parts, separator
                )

            current_parts.append(split)
            current_len = len(separator.join(current_parts))

        # Final chunk
        if current_parts:
            chunk = separator.join(current_parts)
            if self.strip_whitespace:
                chunk = chunk.strip()
            if chunk:
                chunks.append(chunk)

        return chunks

    def _get_overlap_parts(
        self, parts: list[str], separator: str
    ) -> tuple[list[str], int]:
        """
        Return the trailing parts from the previous chunk that fit
        within chunk_overlap, for use as the start of the next chunk.
        """
        overlap_parts: list[str] = []
        overlap_len = 0

        for part in reversed(parts):
            added_len = len(part) + (len(separator) if overlap_parts else 0)
            if overlap_len + added_len > self.chunk_overlap:
                break
            overlap_parts.insert(0, part)
            overlap_len += added_len

        return overlap_parts, overlap_len

    def _hard_split(self, text: str) -> list[str]:
        """Last-resort character-level chunking with overlap."""
        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            if self.strip_whitespace:
                chunk = chunk.strip()
            if chunk:
                chunks.append(chunk)
            start += self.chunk_size - self.chunk_overlap
        return chunks


class Ingestor:
    """Orchestrates the ingestion pipeline: extract -> chunk -> store.

    Composition, not inheritance: an Ingestor *has* a splitter and *has*
    a retriever — it delegates to them rather than reimplementing their
    logic. This is what lets `RecursiveTextSplitter` and `Retreiver` stay
    independently testable while `Ingestor` just wires them together.
    """

    def __init__(self, splitter: RecursiveTextSplitter, retriever: Retreiver) -> None:
        self.splitter = splitter
        self.retriever = retriever

    def extract_text(self, file_path: str) -> str:
        """Extract raw text from a PDF file."""
        doc = fitz.open(file_path)
        print(f"PDF metadata: {doc.metadata}")
        print(f"Pages: {len(doc)}")

        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()

        print(f"Total extracted text length: {len(text)} chars")
        return text

    def chunk_text(self, text: str) -> list[str]:
        """Split extracted text into overlapping chunks."""
        chunks = self.splitter.split_text(text)
        print(f"Total chunks: {len(chunks)}")
        return chunks

    def store_chunks(self, chunks: list[str], source: str) -> None:
        """Embed and store chunks in the vector DB, tagged with their source."""
        if not chunks:
            print("No chunks to store — skipping.")
            return

        metadatas = [{"source": source, "chunk_index": i} for i in range(len(chunks))]
        # ids are namespaced by source so re-ingesting a different file
        # doesn't collide with chunk ids from a previously ingested file.
        ids = [f"{source}::chunk_{i}" for i in range(len(chunks))]

        self.retriever.add_chunks(chunks, ids=ids, metadatas=metadatas)
        print(f"Stored {len(chunks)} chunks in ChromaDB (source={source})")

    def ingest(self, file_path: str) -> None:
        """Run the full ingestion pipeline for a single file."""
        text = self.extract_text(file_path)
        if not text.strip():
            print(f"Warning: no extractable text found in {file_path} (scanned PDF?)")
            return

        chunks = self.chunk_text(text)
        self.store_chunks(chunks, source=file_path)


if __name__ == "__main__":
    splitter = RecursiveTextSplitter(chunk_size=1000, chunk_overlap=200)
    retriever = Retreiver(collection_name="documents")
    ingestor = Ingestor(splitter, retriever)
    ingestor.ingest("Rabitq.pdf")
