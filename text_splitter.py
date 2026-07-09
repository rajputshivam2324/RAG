"""
Recursive Text Splitter — custom implementation (no LangChain dependency).

Algorithm:
    1. Try splitting text using the highest-priority separator (e.g. "\n\n").
    2. Merge the resulting pieces into chunks that fit within `chunk_size`.
    3. For any piece that still exceeds `chunk_size`, recurse with the next
       separator in the hierarchy.
    4. Apply `chunk_overlap` characters from the tail of the previous chunk
       to the head of the next chunk to preserve cross-boundary context.
"""

from __future__ import annotations


DEFAULT_SEPARATORS: list[str] = ["\n\n", "\n", " ", ""]


class RecursiveTextSplitter:
    """Split text recursively by trying separators from most to least meaningful."""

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
        Merge small splits into chunks ≤ chunk_size, applying overlap.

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


# ----------------------------------------------------------------------
# Quick demo / test
# ----------------------------------------------------------------------

if __name__ == "__main__":
    sample = (
        "Heading One\n\n"
        "This is the first paragraph with some content that explains the topic. "
        "It has multiple sentences to demonstrate splitting behavior.\n\n"
        "Heading Two\n\n"
        "Second paragraph here. It also contains several sentences. "
        "The splitter should keep paragraphs together when possible.\n\n"
        "Heading Three\n\n"
        "A very short paragraph.\n\n"
        "Heading Four\n\n"
        "Final paragraph with concluding remarks about the recursive text "
        "splitting algorithm and how it preserves semantic boundaries."
    )

    splitter = RecursiveTextSplitter(chunk_size=200, chunk_overlap=40)
    chunks = splitter.split_text(sample)

    print(f"Total chunks: {len(chunks)}\n")
    for i, chunk in enumerate(chunks):
        print(f"--- Chunk {i + 1} ({len(chunk)} chars) ---")
        print(chunk)
        print()
