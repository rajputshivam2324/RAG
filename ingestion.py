"""
Ingestion layer: Extract text from PDF → chunk with recursive splitter → embed → store in ChromaDB.
"""

import fitz
from text_splitter import RecursiveTextSplitter
from config import get_embedding

# --- 1. Extract text from PDF ---
doc = fitz.open("Rabitq.pdf")
print(f"PDF metadata: {doc.metadata}")
print(f"Pages: {len(doc)}")

text = ""
for page in doc:
    text += page.get_text()

print(f"Total extracted text length: {len(text)} chars")

# --- 2. Chunk text with recursive splitter ---
splitter = RecursiveTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_text(text)

print(f"Total chunks: {len(chunks)}")
for i, chunk in enumerate(chunks[:3]):
    print(f"  Chunk {i + 1}: {len(chunk)} chars")

# --- 3. Embed and store (uncomment when ready) ---
# import chromadb
#
# chroma_client = chromadb.Client()
# collection = chroma_client.get_or_create_collection("rabitq")
#
# for i, chunk in enumerate(chunks):
#     embedding = get_embedding(text=chunk)
#     collection.add(
#         ids=[f"chunk_{i}"],
#         embeddings=[embedding],
#         documents=[chunk],
#         metadatas=[{"source": "Rabitq.pdf", "chunk_index": i}],
#     )
#
# print(f"Stored {len(chunks)} chunks in ChromaDB")
