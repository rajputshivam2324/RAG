import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("apikey"),
)

EMBEDDING_MODEL = "nvidia/llama-nemotron-embed-vl-1b-v2:free"


def get_embedding(text: str | None = None, image_url: str | None = None) -> list[float]:
    """Get embedding vector for text, an image, or both.
    
    Args:
        text: Text string to embed.
        image_url: URL of an image to embed.
        
    Returns:
        Embedding vector as a list of floats.
    """
    if text is None and image_url is None:
        raise ValueError("Provide at least one of `text` or `image_url`.")

    content = []
    if text:
        content.append({"type": "text", "text": text})
    if image_url:
        content.append({"type": "image_url", "image_url": {"url": image_url}})

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=[{"content": content}],
        encoding_format="float",
    )
    return response.data[0].embedding
