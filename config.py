import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("apikey"),
    timeout=30.0,
    max_retries=2,
)

EMBEDDING_MODEL = "nvidia/llama-nemotron-embed-vl-1b-v2:free"
GENERATION_MODEL = "tencent/hy3:free"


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


def get_completion(prompt: str, system_prompt: str | None = None) -> str:
    """Send a prompt to the generation LLM and return its text response.

    Args:
        prompt: The user-facing prompt (e.g. augmented query + context).
        system_prompt: Optional system instruction to steer the model.

    Returns:
        The model's generated answer as a string.
    """
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model=GENERATION_MODEL,
        messages=messages,
    )
    return response.choices[0].message.content
