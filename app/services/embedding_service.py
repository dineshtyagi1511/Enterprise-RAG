from __future__ import annotations

from openai import OpenAI

from app.config import settings

openai_client = OpenAI(api_key=settings.openai_api_key)


def embed_texts(
    texts: list[str],
    model: str | None = None,
) -> list[list[float]]:
    """
    Generate embeddings using OpenAI.

    Embeddings are NOT cached in Redis.
    Qdrant is the single source of truth for vector storage.
    """

    if not texts:
        return []

    if model is None:
        model = settings.embedding_model

    response = openai_client.embeddings.create(
        input=texts,
        model=model,
    )

    return [item.embedding for item in response.data]