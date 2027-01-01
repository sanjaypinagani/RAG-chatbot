"""Gemini embedding adapter; no network request is made during construction."""
from src.ingest.library import _validate_vector


class GeminiEmbedder:
    """Embedding 1 uses separate retrieval task types for passages and queries."""

    def __init__(self, api_key, *, client=None, dimensions=768, batch_size=20):
        if not api_key and client is None:
            raise ValueError("GEMINI_API_KEY is required")
        if not 1 <= batch_size <= 20 or dimensions not in (768, 1536, 3072):
            raise ValueError("Invalid Gemini batch size or embedding dimensions")
        self.model = "gemini-embedding-001"
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.model_id = f"google/{self.model}:{dimensions}:retrieval-v1"
        if client is None:
            from google import genai
            client = genai.Client(api_key=api_key)
        self.client = client

    def _embed(self, texts, task):
        if not all(isinstance(text, str) and text.strip() for text in texts):
            raise ValueError("Embedding inputs must be nonempty strings")
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            result = self.client.models.embed_content(
                model=self.model, contents=batch,
                config={"task_type": task, "output_dimensionality": self.dimensions})
            embeddings = result.embeddings or []
            if len(embeddings) != len(batch):
                raise ValueError("Gemini returned an unexpected number of embeddings")
            for embedding in embeddings:
                vector = _validate_vector(embedding.values)
                if len(vector) != self.dimensions:
                    raise ValueError("Gemini returned an unexpected embedding dimension")
                vectors.append(vector)
        return vectors

    def embed_documents(self, texts):
        return self._embed(list(texts), "RETRIEVAL_DOCUMENT")

    def embed_query(self, text):
        return self._embed([text], "RETRIEVAL_QUERY")[0]
