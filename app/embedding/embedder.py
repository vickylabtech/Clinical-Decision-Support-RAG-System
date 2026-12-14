
import numpy as np
from sentence_transformers import SentenceTransformer


class NomicEmbedder:
    """
    Creates text embeddings using Nomic Embed Text v1.5.
    """

    def __init__(
        self,
        model_name: str = "nomic-ai/nomic-embed-text-v1.5"
    ):
        """
        Load the embedding model and identify its vector dimension.
        """

        self.model = SentenceTransformer(
            model_name,
            trust_remote_code=True
        )

        # Automatically retrieve the model's embedding dimension.
        self.embedding_dimension = (
            self.model.get_sentence_embedding_dimension()
        )

        if self.embedding_dimension is None:
            raise RuntimeError(
                "Could not determine the model's embedding dimension."
            )

    def embed_document(self, text: str) -> np.ndarray:
        """
        Create an embedding for one document.
        """

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Document text cannot be empty.")

        text = f"search_document: {text}"

        embedding = self.model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        return embedding

    def embed_documents(
        self,
        texts: list[str],
        batch_size: int = 32
    ) -> np.ndarray:
        """
        Create embeddings for multiple documents in batches.
        """

        if batch_size <= 0:
            raise ValueError(
                "batch_size must be greater than zero."
            )

        if not texts:
            raise ValueError(
                "At least one document is required."
            )

        if any(
            not isinstance(text, str) or not text.strip()
            for text in texts
        ):
            raise ValueError(
                "Document texts cannot contain empty values."
            )

        prepared_texts = [
            f"search_document: {text}"
            for text in texts
        ]

        embeddings = self.model.encode(
            prepared_texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        return embeddings

    def embed_query(self, text: str) -> np.ndarray:
        """
        Create an embedding for a search query.
        """

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Query text cannot be empty.")

        text = f"search_query: {text}"

        embedding = self.model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        return embedding


# ---------------------------------
# Test Nomic Embeddings
# ---------------------------------

if __name__ == "__main__":

    print("Loading Nomic embedding model...")

    embedder = NomicEmbedder()

    print("Model loaded.")

    # 1. Check model dimension.
    print("\nModel embedding dimension:")
    print(embedder.embedding_dimension)

    # 2. Test single document embedding.
    text = """
    Apixaban is indicated for the reduction of risk
    of stroke and systemic embolism.
    """

    print("\nCreating single document embedding...")

    embedding = embedder.embed_document(text)

    print("Embedding type:", type(embedding))
    print("Embedding shape:", embedding.shape)

    # 3. Test batch document embeddings.
    texts = [
        "Metformin is used to treat type 2 diabetes.",
        "Metformin is contraindicated in severe renal impairment."
    ]

    print("\nCreating batch embeddings...")

    embeddings = embedder.embed_documents(
        texts,
        batch_size=32
    )

    print("Batch embedding type:", type(embeddings))
    print("Batch embedding shape:", embeddings.shape)

    # 4. Test query embedding.
    query = "What are the contraindications of Metformin?"

    print("\nCreating query embedding...")

    query_embedding = embedder.embed_query(query)

    print("Query embedding shape:", query_embedding.shape)

    # 5. Validate dimensions and output shapes.
    assert embedding.shape == (
        embedder.embedding_dimension,
    )

    assert embeddings.shape == (
        len(texts),
        embedder.embedding_dimension
    )

    assert query_embedding.shape == (
        embedder.embedding_dimension,
    )

    print("\nEmbedding validation passed.")
