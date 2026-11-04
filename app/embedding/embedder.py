from sentence_transformers import SentenceTransformer


class NomicEmbedder:
    """
    Creates text embeddings using Nomic Embed Text v1.5.
    """

    def __init__(self, model_name: str = "nomic-ai/nomic-embed-text-v1.5"):
        """
        Load the embedding model.
        """
        self.model = SentenceTransformer(
            model_name,
            trust_remote_code=True
        )

    def embed_document(self, text: str):
        """
        Create an embedding for one document.
        """
        text = f"search_document: {text}"

        embedding = self.model.encode(
            text,
            normalize_embeddings=True
        )

        return embedding
    
    def embed_documents(
            self, 
            texts : list[str],
            batch_size : int = 32

    ):
        """
        Create embeddings for multiple documents.
        """
        prepared_texts = [f"search_document: {text}" for text in texts]

        embeddings = self.model.encode(
            prepared_texts,
            batch_size=batch_size,
            normalize_embeddings=True
        )

        return embeddings

    def embed_query(self, text: str):
        """
        Create an embedding for a search query.
        """

        text = f"search_query: {text}"

        embedding = self.model.encode(
            text,
            normalize_embeddings=True
        )

        return embedding

if __name__ == "__main__":

    print("Loading Nomic embedding model...")

    embedder = NomicEmbedder()

    print("Model loaded.")

    text = """
    Apixaban is indicated for the reduction of risk
    of stroke and systemic embolism.
    """

    print("\nCreating embedding...")

    embedding = embedder.embed_document(text)

    print("\nEmbedding created.")

    print("Embedding type:", type(embedding))
    print("Embedding dimensions:", len(embedding))

    print("\nFirst 10 values:")
    print(embedding[:10])