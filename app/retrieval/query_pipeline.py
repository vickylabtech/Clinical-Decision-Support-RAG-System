from app.embedding.embedder import NomicEmbedder
from app.vectorstore.qdrant_store import QdrantStore


class QueryPipeline:
    """
    Handles query embedding and retrieval from Qdrant.
    """

    def __init__(self):
        """
        Initialize the embedding model and Qdrant store.
        """

        self.embedder = NomicEmbedder()

        self.store = QdrantStore()

    def retrieve(self, query: str, top_k: int = 5):
        """
        Convert the user query into an embedding
        and retrieve the most relevant chunks.
        """

        # 1. Convert query into a vector
        query_embedding = self.embedder.embed_query(
            query
        )

        # 2. Search Qdrant
        results = self.store.search(
            query_embedding,
            top_k=top_k
        )

        return results


if __name__ == "__main__":

    print("Loading query pipeline...")

    pipeline = QueryPipeline()

    print("Query pipeline loaded.")

    query = "What are the common adverse reactions associated with apixaban? If the information is not available in the document, say it is not available in the document."

    print("\nQuery:")
    print(query)

    print("\nSearching Qdrant...")

    results = pipeline.retrieve(
        query,
        top_k=5
    )

    print("\nTop results:")
    print("=" * 80)

    for rank, result in enumerate(results, start=1):

        print(f"\nResult {rank}")

        print("-" * 80)

        print("Score:", result.score)

        print("Chunk ID:", result.payload["chunk_id"])

        print(
            "Section:",
            result.payload["section_title"]
        )

        print(
            "Pages:",
            result.payload["start_page"],
            "-",
            result.payload["end_page"]
        )

        print("\nText:")

        print(result.payload["text"])

        print("=" * 80)

    pipeline.store.client.close()