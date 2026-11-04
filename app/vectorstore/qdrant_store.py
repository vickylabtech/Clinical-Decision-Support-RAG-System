from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import uuid


class QdrantStore:
    """
    Handles storage and retrieval of chunk embeddings in Qdrant.
    """

    def __init__(
        self,
        storage_path: str = "data/qdrant",
        collection_name: str = "clinical_documents"
    ):
        """
        Create a local Qdrant client.
        """

        self.client = QdrantClient(
            path=storage_path
        )

        self.collection_name = collection_name

    def create_collection(self):
        """
        Create the Qdrant collection for 768-dimensional vectors.
        """

        collections = self.client.get_collections()

        existing_collections = [
            collection.name
            for collection in collections.collections
        ]

        if self.collection_name not in existing_collections:

            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=768,
                    distance=Distance.COSINE
                )
            )

            print(
                f"Collection created: {self.collection_name}"
            )

        else:

            print(
                f"Collection already exists: "
                f"{self.collection_name}"
            )

    def upsert_chunks(self, chunks, embeddings):
        """
        Store chunk embeddings, text, and metadata in Qdrant.
        """

        points = []

        for chunk, embedding in zip(chunks, embeddings):

            point_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{chunk.metadata['document_name']}:{chunk.chunk_id}"
                )
            )

            payload = {
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                **chunk.metadata
            }

            point = PointStruct(
                id=point_id,
                vector=embedding.tolist(),
                payload=payload
            )

            points.append(point)

        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )

        print(
            f"Stored {len(points)} chunks in Qdrant."
        )

    def search(self, query_embedding, top_k: int = 5):
        """
        Search Qdrant for the most similar chunks.
        """

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding.tolist(),
            limit=top_k,
            with_payload=True
        )

        return results.points
    


if __name__ == "__main__":

    print("Starting Qdrant...")

    store = QdrantStore()

    print("Creating collection...")

    store.create_collection()

    print("Qdrant test completed.")

    store.client.close()