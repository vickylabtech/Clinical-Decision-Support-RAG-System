import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)


class QdrantStore:
    """Handles storage and retrieval of chunk embeddings in Qdrant."""

    def __init__(
        self,
        embedding_dimension: int,
        storage_path: str = "data/qdrant",
        collection_name: str = "clinical_spl_documents",
    ):
        if embedding_dimension <= 0:
            raise ValueError("Embedding dimension must be greater than zero.")

        self.client = QdrantClient(path=storage_path)
        self.collection_name = collection_name
        self.embedding_dimension = embedding_dimension

    def create_collection(self):
        """Create a collection or verify an existing collection."""

        collections = self.client.get_collections()
        existing_collections = [
            collection.name for collection in collections.collections
        ]

        if self.collection_name not in existing_collections:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.embedding_dimension,
                    distance=Distance.COSINE,
                ),
            )
            print(f"Collection created: {self.collection_name}")
            return

        collection_info = self.client.get_collection(
            collection_name=self.collection_name
        )
        existing_dimension = collection_info.config.params.vectors.size

        if existing_dimension != self.embedding_dimension:
            raise ValueError(
                "Collection dimension mismatch. "
                f"Existing: {existing_dimension}, "
                f"Model: {self.embedding_dimension}."
            )

        print(f"Collection already exists: {self.collection_name}")

    def upsert_chunks(self, chunks, embeddings, batch_size: int = 128):
        """Store chunk embeddings, text, and metadata in Qdrant."""

        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")

        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatch: {len(chunks)} chunks but {len(embeddings)} embeddings."
            )

        if not chunks:
            print("No chunks to store.")
            return

        points = []
        for chunk, embedding in zip(chunks, embeddings):
            document_name = chunk.metadata.get("document_name")
            if not document_name:
                raise ValueError("Chunk metadata is missing document_name.")

            embedding_vector = (
                embedding.tolist()
                if hasattr(embedding, "tolist")
                else list(embedding)
            )

            if len(embedding_vector) != self.embedding_dimension:
                raise ValueError(
                    f"Invalid embedding dimension for chunk {chunk.chunk_id}. "
                    f"Expected {self.embedding_dimension}, "
                    f"received {len(embedding_vector)}."
                )

            point_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{document_name}:{chunk.chunk_id}",
                )
            )

            payload = {
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                **chunk.metadata,
            }

            points.append(
                PointStruct(
                    id=point_id,
                    vector=embedding_vector,
                    payload=payload,
                )
            )

        total_points = len(points)
        for start in range(0, total_points, batch_size):
            batch = points[start : start + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch,
                wait=True,
            )
            print(
                f"Uploaded {len(batch)} points. Progress: "
                f"{min(start + batch_size, total_points)}/{total_points}"
            )

        print(f"Successfully stored {total_points} chunks in Qdrant.")

    @staticmethod
    def _build_document_filter(
        document_filters: list[dict[str, str]] | None,
    ) -> Filter | None:
        """Build an OR filter of exact SET ID/version pairs.

        Each pair is an AND condition (SET ID AND version). Multiple pairs are
        ORed so one ingredient can retrieve from multiple matching labels.
        """

        if document_filters is None:
            return None

        if not isinstance(document_filters, list) or not document_filters:
            raise ValueError(
                "document_filters must be a non-empty list when supplied."
            )

        document_conditions = []
        seen_pairs: set[tuple[str, str]] = set()

        for item in document_filters:
            if not isinstance(item, dict):
                raise ValueError("Each document filter must be a dictionary.")

            set_id = item.get("set_id")
            version_number = item.get("version_number")

            if not isinstance(set_id, str) or not set_id.strip():
                raise ValueError("Each document filter requires a non-empty set_id.")
            if version_number is None or not str(version_number).strip():
                raise ValueError(
                    "Each document filter requires a non-empty version_number."
                )

            pair = (set_id.strip(), str(version_number).strip())
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)

            document_conditions.append(
                Filter(
                    must=[
                        FieldCondition(
                            key="set_id",
                            match=MatchValue(value=pair[0]),
                        ),
                        FieldCondition(
                            key="version_number",
                            match=MatchValue(value=pair[1]),
                        ),
                    ]
                )
            )

        if not document_conditions:
            raise ValueError("No valid document filters were supplied.")

        return Filter(should=document_conditions)

    def search(
        self,
        query_embedding,
        top_k: int = 5,
        document_filters: list[dict[str, str]] | None = None,
    ):
        """Search Qdrant, optionally restricting results to document versions."""

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_vector = (
            query_embedding.tolist()
            if hasattr(query_embedding, "tolist")
            else list(query_embedding)
        )

        if len(query_vector) != self.embedding_dimension:
            raise ValueError(
                "Query embedding dimension mismatch. "
                f"Expected {self.embedding_dimension}, "
                f"received {len(query_vector)}."
            )

        query_filter = self._build_document_filter(document_filters)
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

        return results.points

    def close(self):
        """Close the Qdrant client."""
        self.client.close()
