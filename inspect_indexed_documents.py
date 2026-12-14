from qdrant_client import QdrantClient


client = QdrantClient(path="data/qdrant")

try:
    offset = None
    documents = {}

    while True:
        points, next_offset = client.scroll(
            collection_name="clinical_spl_documents",
            limit=256,
            offset=offset,
            with_payload=[
                "document_title",
                "document_name",
                "set_id",
                "version_number",
                "effective_date",
            ],
            with_vectors=False,
        )

        for point in points:
            payload = point.payload or {}

            key = (
                payload.get("document_title"),
                payload.get("document_name"),
                payload.get("set_id"),
                payload.get("version_number"),
            )

            documents[key] = documents.get(key, 0) + 1

        if next_offset is None:
            break

        offset = next_offset

    print("\nINDEXED DOCUMENTS\n")

    for metadata, count in documents.items():
        title, name, set_id, version = metadata

        print(f"Document title : {title}")
        print(f"Document name  : {name}")
        print(f"SET ID         : {set_id}")
        print(f"Version        : {version}")
        print(f"Chunks         : {count}")
        print("-" * 60)

finally:
    client.close()