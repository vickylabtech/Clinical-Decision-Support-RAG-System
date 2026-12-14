
from pathlib import Path
import gc

from app.ingestion.xml_loader import SPLXMLLoader
from app.ingestion.spl_parser import SPLParser
from app.ingestion.chunker import Chunker
from app.embedding.embedder import NomicEmbedder
from app.vectorstore.qdrant_store import QdrantStore
from app.retrieval.query_pipeline import QueryPipeline


# --------------------------------------------------
# 1. Locate Warfarin XML
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

possible_folders = [
    PROJECT_ROOT / "dailymed_xml",
    PROJECT_ROOT / "data" / "dailymed_xml",
    PROJECT_ROOT / "data" / "raw" / "dailymed_xml",
]

xml_folder = None

for folder in possible_folders:
    if folder.is_dir() and any(
        path.name.lower() == "warfarin.xml"
        for path in folder.rglob("*.xml")
    ):
        xml_folder = folder
        break

if xml_folder is None:
    raise FileNotFoundError(
        "Could not locate warfarin.xml. "
        "Check its folder location in the script."
    )


# --------------------------------------------------
# 2. Load XML
# --------------------------------------------------

print("\n========== XML LOADING ==========")

loader = SPLXMLLoader(xml_folder)

xml_files = loader.get_xml_files()

warfarin_file = next(
    path for path in xml_files
    if path.name.lower() == "warfarin.xml"
)

root = loader.load_xml(warfarin_file)

print("XML loaded successfully.")
print("File:", warfarin_file.name)


# --------------------------------------------------
# 3. Parse SPL sections
# --------------------------------------------------

print("\n========== SPL PARSING ==========")

parser = SPLParser()

sections = parser.parse(root)

if not sections:
    raise ValueError("No SPL sections extracted.")

set_id = sections[0].metadata.get("set_id")

if not set_id:
    raise ValueError("SPL SET ID is missing.")

narrative_sections = [
    section for section in sections
    if section.text.strip()
]

excerpt_sections = [
    section for section in sections
    if section.excerpt_text.strip()
]

print("Drug SET ID:", set_id)
print("Total sections:", len(sections))
print("Narrative sections:", len(narrative_sections))
print("Excerpt sections:", len(excerpt_sections))


# --------------------------------------------------
# 4. Create chunks
# --------------------------------------------------

print("\n========== CHUNKING ==========")

chunker = Chunker()

chunks = chunker.create_chunks(sections)

if not chunks:
    raise ValueError("No chunks were created.")

chunk_ids = {
    chunk.chunk_id for chunk in chunks
}

if len(chunk_ids) != len(chunks):
    raise ValueError("Duplicate chunk IDs detected.")

print("Total chunks:", len(chunks))
print("Unique chunk IDs:", len(chunk_ids))

print("\nSample chunk:")
print("Title:", chunks[0].metadata["section_title"])
print("Text:", chunks[0].text[:300])


# --------------------------------------------------
# 5. Generate embeddings
# --------------------------------------------------

print("\n========== EMBEDDING ==========")

embedder = NomicEmbedder()
store = None

try:

    print(
        "Embedding dimension:",
        embedder.embedding_dimension
    )

    texts = [
        chunk.text for chunk in chunks
    ]

    embeddings = embedder.embed_documents(
        texts,
        batch_size=32
    )

    print("Embedding shape:", embeddings.shape)

    if len(embeddings) != len(chunks):
        raise ValueError(
            "Chunk and embedding counts do not match."
        )

    # --------------------------------------------------
    # 6. Store in Qdrant
    # --------------------------------------------------

    print("\n========== QDRANT STORAGE ==========")

    store = QdrantStore(
        embedding_dimension=embedder.embedding_dimension
    )

    store.create_collection()

    before_count = store.client.count(
        collection_name=store.collection_name,
        exact=True
    ).count

    store.upsert_chunks(
        chunks,
        embeddings
    )

    after_count = store.client.count(
        collection_name=store.collection_name,
        exact=True
    ).count

    print("Existing points before:", before_count)
    print("Total points after:", after_count)
    print("Point count difference:", after_count - before_count)

    print("\nWarfarin ingestion completed.")

finally:

    if store is not None:
        store.close()

    del embedder
    gc.collect()


# --------------------------------------------------
# 7. Test complete query pipeline
# --------------------------------------------------

print("\n========== QUERY PIPELINE ==========")

pipeline = QueryPipeline()

try:

    query = (
        "What are the contraindications "
        "of warfarin sodium?"
    )

    print("\nQuestion:", query)

    result = pipeline.answer(
        query=query,
        top_k=5
    )

    print("\n========== GENERATED ANSWER ==========")

    print(result["answer"])

    print("\n========== CITATION VALIDATION ==========")

    print(result["citation_validation"])

    print("\n========== RETRIEVED SOURCES ==========")

    warfarin_sources = []

    for source in result["sources"]:

        print("\nSource:", source["source_id"])
        print("Document:", source["document_title"])
        print("SET ID:", source["set_id"])
        print("Section:", source["section_title"])
        print("Reranker score:", source["reranker_score"])
        print("Chunk ID:", source["chunk_id"])

        if source["set_id"] == set_id:
            warfarin_sources.append(source)

    print(
        "\nWarfarin sources retrieved:",
        len(warfarin_sources)
    )

    if not warfarin_sources:
        print(
            "WARNING: No Warfarin sources appeared "
            "in the retrieved results."
        )


    print("\n========== INTEGRATION TEST FINISHED ==========")

finally:

    pipeline.close()
