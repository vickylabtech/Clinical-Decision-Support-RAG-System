from pathlib import Path

from app.ingestion.pdf_loader import PDFLoader
from app.ingestion.text_cleaner import TextCleaner
from app.ingestion.chunker import Chunker
from app.embedding.embedder import NomicEmbedder
from app.vectorstore.qdrant_store import QdrantStore


if __name__ == "__main__":

    # -------------------------
    # 1. Load PDF
    # -------------------------

    print("Loading PDF...")

    loader = PDFLoader(
        Path("data/raw/dailymed")
    )

    pages = loader.load_pdf(2)

    print("PDF loaded.")

    # -------------------------
    # 2. Clean text
    # -------------------------

    print("\nCleaning PDF text...")

    cleaner = TextCleaner()

    cleaned_pages = cleaner.clean_pages(pages)

    print("Text cleaned.")

    # -------------------------
    # 3. Create chunks
    # -------------------------

    print("\nCreating chunks...")

    chunker = Chunker()

    sections = chunker.create_sections(
        cleaned_pages
    )

    chunks = chunker.create_chunks(
        sections,
        "Apixaban.pdf"
    )

    print("Total chunks:", len(chunks))

    # -------------------------
    # 4. Create embeddings
    # -------------------------

    print("\nLoading embedding model...")

    embedder = NomicEmbedder()

    print("Embedding model loaded.")

    texts = [
        chunk.text
        for chunk in chunks
    ]

    print("\nCreating embeddings...")

    embeddings = embedder.embed_documents(
        texts,
        batch_size=32
    )

    print("Embeddings created.")

    print("Embedding shape:", embeddings.shape)

    # -------------------------
    # 5. Connect to Qdrant
    # -------------------------

    print("\nConnecting to Qdrant...")

    store = QdrantStore()

    store.create_collection()

    print("Connected to Qdrant.")

    # -------------------------
    # 6. Store everything
    # -------------------------

    print("\nStoring chunks in Qdrant...")

    store.upsert_chunks(
        chunks,
        embeddings
    )

    print("\nIngestion completed.")

    # -------------------------
    # 7. Close Qdrant
    # -------------------------

    store.client.close()