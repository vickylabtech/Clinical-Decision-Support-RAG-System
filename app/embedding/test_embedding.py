from pathlib import Path

from app.ingestion.pdf_loader import PDFLoader
from app.ingestion.text_cleaner import TextCleaner
from app.ingestion.chunker import Chunker
from app.embedding.embedder import NomicEmbedder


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
    # 2. Clean PDF text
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
    # 4. Load embedding model
    # -------------------------

    print("\nLoading Nomic embedding model...")

    embedder = NomicEmbedder()

    print("Embedding model loaded.")

    # -------------------------
    # 5. Embed chunks
    # -------------------------

    print("\nCreating embeddings...")

    embeddings = []

    for index, chunk in enumerate(chunks, start=1):

        print(
            f"Embedding chunk "
            f"{index}/{len(chunks)}: {chunk.chunk_id}"
        )

        embedding = embedder.embed_document(
            chunk.text
        )

        embeddings.append(embedding)

    # -------------------------
    # 6. Check results
    # -------------------------

    print("\n" + "=" * 60)
    print("EMBEDDING SUMMARY")
    print("=" * 60)

    print("Total chunks:", len(chunks))
    print("Total embeddings:", len(embeddings))

    print(
        "First embedding dimensions:",
        len(embeddings[0])
    )

    print(
        "First embedding type:",
        type(embeddings[0])
    )

    print("\nFirst 10 values of first embedding:")

    print(embeddings[0][:10])