"""Ingest every DailyMed SPL XML file in the configured folder.

This script is drug-independent: it does not contain specific drug names,
filenames, SET IDs, or a fixed test question.

Run from the project root:
    python run_drug_ingestion.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.embedding.embedder import NomicEmbedder
from app.ingestion.chunker import Chunker
from app.ingestion.spl_parser import SPLParser
from app.ingestion.xml_loader import SPLXMLLoader
from app.vectorstore.qdrant_store import QdrantStore


PROJECT_ROOT = Path(__file__).resolve().parent
XML_FOLDER = PROJECT_ROOT / "data" / "raw" / "dailymed_xml"
CATALOG_PATH = PROJECT_ROOT / "data" / "processed" / "spl_document_catalog.json"
EMBEDDING_BATCH_SIZE = 32


def write_catalog(records: list[dict[str, Any]], output_path: Path) -> None:
    """Write the document catalogue atomically after ingestion completes."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "catalogue_type": "DailyMed SPL document catalogue",
                "documents": records,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    temporary_path.replace(output_path)


def main() -> None:
    if not XML_FOLDER.is_dir():
        raise FileNotFoundError(f"SPL XML folder not found: {XML_FOLDER}")

    loader = SPLXMLLoader(XML_FOLDER)
    parser = SPLParser()
    chunker = Chunker()
    xml_files = loader.get_xml_files()

    if not xml_files:
        raise FileNotFoundError(f"No .xml files found in: {XML_FOLDER}")

    print("========== DAILYMED SPL INGESTION ==========")
    print(f"XML folder: {XML_FOLDER}")
    print(f"XML files discovered: {len(xml_files)}")
    print("No individual drug names or filenames are selected by this script.")
    print("Make sure the API/UI is stopped before using the local Qdrant database.\n")

    embedder = NomicEmbedder()
    store: QdrantStore | None = None

    catalog_records: list[dict[str, Any]] = []
    failures: list[tuple[str, str]] = []
    files_indexed = 0
    total_sections = 0
    total_chunks = 0
    total_points_before: int | None = None
    total_points_after: int | None = None

    try:
        store = QdrantStore(
            embedding_dimension=embedder.embedding_dimension
        )
        store.create_collection()

        total_points_before = store.client.count(
            collection_name=store.collection_name,
            exact=True,
        ).count

        for file_index, xml_path in enumerate(xml_files, start=1):
            print("\n" + "=" * 72)
            print(f"[{file_index}/{len(xml_files)}] Processing: {xml_path.name}")

            try:
                root = loader.load_xml(xml_path)
                sections = parser.parse(root)

                if not sections:
                    raise ValueError("The SPL parser returned no sections.")

                document_metadata = dict(sections[0].metadata)
                set_id = document_metadata.get("set_id")
                version_number = document_metadata.get("version_number")
                active_ingredients = document_metadata.get("active_ingredients", [])

                if not set_id:
                    raise ValueError("SPL document is missing its SET ID.")

                # Keep full ingredient/strength details in the separate catalogue.
                # Do not repeat that entire list in every Qdrant chunk payload.
                for section in sections:
                    section.metadata.pop("active_ingredients", None)

                chunks = chunker.create_chunks(sections)
                if not chunks:
                    raise ValueError("No non-empty narrative chunks were created.")

                chunk_ids = [chunk.chunk_id for chunk in chunks]
                if len(chunk_ids) != len(set(chunk_ids)):
                    raise ValueError("Duplicate chunk IDs were generated for this XML file.")

                embeddings = embedder.embed_documents(
                    [chunk.text for chunk in chunks],
                    batch_size=EMBEDDING_BATCH_SIZE,
                )

                if len(embeddings) != len(chunks):
                    raise ValueError(
                        f"Embedding count mismatch: {len(embeddings)} embeddings "
                        f"for {len(chunks)} chunks."
                    )

                store.upsert_chunks(chunks, embeddings)

                catalog_records.append(
                    {
                        "source_file": str(xml_path.relative_to(XML_FOLDER)),
                        "set_id": set_id,
                        "version_number": version_number,
                        "effective_date": document_metadata.get("effective_date"),
                        "document_title": document_metadata.get("document_title"),
                        "active_ingredients": active_ingredients,
                        "chunk_count": len(chunks),
                    }
                )

                files_indexed += 1
                total_sections += len(sections)
                total_chunks += len(chunks)

                print(f"SET ID: {set_id}")
                print(f"Version: {version_number}")
                print(f"Sections parsed: {len(sections)}")
                print(f"Active ingredient/strength records: {len(active_ingredients)}")
                print(f"Chunks stored: {len(chunks)}")

                if not active_ingredients:
                    print("WARNING: No active ingredient metadata was extracted for this file.")

            except Exception as error:
                failures.append((xml_path.name, f"{type(error).__name__}: {error}"))
                print(f"ERROR: {type(error).__name__}: {error}")
                print("Skipping this file and continuing with the remaining XML files.")

        if files_indexed == 0:
            raise RuntimeError("No XML files were successfully ingested; catalogue was not written.")

        total_points_after = store.client.count(
            collection_name=store.collection_name,
            exact=True,
        ).count

        write_catalog(catalog_records, CATALOG_PATH)

        print("\n" + "=" * 72)
        print("INGESTION SUMMARY")
        print(f"Files discovered: {len(xml_files)}")
        print(f"Files indexed: {files_indexed}")
        print(f"Files failed: {len(failures)}")
        print(f"Sections parsed: {total_sections}")
        print(f"Chunks submitted to Qdrant: {total_chunks}")
        print(f"Qdrant points before: {total_points_before}")
        print(f"Qdrant points after: {total_points_after}")
        print(f"Catalogue written: {CATALOG_PATH}")

        if failures:
            print("\nFILES WITH ERRORS:")
            for filename, message in failures:
                print(f"- {filename}: {message}")

        print("\nIngestion finished.")
        print(
            "Note: this script upserts the versions present in the XML folder. "
            "It does not delete older document versions or Qdrant records for "
            "XML files that have been removed from the folder."
        )

    finally:
        if store is not None:
            store.close()


if __name__ == "__main__":
    main()
