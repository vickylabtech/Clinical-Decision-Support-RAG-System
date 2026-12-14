
import hashlib
from dataclasses import dataclass
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingestion.spl_parser import SPLSection


@dataclass
class Chunk:
    """
    Represents one retrieval unit.
    """
    chunk_id: str
    text: str
    metadata: dict[str, Any]


class Chunker:
    """
    Creates retrieval-ready chunks from SPL narrative sections.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 150
    ):

        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero.")

        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be non-negative "
                "and smaller than chunk_size."
            )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                ""
            ]
        )

    def create_chunks(
        self,
        sections: list[SPLSection]
    ) -> list[Chunk]:
        """
        Split non-empty SPL narrative sections into chunks.

        Empty structural sections are skipped.
        Excerpt text is preserved separately and is not embedded.
        """

        chunks = []

        for section in sections:

            # 1. Get the main narrative text.
            section_text = section.text.strip()

            # 2. Skip sections without narrative text.
            if not section_text:
                continue

            # 3. Split the section independently.
            section_chunks = self.splitter.split_text(
                section_text
            )

            total_chunks = len(section_chunks)

            # 4. Preserve section identity and hierarchy.
            section_path = section.metadata.get("section_path") or [section.title or "Unknown Section"]

            set_id = section.metadata.get("set_id")
            version_number = section.metadata.get("version_number")

            section_identity = (
                section.section_id
                or " > ".join(section_path)
            )

            # 5. Create one Chunk object for each split.
            for chunk_index, chunk_text in enumerate(
                section_chunks,
                start=1
            ):

                # Create a deterministic, version-aware ID.
                identity = (
                    f"{set_id or 'unknown-set'}|"
                    f"{version_number or 'unknown-version'}|"
                    f"{section_identity}|"
                    f"{chunk_index}"
                )

                chunk_id = hashlib.sha256(
                    identity.encode("utf-8")
                ).hexdigest()

                # Preserve original section metadata.
                chunk_metadata = {
                    **section.metadata,

                    "section_id": section.section_id,
                    "section_title": section.title,
                    "section_path": section_path,

                    "source_format": "spl_xml",

                    "excerpt_available": bool(
                        section.excerpt_text
                    ),

                    "chunk_index": chunk_index,
                    "total_chunks": total_chunks,
                    "document_name": (
                        f"{set_id}.xml"
                        if set_id 
                        else "unknown.xml"
                    ),
                }

                chunk = Chunk(
                    chunk_id=chunk_id,
                    text=chunk_text,
                    metadata=chunk_metadata
                )

                chunks.append(chunk)

        return chunks
