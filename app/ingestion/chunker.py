from importlib.resources import path
import re
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingestion.pdf_loader import PDFLoader, Page
from app.ingestion.text_cleaner import TextCleaner


@dataclass
class Chunk:
    """
    Represents one retrieval unit.
    """
    chunk_id : str       # Unique identifier for the chunk.
    text: str
    metadata: dict


class Chunker:
    """
    Creates section-aware chunks from cleaned PDF pages.
    """

    def __init__(self,chunk_size: int = 1000,chunk_overlap: int = 150):
        """
        Configure the recursive text splitter.
        """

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

    def find_contents_page(self,pages: list[Page]) -> int:
        """
        Find the page containing the Table of Contents.
        """

        for page in pages:

            if "FULL PRESCRIBING INFORMATION: CONTENTS" in page.text:
                return page.page_number

        raise ValueError(
            "Could not find the Full Prescribing Information contents page."
        )

    def find_full_pi_start_page(
        self,
        pages: list[Page]
    ) -> int:
        """
        Find the page where the actual prescribing information begins.

        We first find the Table of Contents, then search later pages
        for the real '1 INDICATIONS AND USAGE' section together with
        its clinical content.
        """

        contents_page = self.find_contents_page(pages)

        for page in pages:

            # Ignore the contents page and all pages before it.
            if page.page_number <= contents_page:
                continue

            lines = [
                line.strip()
                for line in page.text.splitlines()
                if line.strip()
            ]

            for index, line in enumerate(lines):

                if line == "1 INDICATIONS AND USAGE":

                    # Look at the text after the heading.
                    remaining_text = " ".join(
                        lines[index + 1:]
                    ).lower()

                    # The real section should contain actual
                    # clinical information, not just TOC entries.
                    if "indicated" in remaining_text:

                        return page.page_number

        raise ValueError(
            "Could not find the start of the actual "
            "Full Prescribing Information."
        )

    def is_major_section_heading(
        self,
        line: str
    ) -> bool:
        """
        Check whether a line looks like a numbered
        major prescribing-information section.

        Examples:

        1 INDICATIONS AND USAGE
        2 DOSAGE AND ADMINISTRATION
        4 CONTRAINDICATIONS
        12 CLINICAL PHARMACOLOGY
        """

        pattern = r"^\d+\s+[A-Z][A-Z /&,\-()]+$"

        return re.fullmatch(
            pattern,
            line.strip()
        ) is not None

    def extract_section_number(
        self,
        line: str
    ) -> str:
        """
        Extract the section number.

        Example:

        4 CONTRAINDICATIONS
        becomes:
        4
        """

        match = re.match(
            r"^(\d+)\s+",
            line.strip()
        )

        if match:
            return match.group(1)

        return ""

    def create_sections(
        self,
        pages: list[Page]
    ) -> list[dict]:
        """
        Group cleaned PDF text into major sections.
        """

        start_page = self.find_full_pi_start_page(
            pages
        )

        sections = []

        current_section = None

        for page in pages:

            # Ignore Highlights and Table of Contents.
            if page.page_number < start_page:
                continue

            lines = page.text.splitlines()

            for line in lines:

                line = line.strip()

                if not line:
                    continue

                # Check whether this line is a major
                # numbered section heading.
                if self.is_major_section_heading(line):

                    # Save the previous section.
                    if current_section is not None:

                        sections.append(
                            current_section
                        )

                    section_number = (
                        self.extract_section_number(line)
                    )

                    section_title = re.sub(
                        r"^\d+\s+",
                        "",
                        line
                    )

                    current_section = {
                        "section_number": section_number,
                        "title": section_title,
                        "text": [],
                        "start_page": page.page_number,
                        "end_page": page.page_number
                    }

                    continue

                # Add normal content to the current section.
                if current_section is not None:

                    current_section["text"].append(
                        line
                    )

                    current_section["end_page"] = (
                        page.page_number
                    )

        # Save the final section.
        if current_section is not None:

            sections.append(
                current_section
            )

        return sections

    def create_chunks(
        self,
        sections: list[dict],
        document_name: str
    ) -> list[Chunk]:
        """
        Recursively split each section into smaller chunks.
        """

        chunks = []

        for section in sections:

            section_text = "\n".join(
                section["text"]
            )

            section_chunks = self.splitter.split_text(
                section_text
            )

            total_chunks = len(section_chunks)

            for chunk_index, chunk_text in enumerate(section_chunks, start=1):

                chunk_id = (
                    f"{Path(document_name).stem}"
                    f"_{section['section_number']}"
                    f"_{chunk_index}"
                )

                chunk = Chunk(
                    chunk_id=chunk_id,
                    text=chunk_text,
                    metadata={
                        "document_name": document_name,
                        "section_number": section["section_number"],
                        "section_title": section["title"],
                        "start_page": section["start_page"],
                        "end_page": section["end_page"],
                        "chunk_index": chunk_index,
                        "total_chunks": total_chunks
                    }
                )



                chunks.append(chunk)

        return chunks


# ---------------------------------
# Test Section-Aware Chunking
# ---------------------------------

if __name__ == "__main__":

    # Create the PDF loader.
    loader = PDFLoader(
        Path("data/raw/dailymed")
    )

    # Select Apixaban by index.
    pdf_index = 2

    # Load the PDF page by page.
    pages = loader.load_pdf(
        pdf_index
    )

    # Clean each page.
    cleaner = TextCleaner()

    cleaned_pages = cleaner.clean_pages(
        pages
    )

    # Create the chunker.
    chunker = Chunker(
        chunk_size=1000,
        chunk_overlap=150
    )

    # Detect the actual document sections.
    sections = chunker.create_sections(
        cleaned_pages
    )

    # Get the PDF filename.
    pdf_files = loader.get_pdf_files()

    document_name = pdf_files[
        pdf_index
    ].name

    # Split sections recursively into chunks.
    chunks = chunker.create_chunks(
        sections,
        document_name
    )

    # -------------------------
    # Display results
    # -------------------------

    print("Selected PDF:")
    print(document_name)

    print("\nSections detected:")
    print(len(sections))

    print("\nChunks created:")
    print(len(chunks))

    print("\nDetected sections:")
    print("=" * 70)

    for section in sections:

        print(
            f"{section['section_number']} "
            f"{section['title']} "
            f"[pages "
            f"{section['start_page']}-"
            f"{section['end_page']}]"
        )

    print("\nFirst 5 chunks:")
    print("=" * 70)

    for index, chunk in enumerate(
        chunks[:5]
    ):

        print(f"\nCHUNK {index}")

        print(
            f"Metadata: "
            f"{chunk.metadata}"
        )

        print("-" * 70)

        print(chunk.text)