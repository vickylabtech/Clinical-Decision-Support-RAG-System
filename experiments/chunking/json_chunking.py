from pathlib import Path
import json

from app.ingestion.pdf_loader import PDFLoader
from app.ingestion.text_cleaner import TextCleaner
from app.ingestion.chunker import Chunker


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
    # 3. Detect sections
    # -------------------------

    print("\nDetecting sections...")

    chunker = Chunker()

    sections = chunker.create_sections(
        cleaned_pages
    )

    print("Sections detected:", len(sections))

    # -------------------------
    # 4. Convert sections to JSON
    # -------------------------

    json_document = {
        "document_name": "Apixaban.pdf",
        "sections": []
    }

    for section in sections:

        section_data = {
            "section_number": section["section_number"],
            "section_title": section["title"],
            "start_page": section["start_page"],
            "end_page": section["end_page"],
            "text": section["text"]
        }

        json_document["sections"].append(
            section_data
        )

    # -------------------------
    # 5. Print JSON
    # -------------------------

    output_path = Path("experiments/chunking/apixaban_structure.json")

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            json_document,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\nJSON created successfully.")
    print("File:", output_path)
    print("Document:", json_document["document_name"])
    print("Sections:", len(json_document["sections"]))

    print("\nSections:")
    for section in json_document["sections"]:
        print(
            section["section_number"],
            "->",
            section["section_title"],
            f"(pages {section['start_page']}-{section['end_page']})"
        )

    section_5 = json_document["sections"][4]

    print("\nSECTION 5")
    print("=" * 80)

    print("Section number:", section_5["section_number"])
    print("Section title:", section_5["section_title"])
    print("Pages:", section_5["start_page"], "-", section_5["end_page"])

    print("\nText:")
    print(section_5["text"])