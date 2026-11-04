from dataclasses import dataclass
from pathlib import Path

import fitz


@dataclass
class Page:
    """
    Represents one PDF page and its extracted text.
    """

    page_number: int
    text: str


class PDFLoader:
    """
    Reusable component for finding and reading PDF files.
    """

    def __init__(self, pdf_folder: Path):
        """
        Store the folder containing the PDF files.
        """
        self.pdf_folder = pdf_folder
        

    def files_path(self) -> list[Path]:
        """
        Find and return all PDF files in the configured folder.
        """
        return sorted(self.pdf_folder.glob("*.pdf")) + sorted(self.pdf_folder.glob("*.txt")) + sorted(self.pdf_folder.glob("*.docx")) + sorted(self.pdf_folder.glob("*.csv"))


    def load_pdf(self, pdf_index: int) -> list[Page]:
        """
        Load one PDF using its index and return
        the extracted text page by page.
        """

        pdf_files = self.files_path()

        if not pdf_files:
            raise FileNotFoundError(
                f"No PDF files found in: {self.pdf_folder}"
            )

        if pdf_index < 0 or pdf_index >= len(pdf_files):
            raise IndexError(
                f"PDF index {pdf_index} is invalid. "
                f"Available indexes: 0 to {len(pdf_files) - 1}"
            )

        selected_pdf = pdf_files[pdf_index]

        pages = []

        with fitz.open(selected_pdf) as pdf:

            for page_number, page in enumerate(pdf, start=1):

                page_text = page.get_text()

                page_data = Page(
                    page_number=page_number,
                    text=page_text
                )

                pages.append(page_data)

        return pages

