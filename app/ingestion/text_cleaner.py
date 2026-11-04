import re

from app.ingestion.pdf_loader import PDFLoader, Page


class TextCleaner:
    """
    Cleans extracted PDF text page by page.

    The cleaner:
    - removes obvious separator lines
    - normalizes unnecessary whitespace
    - preserves paragraph boundaries
    - repairs obvious hyphenated line breaks

    It does NOT:
    - remove clinical information
    - remove headers or footers automatically
    - remove legal text automatically
    - remove watermarks automatically
    """

    def remove_separator_lines(self, text: str) -> str:
        """
        Remove obvious separator lines such as:
        ----------
        """

        lines = text.splitlines()

        cleaned_lines = []

        for line in lines:

            stripped_line = line.strip()

            # Check whether the complete line contains
            # only three or more dashes.
            if re.fullmatch(r"-{3,}", stripped_line):
                continue

            cleaned_lines.append(line)

        return "\n".join(cleaned_lines)

    def normalize_line_whitespace(self, text: str) -> str:
        """
        Normalize unnecessary spaces while preserving
        blank lines and therefore paragraph boundaries.
        """

        cleaned_lines = []

        for line in text.splitlines():

            # Remove spaces at the beginning and end.
            line = line.strip()

            # Preserve blank lines.
            if not line:
                cleaned_lines.append("")
                continue

            # Replace multiple spaces or tabs with one space.
            line = re.sub(r"[ \t]+", " ", line)

            cleaned_lines.append(line)

        return "\n".join(cleaned_lines)

    def reduce_excessive_blank_lines(self, text: str) -> str:
        """
        Keep paragraph separation but remove excessive
        empty lines.
        """

        # Three or more consecutive newlines become two.
        return re.sub(r"\n{3,}", "\n\n", text)

    def repair_hyphenated_line_breaks(self, text: str) -> str:
        """
        Repair words split across lines because of PDF formatting.

        Example:

        thrombo-
        embolism

        becomes:

        thrombo-embolism
        """

        lines = text.splitlines()

        cleaned_lines = []

        index = 0

        while index < len(lines):

            current_line = lines[index]

            # Check whether the current line ends with a hyphen
            # and whether another line exists.
            if (
                current_line.endswith("-")
                and index + 1 < len(lines)
                and lines[index + 1].strip()
            ):

                next_line = lines[index + 1].strip()

                # Join the broken word without adding a space.
                current_line = current_line + next_line

                # Skip the next line because it has already been used.
                index += 1

            cleaned_lines.append(current_line)

            index += 1

        return "\n".join(cleaned_lines)

    def clean_page(self, page: Page) -> Page:
        """
        Clean one Page object and return a new Page object.

        The original Page is not modified.
        """

        text = page.text

        # Step 1: remove obvious separator lines.
        text = self.remove_separator_lines(text)

        # Step 2: normalize spaces but preserve blank lines.
        text = self.normalize_line_whitespace(text)

        # Step 3: reduce excessive blank lines.
        text = self.reduce_excessive_blank_lines(text)

        # Step 4: repair obvious broken words.
        text = self.repair_hyphenated_line_breaks(text)

        return Page(
            page_number=page.page_number,
            text=text
        )

    def clean_pages(self, pages: list[Page]) -> list[Page]:
        """
        Clean every page independently.
        """

        cleaned_pages = []

        for page in pages:

            cleaned_page = self.clean_page(page)

            cleaned_pages.append(cleaned_page)

        return cleaned_pages


# -------------------------
# Test the TextCleaner
# -------------------------

if __name__ == "__main__":

    from pathlib import Path

    # Create the loader.
    loader = PDFLoader(
        Path("data/raw/dailymed")
    )

    # Select Apixaban.
    pdf_index = 2

    # Load the PDF page by page.
    pages = loader.load_pdf(pdf_index)

    # Create the cleaner.
    cleaner = TextCleaner()

    # Clean every page.
    cleaned_pages = cleaner.clean_pages(pages)

    # Get the PDF name.
    pdf_files = loader.get_pdf_files()

    print("Selected PDF:")
    print(pdf_files[pdf_index].name)

    print("\nTotal pages:")
    print(len(cleaned_pages))

    print("\nRAW PAGE 1:")
    print("-" * 60)
    print(pages[0].text[:500])

    print("\nCLEANED PAGE 1:")
    print("-" * 60)
    print(cleaned_pages[0].text[:500])