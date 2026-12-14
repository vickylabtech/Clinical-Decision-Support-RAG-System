
import re
import xml.etree.ElementTree as ET

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SPLSection:
    section_id: str | None
    title: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    excerpt_text: str = ""


class SPLParser:

    NS = {"hl7": "urn:hl7-org:v3"}

    def parse(self, root: ET.Element) -> list[SPLSection]:

        if self._local_name(root.tag) != "document":
            raise ValueError("Invalid SPL XML document.")

        body = root.find(".//hl7:structuredBody", self.NS)

        if body is None:
            raise ValueError("XML does not contain structuredBody.")

        document_metadata = self._extract_document_metadata(root)

        sections = []

        for component in body.findall("hl7:component", self.NS):

            section = component.find("hl7:section", self.NS)

            if section is not None:
                self._parse_section(
                    section=section,
                    parent_path=[],
                    document_metadata=document_metadata,
                    results=sections
                )

        return sections

    def _parse_section(
        self,
        section: ET.Element,
        parent_path: list[str],
        document_metadata: dict[str, Any],
        results: list[SPLSection]
    ) -> None:

        code_element = section.find("hl7:code", self.NS)
        title_element = section.find("hl7:title", self.NS)
        id_element = section.find("hl7:id", self.NS)
        text_element = section.find("hl7:text", self.NS)

        section_code = (
            code_element.get("code")
            if code_element is not None else None
        )

        section_type = (
            code_element.get("displayName")
            if code_element is not None else None
        )

        title = (
            self._extract_text(title_element)
            if title_element is not None else ""
        )

        if not title:
            title = section_type or "Untitled section"

        section_id = (
            id_element.get("root")
            if id_element is not None else None
        )

        section_path = parent_path + [title]

        # 1. Extract normal narrative text.
        section_text = (
            self._extract_text(text_element)
            if text_element is not None else ""
        )

        # 2. Extract excerpt content separately.
        excerpt_parts = []

        for excerpt in section.findall("hl7:excerpt", self.NS):

            excerpt_content = self._extract_text(excerpt)

            if excerpt_content:
                excerpt_parts.append(excerpt_content)

        excerpt_text = "\n\n".join(excerpt_parts)

        # 3. Discover direct child sections.
        child_sections = section.findall(
            "hl7:component/hl7:section",
            self.NS
        )

        # 4. Preserve section information in metadata.
        metadata = {
            **document_metadata,
            "section_code": section_code,
            "section_type": section_type,
            "section_path": section_path,
            "parent_title": parent_path[-1] if parent_path else None,
            "level": len(parent_path),
            "has_text": bool(section_text),
            "has_excerpt": bool(excerpt_text),
            "has_children": bool(child_sections),
            "child_count": len(child_sections)
        }

        # 5. Create a record for every section.
        results.append(
            SPLSection(
                section_id=section_id,
                title=title,
                text=section_text,
                metadata=metadata,
                excerpt_text=excerpt_text
            )
        )

        # 6. Recursively process nested sections.
        for child_section in child_sections:

            self._parse_section(
                section=child_section,
                parent_path=section_path,
                document_metadata=document_metadata,
                results=results
            )

    def _extract_document_metadata(
        self,
        root: ET.Element
    ) -> dict:

        def get_attribute(tag: str, attribute: str):

            element = root.find(f"hl7:{tag}", self.NS)

            return (
                element.get(attribute)
                if element is not None else None
            )

        title_element = root.find("hl7:title", self.NS)

        return {
            "set_id": get_attribute("setId", "root"),
            "version_number": get_attribute("versionNumber", "value"),
            "effective_date": get_attribute("effectiveTime", "value"),
            "document_title": (
                self._extract_text(title_element)
                if title_element is not None else None
            )
        }

    # Normalize whitespace inside individual XML text fragments.
    @staticmethod
    def _normalize_xml_whitespace(text: str) -> str:

        return re.sub(r"\s+", " ", text)

    # Remove accidental whitespace before punctuation.
    @staticmethod
    def _clean_inline_spacing(text: str) -> str:

        return re.sub(
            r"[ \t]+([,.;:!?%)\]])",
            r"\1",
            text
        )

    def _extract_text(self, element: ET.Element) -> str:

        raw_text = self._render_node(element)

        lines = []

        for line in raw_text.splitlines():

            line = re.sub(r"[ \t]+", " ", line).strip()

            if line:
                lines.append(line)

        return "\n".join(lines)

    def _render_node(self, element: ET.Element) -> str:

        tag = self._local_name(element.tag)

        # Preserve explicit line breaks.
        if tag == "br":
            return "\n"

        # Preserve table rows and separate their cells.
        if tag == "tr":

            cells = []

            for cell in element:

                if self._local_name(cell.tag) in {"td", "th"}:

                    cell_text = self._render_inline(cell).strip()

                    if cell_text:
                        cells.append(cell_text)

            return " | ".join(cells) + "\n"

        # Normalize the element's starting text.
        content = self._normalize_xml_whitespace(
            element.text or ""
        )

        # Process child elements and their trailing text.
        for child in element:

            content += self._render_node(child)

            content += self._normalize_xml_whitespace(
                child.tail or ""
            )

        content = self._clean_inline_spacing(content)

        # Preserve structural boundaries.
        if tag in {"paragraph", "item", "caption", "title", "list"}:

            content = content.strip()

            if content:
                return "\n" + content + "\n"

            return ""

        return content

    def _render_inline(self, element: ET.Element) -> str:

        content = self._normalize_xml_whitespace(
            element.text or ""
        )

        for child in element:

            if self._local_name(child.tag) == "br":
                content += "\n"

            else:
                content += self._render_inline(child)

            content += self._normalize_xml_whitespace(
                child.tail or ""
            )

        content = self._clean_inline_spacing(content)

        return content

    @staticmethod
    def _local_name(tag: str) -> str:

        return tag.split("}")[-1]
