import json
import re
import xml.etree.ElementTree as ET

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SPLSection:
    """One SPL narrative section and its source-derived metadata."""

    section_id: str | None
    title: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    excerpt_text: str = ""


class SPLParser:
    """Parse DailyMed SPL XML into sections and structured label metadata."""

    NS = {"hl7": "urn:hl7-org:v3"}

    ACTIVE_INGREDIENT_CLASS_CODES = frozenset({
        "ACTI", "ACTIB", "ACTIM", "ACTIR"
    })
    UNII_CODE_SYSTEM = "2.16.840.1.113883.4.9"

    BASIS_BY_CLASS_CODE = {
        "ACTI": "unspecified",
        "ACTIB": "ingredient_substance",
        "ACTIM": "active_moiety",
        "ACTIR": "reference_substance",
    }

    def parse(self, root: ET.Element) -> list[SPLSection]:
        """Validate an SPL root and return all top-level and nested sections."""

        if self._local_name(root.tag) != "document":
            raise ValueError("Invalid SPL XML document: expected document root.")

        body = root.find(".//hl7:structuredBody", self.NS)
        if body is None:
            raise ValueError("Invalid SPL XML document: structuredBody not found.")

        document_metadata = self._extract_document_metadata(root)
        sections: list[SPLSection] = []

        for component in body.findall("hl7:component", self.NS):
            section = component.find("hl7:section", self.NS)
            if section is not None:
                self._parse_section(
                    section=section,
                    parent_path=[],
                    document_metadata=document_metadata,
                    results=sections,
                )

        if not sections:
            raise ValueError("Invalid SPL XML document: no sections found.")

        return sections

    def _parse_section(
        self,
        section: ET.Element,
        parent_path: list[str],
        document_metadata: dict[str, Any],
        results: list[SPLSection],
    ) -> None:
        code_element = section.find("hl7:code", self.NS)
        title_element = section.find("hl7:title", self.NS)
        id_element = section.find("hl7:id", self.NS)
        text_element = section.find("hl7:text", self.NS)

        section_code = code_element.get("code") if code_element is not None else None
        section_type = (
            code_element.get("displayName") if code_element is not None else None
        )
        section_code_system = (
            code_element.get("codeSystem") if code_element is not None else None
        )

        title = self._extract_text(title_element) if title_element is not None else ""
        title = title or section_type or "Untitled section"

        section_id = id_element.get("root") if id_element is not None else None
        section_path = parent_path + [title]

        section_text = self._extract_text(text_element) if text_element is not None else ""

        excerpt_parts = []
        for excerpt in section.findall("hl7:excerpt", self.NS):
            excerpt_content = self._extract_text(excerpt)
            if excerpt_content:
                excerpt_parts.append(excerpt_content)
        excerpt_text = "\n\n".join(excerpt_parts)

        child_sections = section.findall("hl7:component/hl7:section", self.NS)

        metadata = {
            **document_metadata,
            "section_code": section_code,
            "section_code_system": section_code_system,
            "section_type": section_type,
            "section_path": section_path,
            "parent_title": parent_path[-1] if parent_path else None,
            "level": len(parent_path),
            "has_text": bool(section_text),
            "has_excerpt": bool(excerpt_text),
            "has_children": bool(child_sections),
            "child_count": len(child_sections),
        }

        results.append(
            SPLSection(
                section_id=section_id,
                title=title,
                text=section_text,
                metadata=metadata,
                excerpt_text=excerpt_text,
            )
        )

        for child_section in child_sections:
            self._parse_section(
                section=child_section,
                parent_path=section_path,
                document_metadata=document_metadata,
                results=results,
            )

    def _extract_document_metadata(self, root: ET.Element) -> dict[str, Any]:
        """Extract document identity, provenance, and active ingredient data."""

        def get_attribute(tag: str, attribute: str) -> str | None:
            element = root.find(f"hl7:{tag}", self.NS)
            return element.get(attribute) if element is not None else None

        document_id = root.find("hl7:id", self.NS)
        document_code = root.find("hl7:code", self.NS)
        title_element = root.find("hl7:title", self.NS)

        active_ingredients = self._extract_active_ingredients(root)

        warnings = []
        if not get_attribute("setId", "root"):
            warnings.append("missing_set_id")
        if not get_attribute("versionNumber", "value"):
            warnings.append("missing_version_number")
        if not get_attribute("effectiveTime", "value"):
            warnings.append("missing_effective_date")
        if not active_ingredients:
            warnings.append("no_active_ingredient_records_found")

        return {
            "document_id_root": document_id.get("root") if document_id is not None else None,
            "document_id_extension": document_id.get("extension") if document_id is not None else None,
            "document_code": document_code.get("code") if document_code is not None else None,
            "document_code_system": document_code.get("codeSystem") if document_code is not None else None,
            "document_title": (
                self._extract_text(title_element) or None
                if title_element is not None else None
            ),
            "set_id": get_attribute("setId", "root"),
            "version_number": get_attribute("versionNumber", "value"),
            "effective_date": get_attribute("effectiveTime", "value"),
            "active_ingredients": active_ingredients,
            "validation_warnings": warnings,
        }

    def _extract_active_ingredients(
        self, root: ET.Element
    ) -> list[dict[str, Any]]:
        """Extract active ingredient identities and strengths from SPL XML.

        Supports activeIngredient/activeIngredientSubstance and coded
        ingredient/ingredientSubstance representations. Inactive ingredients
        are excluded. Ingredient substance and active moiety remain distinct.
        """

        active_ingredients: list[dict[str, Any]] = []
        seen_signatures: set[tuple[Any, ...]] = set()

        for ingredient_node in root.iter():
            node_type = self._local_name(ingredient_node.tag)
            class_code = (ingredient_node.get("classCode") or "").upper()

            if node_type == "activeIngredient":
                substance_tag = "activeIngredientSubstance"
                ingredient_role = "activeIngredient"
                basis_of_strength = "unspecified"
            elif node_type == "ingredient" and class_code in self.ACTIVE_INGREDIENT_CLASS_CODES:
                substance_tag = "ingredientSubstance"
                ingredient_role = class_code
                basis_of_strength = self.BASIS_BY_CLASS_CODE[class_code]
            else:
                continue

            substance_node = self._first_direct_child(ingredient_node, substance_tag)
            if substance_node is None:
                continue

            ingredient_identity = self._extract_named_identity(substance_node)
            active_moieties = self._extract_nested_identities(
                substance_node, container_tag="activeMoiety"
            )
            reference_substances = self._extract_reference_substances(substance_node)
            strength = self._extract_strength(ingredient_node)

            # Do not create an empty identity record from incomplete XML nodes.
            if not ingredient_identity["name"] and not ingredient_identity["identifier"]:
                if not active_moieties and not reference_substances:
                    continue

            record = {
                "ingredient_role": ingredient_role,
                "class_code": class_code or None,
                "basis_of_strength": basis_of_strength,
                "ingredient_name": ingredient_identity["name"],
                "ingredient_code": ingredient_identity["identifier"],
                "ingredient_code_system": ingredient_identity["identifier_system"],
                "ingredient_unii": ingredient_identity["unii"],
                "active_moieties": active_moieties,
                "reference_substances": reference_substances,
                "strength": strength,
            }

            signature = (
                record["ingredient_role"],
                record["ingredient_code"],
                record["ingredient_code_system"],
                record["ingredient_name"],
                tuple((item["unii"], item["name"]) for item in active_moieties),
                tuple((item["unii"], item["name"]) for item in reference_substances),
                json.dumps(strength, sort_keys=True),
            )

            if signature not in seen_signatures:
                seen_signatures.add(signature)
                active_ingredients.append(record)

        return active_ingredients

    def _extract_nested_identities(
        self, parent: ET.Element, container_tag: str
    ) -> list[dict[str, str | None]]:
        identities = []
        seen = set()

        for container in parent.iter():
            if self._local_name(container.tag) != container_tag:
                continue

            identity = self._extract_named_identity(container)
            if not identity["name"] and not identity["unii"]:
                continue

            signature = (identity["unii"], identity["name"])
            if signature not in seen:
                seen.add(signature)
                identities.append(identity)

        return identities

    def _extract_reference_substances(
        self, parent: ET.Element
    ) -> list[dict[str, str | None]]:
        identities = []
        seen = set()

        for equivalent in parent.iter():
            if self._local_name(equivalent.tag) != "asEquivalentSubstance":
                continue

            for defining_substance in equivalent.iter():
                if self._local_name(defining_substance.tag) != "definingSubstance":
                    continue

                identity = self._extract_named_identity(defining_substance)
                if not identity["name"] and not identity["unii"]:
                    continue

                signature = (identity["unii"], identity["name"])
                if signature not in seen:
                    seen.add(signature)
                    identities.append(identity)

        return identities

    def _extract_named_identity(
        self, substance_node: ET.Element
    ) -> dict[str, str | None]:
        name_node = self._first_direct_child(substance_node, "name")
        code_node = self._first_direct_child(substance_node, "code")

        name = (
            " ".join("".join(name_node.itertext()).split())
            if name_node is not None else None
        )
        identifier = code_node.get("code") if code_node is not None else None
        identifier_system = code_node.get("codeSystem") if code_node is not None else None
        unii = (
            identifier
            if identifier_system == self.UNII_CODE_SYSTEM else None
        )

        return {
            "name": name or None,
            "identifier": identifier or None,
            "identifier_system": identifier_system or None,
            "unii": unii or None,
        }

    def _extract_strength(
        self, ingredient_node: ET.Element
    ) -> dict[str, dict[str, str | None]] | None:
        quantity_node = self._first_direct_child(ingredient_node, "quantity")
        if quantity_node is None:
            return None

        numerator = self._first_direct_child(quantity_node, "numerator")
        denominator = self._first_direct_child(quantity_node, "denominator")

        def get_measurement(node: ET.Element | None) -> dict[str, str | None]:
            if node is None:
                return {"value": None, "unit": None, "unit_display": None}

            translation = self._first_direct_child(node, "translation")
            return {
                "value": node.get("value"),
                "unit": node.get("unit"),
                "unit_display": (
                    translation.get("displayName") if translation is not None else None
                ),
            }

        return {
            "numerator": get_measurement(numerator),
            "denominator": get_measurement(denominator),
        }

    @staticmethod
    def _first_direct_child(
        parent: ET.Element, child_local_name: str
    ) -> ET.Element | None:
        return next(
            (
                child for child in parent
                if SPLParser._local_name(child.tag) == child_local_name
            ),
            None,
        )

    @staticmethod
    def _normalize_xml_whitespace(text: str) -> str:
        return re.sub(r"\s+", " ", text)

    @staticmethod
    def _clean_inline_spacing(text: str) -> str:
        return re.sub(r"[ \t]+([,.;:!?%)\]])", r"\1", text)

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

        if tag == "br":
            return "\n"

        if tag == "tr":
            cells = []
            for cell in element:
                if self._local_name(cell.tag) in {"td", "th"}:
                    cell_text = self._render_inline(cell).strip()
                    if cell_text:
                        cells.append(cell_text)
            return " | ".join(cells) + "\n"

        content = self._normalize_xml_whitespace(element.text or "")
        for child in element:
            content += self._render_node(child)
            content += self._normalize_xml_whitespace(child.tail or "")

        content = self._clean_inline_spacing(content)

        if tag in {"paragraph", "item", "caption", "title", "list"}:
            content = content.strip()
            return f"\n{content}\n" if content else ""

        return content

    def _render_inline(self, element: ET.Element) -> str:
        content = self._normalize_xml_whitespace(element.text or "")
        for child in element:
            if self._local_name(child.tag) == "br":
                content += "\n"
            else:
                content += self._render_inline(child)
            content += self._normalize_xml_whitespace(child.tail or "")

        return self._clean_inline_spacing(content)

    @staticmethod
    def _local_name(tag: str) -> str:
        return tag.split("}")[-1]
