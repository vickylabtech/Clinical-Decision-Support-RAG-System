
from pathlib import Path
import xml.etree.ElementTree as ET


class SPLXMLLoader:

    def __init__(self, xml_folder: Path):
        self.xml_folder = Path(xml_folder)

    def get_xml_files(self) -> list[Path]:
        """Find all XML files in the folder and subfolders."""

        if not self.xml_folder.is_dir():
            raise FileNotFoundError(
                f"XML folder not found: {self.xml_folder}"
            )

        return sorted(self.xml_folder.rglob("*.xml"))

    def load_xml(self, xml_path: Path) -> ET.Element:
        """Load one XML file and return its root element."""

        tree = ET.parse(xml_path)
        return tree.getroot()
