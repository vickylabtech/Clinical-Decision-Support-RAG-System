from pathlib import Path

from app.ingestion.spl_parser import SPLParser
from app.ingestion.xml_loader import SPLXMLLoader


PROJECT_ROOT = Path(__file__).resolve().parent
XML_FOLDER = PROJECT_ROOT / "data" / "raw" / "dailymed_xml"

loader = SPLXMLLoader(XML_FOLDER)
parser = SPLParser()
xml_files = loader.get_xml_files()

print(f"XML folder: {XML_FOLDER}")
print(f"Files found: {len(xml_files)}")

successful = 0
failed = 0

for xml_path in xml_files:
    print("\n" + "=" * 72)
    print(f"FILE: {xml_path.name}")

    try:
        root = loader.load_xml(xml_path)
        sections = parser.parse(root)

        if not sections:
            print("WARNING: No SPL sections were extracted.")
            failed += 1
            continue

        metadata = sections[0].metadata
        active_ingredients = metadata.get("active_ingredients", [])

        print(f"SET ID: {metadata.get('set_id')}")
        print(f"Version: {metadata.get('version_number')}")
        print(f"Sections: {len(sections)}")
        print(f"Distinct active ingredient/strength records: {len(active_ingredients)}")

        for index, ingredient in enumerate(active_ingredients, start=1):
            numerator = (ingredient.get("strength") or {}).get("numerator") or {}
            denominator = (ingredient.get("strength") or {}).get("denominator") or {}

            strength = ""
            if numerator.get("value") is not None:
                strength = (
                    f"{numerator.get('value')} {numerator.get('unit') or ''}"
                    f" / {denominator.get('value') or '?'} "
                    f"{denominator.get('unit') or ''}"
                ).strip()

            moieties = ", ".join(
                item["name"]
                for item in ingredient.get("active_moieties", [])
                if item.get("name")
            ) or "Not supplied"

            print(f"  {index}. Ingredient: {ingredient.get('ingredient_name') or 'Not supplied'}")
            print(f"     Ingredient UNII: {ingredient.get('ingredient_unii') or 'Not supplied'}")
            print(f"     Active moiety: {moieties}")
            print(f"     Role / basis: {ingredient.get('class_code') or ingredient.get('ingredient_role')} / {ingredient.get('basis_of_strength')}")
            print(f"     Strength: {strength or 'Not supplied'}")

        successful += 1

    except Exception as error:
        print(f"ERROR: {type(error).__name__}: {error}")
        failed += 1

print("\n" + "=" * 72)
print(f"VALIDATION SUMMARY: {successful} succeeded; {failed} failed.")
