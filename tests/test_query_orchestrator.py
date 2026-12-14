
import unittest
from unittest.mock import Mock

from app.pipeline.query_orchestrator import QueryOrchestrator
from app.routing.query_router import QueryRouter


class QueryOrchestratorTests(unittest.TestCase):

    def setUp(self):
        self.pipeline = Mock()

        self.pipeline.answer.return_value = {
            "answer": "Grounded answer [S1]",
            "sources": [{"source_id": "S1"}],
            "citation_validation": {
                "status": "valid",
                "cited_source_ids": ["S1"],
                "available_source_ids": ["S1"],
                "invalid_source_ids": [],
            },
        }

        # Sample catalogue documents for unit testing
        catalogue_documents = [
            {
                "set_id": "test-warfarin-set-id",
                "version_number": "5",
                "active_ingredients": [
                    {
                        "ingredient_name": "Warfarin",
                        "active_moieties": [{"name": "Warfarin"}],
                    }
                ],
            },
            {
                "set_id": "test-metformin-set-id",
                "version_number": "5",
                "active_ingredients": [
                    {
                        "ingredient_name": "Metformin",
                        "active_moieties": [{"name": "Metformin"}],
                    }
                ],
            },
        ]

        # Derive known drug names from the sample catalogue
        known_drugs = set()

        for document in catalogue_documents:
            for ingredient in document.get("active_ingredients", []):
                if ingredient.get("ingredient_name"):
                    known_drugs.add(ingredient["ingredient_name"])

                for moiety in ingredient.get("active_moieties", []):
                    if moiety.get("name"):
                        known_drugs.add(moiety["name"])

        self.orchestrator = QueryOrchestrator(
            pipeline=self.pipeline,
            router=QueryRouter(known_drugs=known_drugs),
            catalogue_documents=catalogue_documents,
        )

    def test_single_drug_question_uses_existing_pipeline(self):
        result = self.orchestrator.answer(
            "What are the contraindications of warfarin?",
            top_k=4,
            candidate_k=15,
        )

        self.pipeline.answer.assert_called_once_with(
            query="What are the contraindications of warfarin?",
            top_k=4,
            candidate_k=15,
            document_filters=[
                {
                    "set_id": "test-warfarin-set-id",
                    "version_number": "5",
                }
            ],
        )

        self.assertEqual(result["answer"], "Grounded answer [S1]")

    def test_comparison_is_recognized_but_not_sent_to_single_qa(self):
        result = self.orchestrator.answer(
            "Compare Warfarin and Metformin in terms of interactions."
        )

        self.pipeline.answer.assert_not_called()
        self.assertIn(
            "comparison workflow has not been implemented",
            result["answer"],
        )
        self.assertEqual(result["sources"], [])
        self.assertEqual(
            result["citation_validation"]["status"],
            "no_citations",
        )

    def test_unknown_request_is_not_sent_to_rag(self):
        result = self.orchestrator.answer("What is the weather today?")

        self.pipeline.answer.assert_not_called()
        self.assertIn("could not identify a supported", result["answer"])
        self.assertEqual(result["sources"], [])

    def test_patient_context_request_is_not_sent_to_single_qa(self):
        result = self.orchestrator.answer(
            "Check Warfarin against this patient with CKD."
        )

        self.pipeline.answer.assert_not_called()
        self.assertIn(
            "current version supports single-drug questions",
            result["answer"],
        )


if __name__ == "__main__":
    unittest.main()
