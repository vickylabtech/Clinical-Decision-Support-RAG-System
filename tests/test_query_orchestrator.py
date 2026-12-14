import unittest
from unittest.mock import Mock

from app.pipeline.query_orchestrator import QueryOrchestrator
from app.routing.query_router import QueryIntent, QueryRouter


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
        self.orchestrator = QueryOrchestrator(
            pipeline=self.pipeline,
            router=QueryRouter(),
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
        )
        self.assertEqual(result["answer"], "Grounded answer [S1]")

    def test_comparison_is_recognized_but_not_sent_to_single_qa(self):
        result = self.orchestrator.answer(
            "Compare Warfarin and Metformin in terms of interactions."
        )

        self.pipeline.answer.assert_not_called()
        self.assertIn("comparison workflow has not been implemented", result["answer"])
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["citation_validation"]["status"], "no_citations")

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
        self.assertIn("current version supports single-drug questions", result["answer"])


if __name__ == "__main__":
    unittest.main()
