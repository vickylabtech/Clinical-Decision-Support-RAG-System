import unittest

from app.routing.query_router import QueryIntent, QueryRouter


class QueryRouterTests(unittest.TestCase):
    def setUp(self):
        self.router = QueryRouter(known_drugs=["Warfarin", "Metformin", "Apixaban"])

    def test_single_drug_question_routes_to_existing_qa(self):
        result = self.router.classify("What are the contraindications of Warfarin?")
        self.assertEqual(result.intent, QueryIntent.SINGLE_DRUG_QA)

    def test_metformin_question_routes_to_existing_qa(self):
        result = self.router.classify("What are the important warnings for Metformin?")
        self.assertEqual(result.intent, QueryIntent.SINGLE_DRUG_QA)

    def test_comparison_of_known_drugs_routes_to_comparison(self):
        result = self.router.classify("Compare Warfarin and Metformin.")
        self.assertEqual(result.intent, QueryIntent.DRUG_COMPARISON)

    def test_comparison_with_clinical_dimension_routes_to_comparison(self):
        result = self.router.classify(
            "Compare Warfarin and Apixaban with respect to bleeding risk and renal impairment."
        )
        self.assertEqual(result.intent, QueryIntent.DRUG_COMPARISON)

    def test_vs_clinical_query_routes_to_comparison(self):
        result = self.router.classify("Warfarin vs Metformin: compare their contraindications.")
        self.assertEqual(result.intent, QueryIntent.DRUG_COMPARISON)

    def test_non_clinical_comparison_is_unknown(self):
        result = self.router.classify("Compare Python and Java.")
        self.assertEqual(result.intent, QueryIntent.UNKNOWN)

    def test_unrelated_question_is_unknown(self):
        result = self.router.classify("What is the weather in Pune?")
        self.assertEqual(result.intent, QueryIntent.UNKNOWN)

    def test_summarization_is_not_misrouted_to_rag_qa(self):
        result = self.router.classify("Summarize the previous answer in five bullet points.")
        self.assertEqual(result.intent, QueryIntent.UNKNOWN)

    def test_patient_specific_request_is_not_misrouted_to_rag_qa(self):
        result = self.router.classify("Cross-check Warfarin for my patient with CKD.")
        self.assertEqual(result.intent, QueryIntent.UNKNOWN)

    def test_custom_known_drug_list_can_be_supplied(self):
        router = QueryRouter(known_drugs=["apixaban"])
        result = router.classify("What should I know about Apixaban?")
        self.assertEqual(result.intent, QueryIntent.SINGLE_DRUG_QA)

    def test_blank_query_is_unknown(self):
        result = self.router.classify("   ")
        self.assertEqual(result.intent, QueryIntent.UNKNOWN)


if __name__ == "__main__":
    unittest.main(verbosity=2)
