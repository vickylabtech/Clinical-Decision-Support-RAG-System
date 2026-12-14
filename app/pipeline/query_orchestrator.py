"""Dispatch classified requests to the appropriate application workflow.

Single-drug questions are resolved against the DailyMed document catalogue.
The matching SET ID/version pairs are passed to the RAG pipeline so retrieval
can be restricted to the selected drug documents.

Drug comparison remains explicitly unsupported in this version.
"""

from __future__ import annotations

import logging
import re
from threading import Lock
from typing import Any, Iterable

from app.routing.query_router import QueryIntent, QueryRouter

logger = logging.getLogger(__name__)


class QueryOrchestrator:
    """Route requests and execute the available drug-specific RAG workflow."""

    def __init__(
        self,
        pipeline: Any,
        router: QueryRouter | None = None,
        query_lock: Lock | None = None,
        catalogue_documents: Iterable[dict[str, Any]] | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.router = router or QueryRouter()
        self.query_lock = query_lock or Lock()
        self.catalogue_documents = [
            item for item in (catalogue_documents or []) if isinstance(item, dict)
        ]
        self.drug_document_index = self._build_drug_document_index(
            self.catalogue_documents
        )

    @staticmethod
    def _normalize_name(value: str) -> str:
        """Normalize names consistently for catalogue matching."""
        return re.sub(r"\s+", " ", value).strip().casefold()

    @classmethod
    def _build_drug_document_index(
        cls,
        documents: list[dict[str, Any]],
    ) -> dict[str, list[dict[str, Any]]]:
        """Map ingredient and active-moiety names to catalogue documents."""

        index: dict[str, list[dict[str, Any]]] = {}

        for document in documents:
            set_id = document.get("set_id")
            version_number = document.get("version_number")

            # A document without its identity/version cannot be safely used
            # for version-aware retrieval.
            if not isinstance(set_id, str) or not set_id.strip():
                continue
            if version_number is None or not str(version_number).strip():
                continue

            aliases: set[str] = set()
            ingredients = document.get("active_ingredients", [])
            if not isinstance(ingredients, list):
                continue

            for ingredient in ingredients:
                if not isinstance(ingredient, dict):
                    continue

                ingredient_name = ingredient.get("ingredient_name")
                if isinstance(ingredient_name, str) and ingredient_name.strip():
                    aliases.add(cls._normalize_name(ingredient_name))

                moieties = ingredient.get("active_moieties", [])
                if not isinstance(moieties, list):
                    continue

                for moiety in moieties:
                    if not isinstance(moiety, dict):
                        continue
                    moiety_name = moiety.get("name")
                    if isinstance(moiety_name, str) and moiety_name.strip():
                        aliases.add(cls._normalize_name(moiety_name))

            for alias in aliases:
                if alias:
                    index.setdefault(alias, []).append(document)

        return index

    def _resolve_documents(
        self,
        recognized_drugs: Iterable[str],
    ) -> list[dict[str, Any]]:
        """Resolve recognized names to unique SET ID/version records."""

        resolved: dict[tuple[str, str], dict[str, Any]] = {}

        for drug_name in recognized_drugs:
            if not isinstance(drug_name, str) or not drug_name.strip():
                continue

            matches = self.drug_document_index.get(
                self._normalize_name(drug_name), []
            )

            for document in matches:
                key = (
                    str(document["set_id"]).strip(),
                    str(document["version_number"]).strip(),
                )
                resolved.setdefault(key, document)

        return list(resolved.values())

    @staticmethod
    def _document_filters(
        documents: list[dict[str, Any]],
    ) -> list[dict[str, str]]:
        """Build the exact document identity filters consumed by QueryPipeline."""

        return [
            {
                "set_id": str(document["set_id"]).strip(),
                "version_number": str(document["version_number"]).strip(),
            }
            for document in documents
        ]

    def answer(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
    ) -> dict[str, Any]:
        """Classify a request, resolve its document, and run its workflow."""

        decision = self.router.classify(query)
        logger.info(
            "Query routed to intent=%s recognized_drugs=%s reason=%s",
            decision.intent.value,
            list(decision.recognized_drugs),
            decision.reason,
        )

        if decision.intent is QueryIntent.SINGLE_DRUG_QA:
            if not decision.recognized_drugs:
                return self._message_response(
                    "Please include the name of a supported drug in your question. "
                    "The system currently uses the drug names available in its "
                    "DailyMed document catalogue."
                )

            if len(decision.recognized_drugs) > 1:
                names = ", ".join(decision.recognized_drugs)
                return self._message_response(
                    "This request mentions multiple drugs ("
                    f"{names}), but multi-drug interaction questions are not "
                    "supported yet. Please ask about one drug at a time."
                )

            documents = self._resolve_documents(decision.recognized_drugs)
            if not documents:
                logger.warning(
                    "No catalogue documents resolved for recognized drug(s): %s",
                    list(decision.recognized_drugs),
                )
                return self._message_response(
                    "I recognized the drug name, but could not resolve it to a "
                    "valid DailyMed document and version in the catalogue."
                )

            document_filters = self._document_filters(documents)
            logger.info(
                "Resolved %s document version(s) for drug=%s: %s",
                len(document_filters),
                decision.recognized_drugs[0],
                document_filters,
            )

            # Only actual RAG work acquires the shared model-stack lock.
            with self.query_lock:
                return self.pipeline.answer(
                    query=query,
                    top_k=top_k,
                    candidate_k=candidate_k,
                    document_filters=document_filters,
                )

        if decision.intent is QueryIntent.DRUG_COMPARISON:
            detected = (
                ", ".join(decision.recognized_drugs)
                if decision.recognized_drugs
                else "the requested drugs"
            )
            return self._message_response(
                f"Your request was recognized as a drug-comparison question "
                f"involving {detected}, but the comparison workflow has not "
                "been implemented yet. No comparison was performed. For now, "
                "ask about one drug at a time."
            )

        return self._message_response(
            "I could not identify a supported drug-information request. "
            "The current version supports single-drug questions, such as "
            "contraindications, warnings, adverse effects, interactions, "
            "and renal considerations. Please include a supported drug name."
        )

    @staticmethod
    def _message_response(message: str) -> dict[str, Any]:
        """Return the existing QueryResponse shape without inventing evidence."""

        return {
            "answer": message,
            "sources": [],
            "citation_validation": {
                "status": "no_citations",
                "cited_source_ids": [],
                "available_source_ids": [],
                "invalid_source_ids": [],
            },
        }
