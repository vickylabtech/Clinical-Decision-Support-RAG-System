import re

from sentence_transformers import CrossEncoder

from app.embedding.embedder import NomicEmbedder
from app.vectorstore.qdrant_store import QdrantStore
from app.generation.groq_llm import GroqLLM


class QueryPipeline:
    """Embed, retrieve, rerank, generate grounded answers, and validate citations."""

    ABSTENTION_MESSAGE = (
        "The information is not available "
        "in the provided document."
    )

    def __init__(self):
        self.embedder = NomicEmbedder()
        self.store = QdrantStore(
            embedding_dimension=self.embedder.embedding_dimension
        )
        self.llm = GroqLLM()
        self.reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
        document_filters: list[dict[str, str]] | None = None,
    ) -> list[dict]:
        """Retrieve candidates, optionally restricted to SET ID/version pairs."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")
        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")
        if (
            not isinstance(candidate_k, int)
            or isinstance(candidate_k, bool)
            or candidate_k < 1
        ):
            raise ValueError("candidate_k must be a positive integer.")
        if candidate_k < top_k:
            raise ValueError("candidate_k must be greater than or equal to top_k.")

        query_embedding = self.embedder.embed_query(query)
        candidates = self.store.search(
            query_embedding,
            top_k=candidate_k,
            document_filters=document_filters,
        )

        if not candidates:
            return []

        pairs = [
            (query, (result.payload or {}).get("text", ""))
            for result in candidates
        ]
        scores = self.reranker.predict(pairs)

        ranked_results = sorted(
            zip(scores, candidates),
            key=lambda item: float(item[0]),
            reverse=True,
        )

        return [
            {"result": result, "reranker_score": float(score)}
            for score, result in ranked_results[:top_k]
        ]

    def _prepare_context(self, results):
        """Prepare reranked chunks as labelled evidence with source metadata."""

        context_blocks = []
        sources = []

        for ranked_item in results:
            result = ranked_item["result"]
            reranker_score = ranked_item["reranker_score"]
            payload = result.payload or {}
            text = payload.get("text", "").strip()

            if not text:
                continue

            source_id = f"S{len(sources) + 1}"
            section_path = payload.get("section_path") or []
            section_path_text = (
                " > ".join(section_path)
                if section_path
                else payload.get("section_title", "")
            )

            context_blocks.append(
                f"""
[{source_id}]

Document: {payload.get('document_title', 'Unknown document')}
SET ID: {payload.get('set_id', 'Unknown')}
Version: {payload.get('version_number', 'Unknown')}
Effective date: {payload.get('effective_date', 'Unknown')}

Section: {payload.get('section_title', 'Unknown')}
Section hierarchy: {section_path_text}

Clinical evidence:
{text}
"""
            )

            sources.append(
                {
                    "source_id": source_id,
                    "document_name": payload.get("document_name"),
                    "document_title": payload.get("document_title"),
                    "set_id": payload.get("set_id"),
                    "version_number": payload.get("version_number"),
                    "effective_date": payload.get("effective_date"),
                    "section_title": payload.get("section_title"),
                    "section_path": section_path,
                    "chunk_id": payload.get("chunk_id"),
                    "reranker_score": round(reranker_score, 4),
                }
            )

        return "\n\n".join(context_blocks), sources

    @staticmethod
    def _validate_citations(answer: str, sources: list[dict]) -> dict:
        """Check that generated source IDs exist in the supplied context."""

        citation_groups = re.findall(
            r"\[\s*((?:S\d+)(?:\s*,\s*S\d+)*)\s*\]",
            answer,
            flags=re.IGNORECASE,
        )
        cited_ids = {
            citation.upper()
            for group in citation_groups
            for citation in re.findall(r"S\d+", group, flags=re.IGNORECASE)
        }
        available_ids = {
            source["source_id"].upper()
            for source in sources
            if source.get("source_id")
        }
        invalid_ids = cited_ids - available_ids

        if invalid_ids:
            status = "invalid"
        elif cited_ids:
            status = "valid"
        else:
            status = "no_citations"

        def sort_source_ids(source_ids):
            return sorted(source_ids, key=lambda source_id: int(source_id[1:]))

        return {
            "status": status,
            "cited_source_ids": sort_source_ids(cited_ids),
            "available_source_ids": sort_source_ids(available_ids),
            "invalid_source_ids": sort_source_ids(invalid_ids),
        }

    def answer(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
        document_filters: list[dict[str, str]] | None = None,
    ) -> dict:
        """Generate a grounded answer, optionally restricted to selected documents."""

        results = self.retrieve(
            query=query,
            top_k=top_k,
            candidate_k=candidate_k,
            document_filters=document_filters,
        )

        if not results:
            answer = self.ABSTENTION_MESSAGE
            return {
                "answer": answer,
                "sources": [],
                "citation_validation": self._validate_citations(answer, []),
            }

        context, sources = self._prepare_context(results)
        if not context:
            answer = self.ABSTENTION_MESSAGE
            return {
                "answer": answer,
                "sources": [],
                "citation_validation": self._validate_citations(answer, []),
            }

        generated_answer = self.llm.generate_grounded_answer(
            question=query,
            context=context,
        )
        citation_validation = self._validate_citations(
            answer=generated_answer,
            sources=sources,
        )

        return {
            "answer": generated_answer,
            "sources": sources,
            "citation_validation": citation_validation,
        }

    def close(self):
        """Release Qdrant and Groq client resources."""
        try:
            self.store.close()
        finally:
            self.llm.close()
