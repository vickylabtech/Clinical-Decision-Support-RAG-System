from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import AsyncIterator

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, status

from app.api.routes.query import router as query_router
from app.api.schemas import HealthResponse
from app.pipeline.query_orchestrator import QueryOrchestrator
from app.retrieval.query_pipeline import QueryPipeline
from app.routing.query_router import QueryRouter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)


def load_catalogue_documents(catalogue_path: Path) -> list[dict]:
    """Load document records from the generated DailyMed catalogue."""

    if not catalogue_path.is_file():
        raise FileNotFoundError(
            f"Drug catalogue not found: {catalogue_path}"
        )

    with catalogue_path.open("r", encoding="utf-8") as file:
        catalogue = json.load(file)

    if not isinstance(catalogue, dict):
        raise ValueError("Invalid catalogue: expected a JSON object.")

    documents = catalogue.get("documents")
    if not isinstance(documents, list):
        raise ValueError(
            "Invalid catalogue: expected a documents list."
        )

    valid_documents = [
        document for document in documents if isinstance(document, dict)
    ]
    if not valid_documents:
        raise RuntimeError("No valid document records found in the catalogue.")

    return valid_documents


def extract_known_drug_names(documents: list[dict]) -> list[str]:
    """Extract unique ingredient names and active moieties from documents."""

    drug_names: dict[str, str] = {}

    for document in documents:
        ingredients = document.get("active_ingredients", [])
        if not isinstance(ingredients, list):
            continue

        for ingredient in ingredients:
            if not isinstance(ingredient, dict):
                continue

            ingredient_name = ingredient.get("ingredient_name")
            if isinstance(ingredient_name, str) and ingredient_name.strip():
                normalized_name = " ".join(ingredient_name.split())
                drug_names.setdefault(normalized_name.casefold(), normalized_name)

            active_moieties = ingredient.get("active_moieties", [])
            if not isinstance(active_moieties, list):
                continue

            for moiety in active_moieties:
                if not isinstance(moiety, dict):
                    continue

                moiety_name = moiety.get("name")
                if isinstance(moiety_name, str) and moiety_name.strip():
                    normalized_name = " ".join(moiety_name.split())
                    drug_names.setdefault(normalized_name.casefold(), normalized_name)

    if not drug_names:
        raise RuntimeError(
            "No drug names found in the document catalogue."
        )

    return sorted(drug_names.values(), key=str.casefold)


def load_known_drug_names(catalogue_path: Path) -> list[str]:
    """Compatibility helper: load catalogue drug names from a JSON path."""

    return extract_known_drug_names(
        load_catalogue_documents(catalogue_path)
    )

def validate_existing_qdrant_index(pipeline: QueryPipeline) -> int:
    """Fail startup clearly if the expected persistent local index is absent."""

    store = pipeline.store
    collection_name = store.collection_name

    # Do not create an empty collection silently. The existing RAG integration
    # workflow is expected to have populated this collection already.
    collection_info = store.client.get_collection(
        collection_name=collection_name
    )
    point_count = store.client.count(
        collection_name=collection_name,
        exact=True,
    ).count

    if point_count <= 0:
        raise RuntimeError(
            f"Qdrant collection '{collection_name}' exists but contains no points. "
            "Run the existing DailyMed ingestion workflow before starting the API."
        )

    logger.info(
        "Connected to Qdrant collection '%s' with %s points (vector size=%s).",
        collection_name,
        point_count,
        collection_info.config.params.vectors.size,
    )
    return point_count


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Load the existing RAG pipeline and routing components once at startup."""

    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is missing from the environment or .env file.")

    if not os.getenv("API_ACCESS_TOKEN"):
        raise RuntimeError(
            "API_ACCESS_TOKEN is missing. Add a private random token to .env."
        )

    pipeline: QueryPipeline | None = None

    try:
        logger.info("Initializing the existing Clinical RAG pipeline...")
        pipeline = QueryPipeline()
        indexed_points = validate_existing_qdrant_index(pipeline)

        # Load drug names and active moieties from the generated catalogue.
        catalogue_path = (
            PROJECT_ROOT
            / "data"
            / "processed"
            / "spl_document_catalog.json"
        )
        catalogue_documents = load_catalogue_documents(catalogue_path)
        known_drugs = extract_known_drug_names(catalogue_documents)

        logger.info(
            "Loaded %s unique drug names across %s catalogue documents.",
            len(known_drugs),
            len(catalogue_documents),
        )

        # Keep the router lightweight: it receives names but does not access
        # the catalogue, database, embedding model, or external APIs itself.
        query_router = QueryRouter(known_drugs=known_drugs)
        query_lock = Lock()
        orchestrator = QueryOrchestrator(
            pipeline=pipeline,
            router=query_router,
            query_lock=query_lock,
            catalogue_documents=catalogue_documents,
        )

        application.state.pipeline = pipeline
        application.state.query_router = query_router
        application.state.query_orchestrator = orchestrator
        application.state.query_lock = query_lock
        application.state.indexed_points = indexed_points
        application.state.ready = True

        logger.info("Clinical RAG API and query router are ready.")
        yield

    finally:
        application.state.ready = False
        if pipeline is not None:
            logger.info("Shutting down the Clinical RAG pipeline...")
            pipeline.close()
            logger.info("Clinical RAG pipeline resources released.")


app = FastAPI(
    title="Clinical Drug Information RAG API",
    description=(
        "API wrapper around the DailyMed SPL RAG pipeline with lightweight "
        "query routing. This educational demo is not a clinical decision maker."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

app.include_router(query_router)


@app.get("/", tags=["Health"])
def root() -> dict[str, str]:
    return {
        "service": "Clinical Drug Information RAG API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health(request: Request) -> HealthResponse:
    ready = bool(getattr(request.app.state, "ready", False))

    if not ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The RAG service is not ready.",
        )

    return HealthResponse(
        status="ok",
        ready=True,
        indexed_points=getattr(request.app.state, "indexed_points", None),
    )
