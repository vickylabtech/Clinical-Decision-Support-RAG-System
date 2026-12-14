from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.api.schemas import QueryRequest, QueryResponse, SampleQuestionsResponse
from app.api.security import require_api_key

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["Clinical RAG"])

SAMPLE_QUESTIONS = [
    "What are the contraindications of warfarin sodium?",
    "What are the contraindications of metformin?",
    "What are the important warnings and precautions for warfarin?",
]


@router.get("/sample-questions", response_model=SampleQuestionsResponse)
def get_sample_questions() -> SampleQuestionsResponse:
    return SampleQuestionsResponse(questions=SAMPLE_QUESTIONS)


@router.post(
    "/query",
    response_model=QueryResponse,
    dependencies=[Depends(require_api_key)],
)
def ask_question(payload: QueryRequest, request: Request) -> QueryResponse:
    """Route a question and execute the selected currently available workflow."""

    orchestrator = getattr(request.app.state, "query_orchestrator", None)

    if orchestrator is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The query service is not ready.",
        )

    try:
        result = orchestrator.answer(
            query=payload.question,
            top_k=payload.top_k,
            candidate_k=payload.candidate_k,
        )
        return QueryResponse.model_validate(result)

    except HTTPException:
        raise

    except Exception as error:
        logger.exception("Clinical query processing failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The query service could not complete the request. Check server logs.",
        ) from error
