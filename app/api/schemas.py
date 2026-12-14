from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class QueryRequest(BaseModel):
    """Request body for a clinical drug-information question."""

    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=10)
    candidate_k: int = Field(default=20, ge=1, le=50)

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question cannot be blank.")
        return value

    @model_validator(mode="after")
    def validate_retrieval_limits(self):
        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be greater than or equal to top_k.")
        return self


class CitationValidation(BaseModel):
    status: str
    cited_source_ids: list[str] = Field(default_factory=list)
    available_source_ids: list[str] = Field(default_factory=list)
    invalid_source_ids: list[str] = Field(default_factory=list)


class Source(BaseModel):
    """Evidence metadata returned by the existing QueryPipeline."""

    model_config = ConfigDict(extra="allow")

    source_id: str
    document_name: str | None = None
    document_title: str | None = None
    set_id: str | None = None
    version_number: str | None = None
    effective_date: str | None = None
    section_title: str | None = None
    section_path: list[str] = Field(default_factory=list)
    chunk_id: str | None = None
    reranker_score: float | None = None
    text: str | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source] = Field(default_factory=list)
    citation_validation: CitationValidation


class HealthResponse(BaseModel):
    status: str
    ready: bool
    indexed_points: int | None = None


class SampleQuestionsResponse(BaseModel):
    questions: list[str]
