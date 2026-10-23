"""
Target API Response and Query contracts (Pydantic v2).

Defines normalized Data Transfer Objects (DTOs) representing the evaluation
harness interface, alongside client adapters mapping vendor-specific schemas
(such as CiteBase's citation sources) into standardized representations.
"""

import logging
import math
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from harness.exceptions import RAGResponseError

logger = logging.getLogger(__name__)


class RetrievedChunk(BaseModel):
    """
    Normalized DTO for a single retrieved knowledge chunk.

    Decouples downstream evaluation scorers (retrieval precision/recall, faithfulness)
    from application-specific chunk data structures.
    """

    model_config = ConfigDict(extra="ignore")

    chunk_id: str = Field(..., description="Unique identifier of the chunk within the knowledge base.")
    text: str = Field(default="", description="Textual content of the chunk used during generation.")
    source_doc: str = Field(..., description="Source document file name or reference identifier.")
    score: float | None = Field(default=None, description="Similarity or reranking relevance score.")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Arbitrary metadata preserved from the target system."
    )


class RAGResponse(BaseModel):
    """
    Normalized DTO for the complete response received from the target RAG system.
    """

    model_config = ConfigDict(extra="ignore")

    answer: str = Field(..., description="Synthesized answer produced by the RAG system.")
    retrieved_chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="List of normalized retrieved context chunks supporting the answer.",
    )
    latency_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="End-to-end wall-clock latency in milliseconds.",
    )
    retrieval_mode: str | None = Field(
        default=None,
        description="Retrieval pipeline mode (e.g., local_document, web_fallback, blended, cached).",
    )
    raw_response: dict[str, Any] | None = Field(
        default=None,
        description="Raw JSON payload received from target API for audit and diagnostic traces.",
    )


class RAGQueryRequest(BaseModel):
    """
    Standard request payload dispatched by the evaluation harness runner.
    """

    model_config = ConfigDict(extra="ignore")

    question: str = Field(..., min_length=1, description="Question submitted to the target RAG system.")
    collection_name: str | None = Field(
        default=None,
        description="Target tenant or knowledge collection identifier.",
    )
    filters: dict[str, Any] | None = Field(
        default=None,
        description="Optional metadata filtering constraints applied during retrieval.",
    )
    extra_params: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional vendor-specific query parameters forwarded to the API.",
    )


# --- CiteBase specific source reference schema ---


class CiteBaseSourceReference(BaseModel):
    """Schema mirroring CiteBase's internal SourceReference model."""

    model_config = ConfigDict(extra="ignore")

    page: int = 1
    source: str
    score: float = 0.0
    source_type: str = "document"
    url: str | None = None
    provider: str | None = None
    collection_name: str | None = None
    section: str | None = "General"
    breadcrumb: str | None = "General"
    doc_title: str | None = None
    category: str | None = "uncategorized"
    upload_date: str | None = None
    chunk_id: str | None = None
    rerank_score: float | None = None
    retrieval_channels: list[str] | None = None
    text: str | None = None
    content: str | None = None
    snippet: str | None = None


class CiteBaseQueryResponse(BaseModel):
    """Schema mirroring CiteBase's internal QueryResponse model."""

    model_config = ConfigDict(extra="ignore")

    answer: str
    retrieval_mode: str = "local_document"
    fallback_triggered: bool = False
    sources: list[CiteBaseSourceReference] = Field(default_factory=list)
    cached: bool = False


# --- Normalization Helpers & Adapters ---


def _coerce_finite_float(value: Any, field_name: str) -> float:
    """Cast a numeric value to float and reject booleans or non-finite values."""
    if isinstance(value, bool):
        raise ValueError(f"Field '{field_name}' must be a finite number, got bool")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Field '{field_name}' must be a finite number, got {value!r}")
    return number


def _coerce_int(value: Any, field_name: str) -> int:
    """Cast a numeric value to int and reject booleans or non-finite floats."""
    if isinstance(value, bool):
        raise ValueError(f"Field '{field_name}' must be an integer, got bool")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Field '{field_name}' must be an integer, got {value!r}")
    return int(value)


def _coerce_metadata(value: Any) -> dict[str, Any]:
    """Return a dict for chunk metadata when dict or null, otherwise raise TypeError."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    raise TypeError(f"Field 'metadata' must be a dict or null, got {type(value).__name__}")


def _coerce_answer_text(raw_payload: dict[str, Any], keys: tuple[str, ...]) -> str:
    """Resolve an answer string from candidate keys, rejecting non-string values cleanly."""
    for key in keys:
        if key in raw_payload:
            val = raw_payload[key]
            if val is None:
                continue
            if not isinstance(val, str):
                raise TypeError(f"Field '{key}' must be a string or null, got {type(val).__name__}")
            return val
    return ""


def _coerce_str_field(value: Any, field_name: str, default: str) -> str:
    """Return a string field when str or missing/null, rejecting non-string values."""
    if value is None:
        return default
    if isinstance(value, str):
        return value
    raise TypeError(f"Field '{field_name}' must be a string or null, got {type(value).__name__}")


def _wrap_validation_errors(
    raw_payload: dict[str, Any],
    context: str,
    builder: Callable[[], RAGResponse],
) -> RAGResponse:
    """Execute response normalization and wrap numeric/schema validation errors into RAGResponseError."""
    try:
        return builder()
    except (ValueError, TypeError, ValidationError) as e:
        logger.error("%s validation failed: %s", context, e)
        raise RAGResponseError(
            message=f"{context} validation failed: {e}",
            status_code=200,
            response_body=str(raw_payload)[:500],
        ) from e


def normalize_citebase_response(raw_payload: dict[str, Any], latency_ms: float = 0.0) -> RAGResponse:
    """
    Map CiteBase's citation sources into normalized RetrievedChunk and RAGResponse DTOs.

    CiteBase returns citations in a `sources` array with optional chunk_id, page,
    rerank_score, and source doc path. If genuine passage text is provided (via `text`,
    `content`, or `snippet`), it is preserved in `RetrievedChunk.text`. If the API response
    contains citation metadata only, `text` is left empty and tagged `is_citation_metadata_only: True`
    so downstream faithfulness scorers do not evaluate metadata as if it were passage text.
    """
    if not isinstance(raw_payload, dict):
        raise RAGResponseError(
            message=f"CiteBase response payload must be a JSON object, got {type(raw_payload).__name__}",
            status_code=200,
            response_body=str(raw_payload)[:500],
        )

    def _build() -> RAGResponse:
        citebase_data = CiteBaseQueryResponse.model_validate(raw_payload)
        effective_latency = _coerce_finite_float(latency_ms, "latency_ms")

        normalized_chunks: list[RetrievedChunk] = []
        for idx, s in enumerate(citebase_data.sources):
            # Resolve best-available chunk ID: prioritize doc_{col}_chunk_{page} format
            if s.chunk_id and s.chunk_id.startswith("doc_"):
                cid = s.chunk_id
            elif s.collection_name and s.page:
                cid = f"doc_{s.collection_name}_chunk_{s.page}"
            elif s.source_type == "web":
                cid = f"doc_{s.collection_name or 'web'}_chunk_ood"
            elif s.chunk_id:
                cid = s.chunk_id
            else:
                cid = f"{s.source}_p{s.page}_c{idx}"

            raw_score = s.rerank_score if s.rerank_score is not None else s.score
            score = _coerce_finite_float(raw_score, "score")

            # Resolve genuine passage text if provided by the target API
            candidates = [s.text, s.content, s.snippet]
            text_content = next((c.strip() for c in candidates if isinstance(c, str) and c.strip()), "")
            has_passage_text = bool(text_content)

            chunk = RetrievedChunk(
                chunk_id=cid,
                text=text_content,
                source_doc=s.doc_title or s.source,
                score=score,
                metadata={
                    "raw_chunk_id": s.chunk_id,
                    "page": s.page,
                    "source_type": s.source_type,
                    "collection_name": s.collection_name,
                    "section": s.section,
                    "breadcrumb": s.breadcrumb,
                    "retrieval_channels": s.retrieval_channels or [],
                    "is_citation_metadata_only": not has_passage_text,
                },
            )
            normalized_chunks.append(chunk)

        return RAGResponse(
            answer=citebase_data.answer,
            retrieved_chunks=normalized_chunks,
            latency_ms=effective_latency,
            retrieval_mode=citebase_data.retrieval_mode,
            raw_response=raw_payload,
        )

    return _wrap_validation_errors(raw_payload, "CiteBase response schema", _build)


def normalize_stub_response(raw_payload: dict[str, Any], latency_ms: float = 0.0) -> RAGResponse:
    """
    Map the fake RAG API stub format into canonical RAGResponse and RetrievedChunk DTOs.

    The stub uses:
      - answer_text (maps to answer)
      - sources: list of {doc: str, page: int, content: str} (maps to retrieved_chunks)
      - response_time_ms: float (maps to latency_ms)
    """
    if not isinstance(raw_payload, dict):
        raise RAGResponseError(
            message=f"Stub adapter response payload must be a JSON object, got {type(raw_payload).__name__}",
            status_code=200,
            response_body=str(raw_payload)[:500],
        )

    # Validate that payload has at least one expected stub field
    if "answer_text" not in raw_payload and "sources" not in raw_payload:
        logger.warning(
            "Stub adapter received payload with neither 'answer_text' nor 'sources'. Schema mismatch suspected."
        )
        raise RAGResponseError(
            message=(
                "Stub adapter received unrecognized payload schema — expected 'answer_text' and/or 'sources' fields."
            ),
            status_code=200,
            response_body=str(raw_payload)[:500],
        )

    raw_sources = raw_payload.get("sources")
    if raw_sources is None:
        raw_sources = []
    elif not isinstance(raw_sources, list):
        raise RAGResponseError(
            message=f"Stub adapter 'sources' field must be a list, got {type(raw_sources).__name__}",
            status_code=200,
            response_body=str(raw_payload)[:500],
        )

    def _build() -> RAGResponse:
        answer = _coerce_answer_text(raw_payload, ("answer_text", "answer"))
        # Use response_time_ms from payload if present, otherwise fall back to measured latency_ms
        payload_latency = raw_payload.get("response_time_ms")
        effective_latency = (
            _coerce_finite_float(payload_latency, "response_time_ms")
            if payload_latency is not None
            else _coerce_finite_float(latency_ms, "latency_ms")
        )

        normalized_chunks: list[RetrievedChunk] = []
        for idx, s in enumerate(raw_sources):
            if isinstance(s, dict):
                doc = _coerce_str_field(s.get("doc"), "doc", f"doc_{idx}")
                page = _coerce_int(s.get("page", 1), "page")
                content = _coerce_str_field(s.get("content"), "content", "")
                raw_score = s.get("score")
                score = _coerce_finite_float(raw_score, "score") if raw_score is not None else 1.0

                # Normalize chunk_id to doc_<doc>_chunk_<page>
                clean_doc = doc.removeprefix("doc_")
                chunk_id = f"doc_{clean_doc}_chunk_{page}"

                normalized_chunks.append(
                    RetrievedChunk(
                        chunk_id=chunk_id,
                        text=content,
                        source_doc=doc,
                        score=score,
                        metadata={"doc": doc, "page": page, "adapter": "stub"},
                    )
                )
            elif isinstance(s, str):
                normalized_chunks.append(
                    RetrievedChunk(
                        chunk_id=s,
                        text=s,
                        source_doc="unknown",
                        metadata={"adapter": "stub"},
                    )
                )
            else:
                raise TypeError(f"Stub adapter 'sources[{idx}]' must be an object or string, got {type(s).__name__}")

        return RAGResponse(
            answer=answer,
            retrieved_chunks=normalized_chunks,
            latency_ms=round(effective_latency, 2),
            retrieval_mode="stub_direct",
            raw_response=raw_payload,
        )

    return _wrap_validation_errors(raw_payload, "Stub response schema", _build)


def normalize_target_response(
    raw_payload: dict[str, Any],
    latency_ms: float = 0.0,
    adapter: str = "auto",
) -> RAGResponse:
    """
    Dispatch and normalize raw response dictionary into canonical RAGResponse DTO.

    Supports:
      - adapter="stub" or auto-detection if payload contains "answer_text"
      - adapter="citebase" or auto-detection if payload contains "sources" with CiteBase schema
      - canonical schema with "retrieved_chunks"
    """
    if not isinstance(raw_payload, dict):
        raise RAGResponseError(
            message=f"Target API response payload must be a JSON object, got {type(raw_payload).__name__}",
            status_code=200,
            response_body=str(raw_payload)[:500],
        )

    # 1. Explicit or auto-detected stub adapter
    if adapter == "stub" or (adapter == "auto" and "answer_text" in raw_payload):
        return normalize_stub_response(raw_payload, latency_ms=latency_ms)

    # 2. Explicit CiteBase adapter or auto-detection
    if adapter == "citebase" or (adapter == "auto" and "sources" in raw_payload and "answer" in raw_payload):
        return normalize_citebase_response(raw_payload, latency_ms=latency_ms)

    # 3. Disambiguate if payload contains 'sources' without 'answer'
    if "sources" in raw_payload:
        first_src = (
            raw_payload["sources"][0] if isinstance(raw_payload["sources"], list) and raw_payload["sources"] else {}
        )
        if isinstance(first_src, dict) and "content" in first_src:
            return normalize_stub_response(raw_payload, latency_ms=latency_ms)
        return normalize_citebase_response(raw_payload, latency_ms=latency_ms)

    # 4. Standard / canonical contract schema
    if "answer" not in raw_payload and "retrieved_chunks" not in raw_payload:
        raise RAGResponseError(
            message=("Canonical target response schema mismatch — expected 'answer' and/or 'retrieved_chunks' fields."),
            status_code=200,
            response_body=str(raw_payload)[:500],
        )

    raw_chunks = raw_payload.get("retrieved_chunks")
    if raw_chunks is None:
        raw_chunks = []
    elif not isinstance(raw_chunks, list):
        raise RAGResponseError(
            message=f"Canonical 'retrieved_chunks' field must be a list, got {type(raw_chunks).__name__}",
            status_code=200,
            response_body=str(raw_payload)[:500],
        )

    def _build() -> RAGResponse:
        answer = _coerce_answer_text(raw_payload, ("answer",))
        effective_latency = _coerce_finite_float(latency_ms, "latency_ms")
        normalized_chunks: list[RetrievedChunk] = []

        for idx, rc in enumerate(raw_chunks):
            if isinstance(rc, dict):
                raw_score = rc.get("score")
                score = _coerce_finite_float(raw_score, "score") if raw_score is not None else None
                normalized_chunks.append(
                    RetrievedChunk(
                        chunk_id=_coerce_str_field(rc.get("chunk_id"), "chunk_id", ""),
                        text=_coerce_str_field(rc.get("text"), "text", ""),
                        source_doc=_coerce_str_field(rc.get("source_doc"), "source_doc", "unknown"),
                        score=score,
                        metadata=_coerce_metadata(rc.get("metadata")),
                    )
                )
            elif isinstance(rc, str):
                # Support plain string chunk IDs for compatibility with minimal canonical payloads
                normalized_chunks.append(
                    RetrievedChunk(
                        chunk_id=rc,
                        text=rc,
                        source_doc="unknown",
                    )
                )
            else:
                raise TypeError(
                    f"Canonical 'retrieved_chunks[{idx}]' must be an object or string, got {type(rc).__name__}"
                )

        return RAGResponse(
            answer=answer,
            retrieved_chunks=normalized_chunks,
            latency_ms=effective_latency,
            retrieval_mode=raw_payload.get("retrieval_mode"),
            raw_response=raw_payload,
        )

    return _wrap_validation_errors(raw_payload, "Canonical response schema", _build)
