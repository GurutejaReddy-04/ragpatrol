"""
Retrieval quality evaluation module.

Calculates deterministic set-based information retrieval (IR) metrics (Precision,
Recall, and harmonic F1) by comparing normalized retrieved chunk IDs against
curated ground-truth chunk IDs without fixed-length vector assumptions.
"""

import logging
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class RetrievalResult(BaseModel):
    """Evaluation result for a single question's retrieval pass."""

    precision: float = Field(default=0.0, ge=0.0, le=1.0)
    recall: float = Field(default=0.0, ge=0.0, le=1.0)
    f1: float = Field(default=0.0, ge=0.0, le=1.0)
    retrieved_count: int = Field(default=0, ge=0)
    ground_truth_count: int = Field(default=0, ge=0)
    matched_count: int = Field(default=0, ge=0)


def _normalize_id_set(ids: Sequence[Any]) -> set[str]:
    """Normalize chunk ID sequences into a set of non-empty stripped strings."""
    return {s for x in ids if x is not None and (s := str(x).strip())}


def compute_retrieval_metrics(
    retrieved_ids: Sequence[str],
    ground_truth_ids: Sequence[str],
) -> dict[str, float]:
    """
    Pure Python set math for Precision, Recall, and harmonic F1.

    :param retrieved_ids: List of chunk IDs returned by target system.
    :param ground_truth_ids: List of relevant ground truth chunk IDs.
    :return: Dictionary with precision, recall, and f1 scores.
    """
    result = RetrievalScorer().score(retrieved_ids, ground_truth_ids)
    return {
        "precision": result.precision,
        "recall": result.recall,
        "f1": result.f1,
    }


class RetrievalScorer:
    """
    Evaluates whether the RAG retrieval pipeline fetched the expected chunks.

    Uses pure set operations to handle variable chunk counts cleanly without
    fixed-length classification assumptions.
    """

    def __init__(self) -> None:
        logger.debug("Initialized RetrievalScorer.")

    def score(
        self,
        retrieved_chunk_ids: Sequence[str],
        ground_truth_chunk_ids: Sequence[str],
    ) -> RetrievalResult:
        """
        Compute precision, recall, and F1 across chunk ID sequences.

        :param retrieved_chunk_ids: Chunk IDs returned by the target API.
        :param ground_truth_chunk_ids: Curated relevant chunk IDs from testset.
        :return: Populated RetrievalResult DTO.
        """
        retrieved_set = _normalize_id_set(retrieved_chunk_ids)
        gt_set = _normalize_id_set(ground_truth_chunk_ids)

        if not gt_set:
            logger.warning("Empty ground truth chunk list provided to RetrievalScorer.")
            return RetrievalResult(
                precision=0.0,
                recall=0.0,
                f1=0.0,
                retrieved_count=len(retrieved_set),
                ground_truth_count=0,
                matched_count=0,
            )

        matched = retrieved_set & gt_set
        tp = len(matched)
        precision = tp / len(retrieved_set) if retrieved_set else 0.0
        recall = tp / len(gt_set) if gt_set else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        return RetrievalResult(
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1=round(f1, 4),
            retrieved_count=len(retrieved_set),
            ground_truth_count=len(gt_set),
            matched_count=tp,
        )
