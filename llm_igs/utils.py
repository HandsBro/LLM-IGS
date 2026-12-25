"""Shared data structures, file discovery, and evaluation utilities."""

from __future__ import annotations

import fnmatch
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .hierarchy import format_concept_label, normalize_label


@dataclass
class SearchResult:
    """Output and diagnostics of an interactive graph search run."""

    target_node: str
    target_label: str
    rounds: int
    tokens: int
    raw_category: Optional[str] = None
    subroot: Optional[str] = None
    trace: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class EvaluationSummary:
    """Aggregate metrics defined in Paper Section 7.1."""

    total: int
    succeeded: int
    failed: int
    accuracy: float
    avg_rounds: float
    avg_tokens: float


def find_image_paths(
    folder_path: str | Path,
    patterns: Sequence[str] = ("*.jpg", "*.jpeg", "*.png", "*.gif", "*.webp"),
) -> Dict[str, List[str]]:
    """Recursively discover image files grouped by lowercase file extension."""
    image_paths_dict: Dict[str, List[str]] = {}
    for pattern in patterns:
        _, ext = os.path.splitext(pattern)
        image_paths_dict[ext.lstrip(".").lower()] = []

    for root, _, files in os.walk(folder_path):
        for filename in sorted(files):
            lower_name = filename.lower()
            for pattern in patterns:
                if fnmatch.fnmatch(lower_name, pattern.lower()):
                    _, ext = os.path.splitext(pattern)
                    image_paths_dict[ext.lstrip(".").lower()].append(
                        os.path.join(root, filename)
                    )
                    break

    return image_paths_dict


def is_prediction_correct(predicted_node_or_label: str, ground_truth: str) -> bool:
    """Compare a predicted node/label against a ground-truth node or label."""
    if predicted_node_or_label == ground_truth:
        return True
    return normalize_label(format_concept_label(predicted_node_or_label)) == normalize_label(
        format_concept_label(ground_truth)
    )


def evaluate_results(
    results: Sequence[SearchResult],
    ground_truths: Sequence[str],
    errors: Sequence[str] = (),
) -> EvaluationSummary:
    """Compute accuracy, average rounds, and average tokens safely (no zero-division)."""
    if len(results) != len(ground_truths):
        raise ValueError(
            f"Length mismatch: {len(results)} results vs {len(ground_truths)} ground truths."
        )

    succeeded = len(results)
    failed = len(errors)
    total = succeeded + failed

    if succeeded == 0:
        return EvaluationSummary(
            total=total,
            succeeded=0,
            failed=failed,
            accuracy=0.0,
            avg_rounds=0.0,
            avg_tokens=0.0,
        )

    correct = sum(
        1
        for res, gt in zip(results, ground_truths)
        if is_prediction_correct(res.target_node, gt)
        or is_prediction_correct(res.target_label, gt)
    )
    return EvaluationSummary(
        total=total,
        succeeded=succeeded,
        failed=failed,
        accuracy=correct / total if total > 0 else 0.0,
        avg_rounds=sum(r.rounds for r in results) / succeeded,
        avg_tokens=sum(r.tokens for r in results) / succeeded,
    )
