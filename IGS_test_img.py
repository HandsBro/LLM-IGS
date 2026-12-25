"""CLI runner for the conventional IGS [45] baseline on image datasets.

Usage:
    export OPENAI_API_KEY="sk-..."
    python IGS_test_img.py
    python IGS_test_img.py --images ./pics/papaya.jpg ./pics/beacon.jpg
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Optional, Sequence

from llm_igs import (
    Entity,
    HPDFSTree,
    OpenAIOracle,
    SearchResult,
    evaluate_results,
    find_image_paths,
)
from llm_igs.algorithms import IGSAlgorithm

DEFAULT_IMAGES = ["./pics/papaya.jpg", "./pics/beacon.jpg"]
DEFAULT_DATASET_DIR = "./dataset"
DEFAULT_DATASET_NAME = "imageNet"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run conventional HPDFS binary-search IGS [45] baseline on image queries."
    )
    parser.add_argument(
        "--dataset-dir",
        default=DEFAULT_DATASET_DIR,
        help="Directory containing *_hierarchy and *_path_tree pickles (default: ./dataset).",
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET_NAME,
        help="Dataset prefix (default: imageNet).",
    )
    parser.add_argument(
        "--images",
        nargs="+",
        default=None,
        help="Explicit list of image paths to classify.",
    )
    parser.add_argument(
        "--image-dir",
        default=None,
        help="Directory to recursively scan for images.",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o",
        help="LLM model name for the oracle (default: gpt-4o).",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="OpenAI-compatible API key (defaults to OPENAI_API_KEY env var).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible API base URL (defaults to OPENAI_BASE_URL env var).",
    )
    return parser.parse_args(argv)


def resolve_image_paths(args: argparse.Namespace) -> List[str]:
    if args.images:
        return list(args.images)
    if args.image_dir:
        discovered = find_image_paths(args.image_dir)
        return [p for paths in discovered.values() for p in paths]
    return list(DEFAULT_IMAGES)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise SystemExit(
            "Missing API key. Set OPENAI_API_KEY or pass --api-key before running."
        )

    dataset_dir = Path(args.dataset_dir)
    hpdfs = HPDFSTree.from_pickles(
        hierarchy_path=dataset_dir / f"{args.dataset}_hierarchy",
        path_tree_path=dataset_dir / f"{args.dataset}_path_tree",
    )
    oracle = OpenAIOracle(
        model=args.model,
        api_key=api_key,
        base_url=args.base_url,
    )
    algorithm = IGSAlgorithm(hpdfs=hpdfs, oracle=oracle)

    image_paths = resolve_image_paths(args)
    print(f"Total queries: {len(image_paths)}")

    results: List[SearchResult] = []
    ground_truths: List[str] = []
    errors: List[str] = []

    for img_path in image_paths:
        print(f"\nProcessing: {img_path}")
        try:
            entity = Entity.from_image(img_path)
            res = algorithm.search(entity)
            results.append(res)
            ground_truths.append(Path(img_path).stem)
            print(
                f"  -> target={res.target_node} ({res.target_label}), "
                f"rounds={res.rounds}, tokens={res.tokens}"
            )
        except Exception as exc:
            print(f"  -> Error processing {img_path}: {exc}")
            errors.append(img_path)

    summary = evaluate_results(results, ground_truths, errors)
    print("\n=== Summary ===")
    print(f"Predictions  : {[r.target_node for r in results]}")
    print(f"Ground truth : {ground_truths}")
    print(f"Accuracy     : {summary.accuracy * 100:.2f}% ({summary.succeeded}/{summary.total} succeeded)")
    print(f"Avg rounds   : {summary.avg_rounds:.2f}")
    print(f"Avg tokens   : {summary.avg_tokens:.2f}")
    if errors:
        print(f"Errors       : {errors}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
