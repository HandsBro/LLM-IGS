"""CLI runner for Similarity-Based Upward Search (SuS) and baselines on image datasets.

Usage:
    export OPENAI_API_KEY="sk-..."
    python sus_img.py
    python sus_img.py --k 10 --fast-init-mode sequential --images ./pics/papaya.jpg ./pics/beacon.jpg
    python sus_img.py --no-fi  # Ablation: SuS-FI-Disabled (Algorithm 2)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Optional, Sequence

from llm_igs import (
    Entity,
    Hierarchy,
    OpenAIOracle,
    SearchResult,
    SimilarityIndex,
    evaluate_results,
    find_image_paths,
)
from llm_igs.algorithms import GSSAlgorithm, SuSAlgorithm, SuSConfig, TopDownAlgorithm

DEFAULT_IMAGES = ["./pics/papaya.jpg", "./pics/beacon.jpg"]
DEFAULT_DATASET = "./dataset/imageNet.json"
DEFAULT_ROOT = "entity.n.01"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SuS (Similarity-Based Upward Search) or baselines on image queries."
    )
    parser.add_argument(
        "--method",
        choices=("sus", "topdown", "gss"),
        default="sus",
        help="Search algorithm to run (default: sus).",
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help="Path to hierarchy JSON file (default: ./dataset/imageNet.json).",
    )
    parser.add_argument(
        "--root",
        default=DEFAULT_ROOT,
        help="Root node ID of the hierarchy (default: entity.n.01).",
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
        help="Directory to recursively scan for images (overrides default sample images).",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o",
        help="LLM model name for the oracle (default: gpt-4o).",
    )
    parser.add_argument(
        "--embed-model",
        default="all-MiniLM-L6-v2",
        help="SentenceTransformer model name for TBS (default: all-MiniLM-L6-v2).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="Similarity pruning threshold k for TBS(C, phi, k) (paper default: 10).",
    )
    parser.add_argument(
        "--fast-init-k",
        type=int,
        default=30,
        help="Candidate pool size for Fast Initialization (default: 30).",
    )
    parser.add_argument(
        "--fast-init-mode",
        choices=("multiple_choice", "sequential"),
        default="multiple_choice",
        help="Fast initialization mode: 'multiple_choice' or exact Algorithm 3 'sequential'.",
    )
    parser.add_argument(
        "--no-fi",
        action="store_true",
        help="Disable Fast Initialization (SuS-FI-Disabled / Algorithm 2).",
    )
    parser.add_argument(
        "--no-lw",
        action="store_true",
        help="Disable Layer-wise Upward Search (SuS-LW-Disabled / Algorithm 1).",
    )
    parser.add_argument(
        "--no-ov",
        action="store_true",
        help="Disable Overlapping Verification (SuS-OV-Disabled).",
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
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for DAG path sampling.",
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

    hierarchy = Hierarchy.from_json(args.dataset, root=args.root)
    print(f"# Nodes: {hierarchy.num_nodes}, # Edges: {hierarchy.num_edges}")

    oracle = OpenAIOracle(
        model=args.model,
        api_key=api_key,
        base_url=args.base_url,
    )

    if args.method == "sus":
        similarity_index = SimilarityIndex(model_name=args.embed_model)
        config = SuSConfig(
            k=args.k,
            fast_init_k=args.fast_init_k,
            fast_init_mode=args.fast_init_mode,
            use_fast_init=not args.no_fi,
            use_layer_wise=not args.no_lw,
            use_overlapping_verification=not args.no_ov,
            seed=args.seed,
        )
        algorithm = SuSAlgorithm(
            hierarchy=hierarchy,
            oracle=oracle,
            similarity_index=similarity_index,
            config=config,
        )
        algorithm.precompute_embeddings()
    elif args.method == "gss":
        similarity_index = SimilarityIndex(model_name=args.embed_model)
        algorithm = GSSAlgorithm(
            hierarchy=hierarchy,
            oracle=oracle,
            similarity_index=similarity_index,
        )
    else:
        algorithm = TopDownAlgorithm(hierarchy=hierarchy, oracle=oracle)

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
                f"subroot={res.subroot}, rounds={res.rounds}, tokens={res.tokens}"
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
