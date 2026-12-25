"""Conventional IGS [45] baseline compatibility wrapper.

Core implementation now lives in ``llm_igs.algorithms.igs.IGSAlgorithm``.
This module preserves the ``query(Pi, T, t, r, pruned, layout)`` helper while
fixing the original bugs (no eager OpenAI client instantiation on import,
proper ``pruned`` updates, O(1) path lookup, and clean concept labels).
"""

from __future__ import annotations

from typing import Optional, Set, Tuple

from llm_igs.algorithms.igs import IGSAlgorithm
from llm_igs.hierarchy import HPDFSTree
from llm_igs.oracle import Entity, OpenAIOracle, Oracle

DEFAULT_MODEL = "gpt-4o"


def query(
    Pi,
    T,
    t: str,
    r: str,
    pruned: Optional[Set[str]],
    layout: str,
    oracle: Optional[Oracle] = None,
    model: str = DEFAULT_MODEL,
    hpdfs: Optional[HPDFSTree] = None,
) -> Tuple[int, str, int]:
    """Run conventional HPDFS binary-search IGS on a base64-encoded image ``t``.

    Args:
        Pi: Heavy-path decomposition treelib.Tree.
        T: Hierarchy treelib.Tree.
        t: Base64-encoded image string.
        r: Starting root node ID.
        pruned: Optional initial set of pruned node IDs.
        layout: Image format/extension (e.g., 'jpg', 'jpeg', 'png').
        oracle: Optional pre-configured Oracle instance.
        model: LLM model name used if ``oracle`` is not provided.
        hpdfs: Optional pre-indexed ``HPDFSTree`` to avoid re-indexing on each call.

    Returns:
        Tuple of ``(rounds, target_node_id, total_tokens)``.
    """
    active_hpdfs = hpdfs or HPDFSTree(tree=T, path_tree=Pi)
    active_oracle = oracle or OpenAIOracle(model=model)
    mime = "jpeg" if layout.lower() in ("jpg", "jpeg") else layout.lower()
    entity = Entity(kind="image", image_base64=t, image_mime=mime)

    algo = IGSAlgorithm(hpdfs=active_hpdfs, oracle=active_oracle)
    result = algo.search(entity=entity, start_root=r, pruned=pruned)
    return result.rounds, result.target_node, result.tokens
