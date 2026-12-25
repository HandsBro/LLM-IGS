"""Conventional Interactive Graph Search (IGS) baseline via HPDFS binary search [45]."""

from __future__ import annotations

from typing import List, Optional, Set, Tuple

from ..hierarchy import HPDFSTree, format_concept_label
from ..oracle import Entity, Oracle
from ..utils import SearchResult


class IGSAlgorithm:
    """Heavy-path decomposition binary search IGS [45] adapted for an LLM oracle.

    Fixes key bugs in the original ``IGS_img.py`` implementation:
    - Uses O(1) heavy-path and precomputed subtree-size lookups via ``HPDFSTree``.
    - Starts binary search at index 1 since ``pi[0]`` is already known to be reachable.
    - Adds rejected ('no') nodes to ``pruned`` so the heavy child ``pi[idx + 1]`` is
      never re-queried (eliminating duplicate queries and noisy-oracle infinite loops).
    - Removes phantom ``q_count += 1`` when reaching a single-node leaf path.
    - Queries human-readable concept labels instead of raw synset IDs.
    """

    def __init__(self, hpdfs: HPDFSTree, oracle: Oracle) -> None:
        self.hpdfs = hpdfs
        self.oracle = oracle

    def search(
        self,
        entity: Entity,
        start_root: Optional[str] = None,
        pruned: Optional[Set[str]] = None,
    ) -> SearchResult:
        root = start_root or self.hpdfs.root
        pruned_set: Set[str] = set(pruned) if pruned is not None else set()
        rounds = 0
        tokens = 0
        trace: List[str] = []

        path = self.hpdfs.heavy_path_of(root)
        # If start_root is in the middle of a path, slice from start_root downward.
        if root in path:
            path = path[path.index(root) :]

        current = path[0]
        visited_roots: Set[str] = {current}

        while True:
            if len(path) == 1:
                current = path[0]
                trace.append(f"leaf={current}")
                break

            current, c_rounds, c_tokens = self._binary_search_path(
                path=path,
                entity=entity,
                pruned=pruned_set,
                trace=trace,
            )
            rounds += c_rounds
            tokens += c_tokens

            next_child: Optional[str] = None
            for child_id in self.hpdfs.sorted_children(current):
                if child_id in pruned_set or child_id in visited_roots:
                    continue

                resp = self.oracle.reachability_query(entity, format_concept_label(child_id))
                rounds += 1
                tokens += resp.tokens
                trace.append(f"child({child_id})={'yes' if resp.value else 'no'}")

                if resp.value:
                    next_child = child_id
                    break
                pruned_set.add(child_id)

            if next_child is None:
                break

            visited_roots.add(next_child)
            full_path = self.hpdfs.heavy_path_of(next_child)
            path = full_path[full_path.index(next_child) :] if next_child in full_path else [next_child]

        return SearchResult(
            target_node=current,
            target_label=format_concept_label(current),
            rounds=rounds,
            tokens=tokens,
            trace=trace,
        )

    def _binary_search_path(
        self,
        path: List[str],
        entity: Entity,
        pruned: Set[str],
        trace: List[str],
    ) -> Tuple[str, int, int]:
        """Binary search along heavy path ``path`` where ``path[0]`` is already reachable."""
        low = 1
        high = len(path) - 1
        last_yes = path[0]
        rounds = 0
        tokens = 0

        while low <= high:
            mid = (low + high) // 2
            qn = path[mid]

            if qn in pruned:
                is_reachable = False
            else:
                resp = self.oracle.reachability_query(entity, format_concept_label(qn))
                rounds += 1
                tokens += resp.tokens
                is_reachable = resp.value
                trace.append(f"bsearch({qn})={'yes' if is_reachable else 'no'}")
                if not is_reachable:
                    pruned.add(qn)

            if is_reachable:
                last_yes = qn
                low = mid + 1
            else:
                high = mid - 1

        return last_yes, rounds, tokens
