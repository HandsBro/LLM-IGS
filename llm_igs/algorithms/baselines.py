"""Additional baseline algorithms evaluated in Paper Section 7.1 (TopDown, GSS)."""

from __future__ import annotations

from typing import List, Set

from ..hierarchy import Hierarchy
from ..oracle import Entity, Oracle
from ..similarity import SimilarityIndex
from ..utils import SearchResult


class TopDownAlgorithm:
    """Naive TopDown search using multiple-choice queries on children (Section 1 & 7.1)."""

    def __init__(self, hierarchy: Hierarchy, oracle: Oracle) -> None:
        self.hierarchy = hierarchy
        self.oracle = oracle

    def search(self, entity: Entity) -> SearchResult:
        curr = self.hierarchy.root
        rounds = 0
        tokens = 0
        trace: List[str] = [f"start={curr}"]
        visited: Set[str] = {curr}

        while True:
            children = [c for c in self.hierarchy.get_children(curr) if c not in visited]
            if not children:
                break

            child_labels = list(dict.fromkeys(self.hierarchy.label_of(c) for c in children))
            resp = self.oracle.multiple_choice_query(entity, child_labels, is_root_selection=False)
            rounds += 1
            tokens += resp.tokens
            trace.append(f"topdown({curr})={resp.value!r}")

            if resp.value is None:
                break

            matching = self.hierarchy.nodes_with_label(resp.value, allowed=children)
            if not matching:
                break

            curr = matching[0]
            visited.add(curr)

        return SearchResult(
            target_node=curr,
            target_label=self.hierarchy.label_of(curr),
            rounds=rounds,
            tokens=tokens,
            trace=trace,
        )


class GSSAlgorithm:
    """Global Similarity Search (GSS) baseline (Section 7.1).

    Obtains raw categories from the LLM oracle and directly returns the node in V
    with the highest semantic similarity score.
    """

    def __init__(
        self,
        hierarchy: Hierarchy,
        oracle: Oracle,
        similarity_index: SimilarityIndex,
    ) -> None:
        self.hierarchy = hierarchy
        self.oracle = oracle
        self.similarity_index = similarity_index
        self._all_unique_labels: List[str] = list(
            dict.fromkeys(self.hierarchy.label_of(n) for n in self.hierarchy.nodes)
        )

    def search(self, entity: Entity) -> SearchResult:
        raw_resp = self.oracle.get_raw_category(entity)
        raw_category = raw_resp.value
        top = self.similarity_index.top_k(self._all_unique_labels, raw_category, k=1)

        if top:
            top_label = top[0][0]
            matching = self.hierarchy.nodes_with_label(top_label)
            target = matching[0] if matching else self.hierarchy.root
        else:
            target = self.hierarchy.root

        return SearchResult(
            target_node=target,
            target_label=self.hierarchy.label_of(target),
            rounds=1,
            tokens=raw_resp.tokens,
            raw_category=raw_category,
            trace=[f"raw_category={raw_category!r}", f"gss={target}"],
        )
