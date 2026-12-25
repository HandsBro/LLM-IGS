"""Similarity-Based Upward Search (SuS) — Algorithms 1, 2, and 3 (Sections 4 & 5)."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Literal, Optional, Sequence, Set, Tuple

from ..hierarchy import Hierarchy
from ..oracle import Entity, Oracle
from ..similarity import SimilarityIndex
from ..utils import SearchResult


@dataclass(frozen=True)
class SuSConfig:
    """Configuration for SuS and its ablations (Paper Section 7.1 & EXP-3).

    Attributes:
        k: Similarity pruning threshold k for TBS(C, phi, k). Paper default is 10.
        fast_init_k: Candidate pool size for fast initialization.
        fast_init_mode:
            - ``"multiple_choice"``: Select a starting root from top-``fast_init_k``
              candidates via a multiple-choice oracle query, then verify with OV
              (matches the practical implementation in ``sus_img.py`` with fixes).
            - ``"sequential"``: Strictly follows Algorithm 3 by checking top-``fast_init_k``
              nodes sorted by similarity in descending order via OV until one passes.
        use_fast_init: Enable Fast Initialization (FI, Algorithm 3).
        use_layer_wise: Enable Layer-wise Upward Search (LW, Algorithm 2). When False,
            uses parent-based upward search (Algorithm 1).
        use_overlapping_verification: Enable Overlapping Verification (OV, Section 4).
        seed: Optional random seed for DAG path sampling in overlapping verification.
    """

    k: int = 10
    fast_init_k: int = 30
    fast_init_mode: Literal["multiple_choice", "sequential"] = "multiple_choice"
    use_fast_init: bool = True
    use_layer_wise: bool = True
    use_overlapping_verification: bool = True
    seed: Optional[int] = None


class SuSAlgorithm:
    """Similarity-Based Upward Search (SuS) for Interactive Graph Search.

    Implements:
    - Algorithm 1: Basic similarity-based upward search (``use_fast_init=False, use_layer_wise=False``)
    - Algorithm 2: Layer-wise upward search (``use_fast_init=False, use_layer_wise=True``)
    - Algorithm 3: Full SuS with Fast Initialization (``use_fast_init=True, use_layer_wise=True``)
    - Ablations from EXP-3 (Table 6): toggling FI, LW, and OV independently.
    """

    def __init__(
        self,
        hierarchy: Hierarchy,
        oracle: Oracle,
        similarity_index: SimilarityIndex,
        config: Optional[SuSConfig] = None,
    ) -> None:
        self.hierarchy = hierarchy
        self.oracle = oracle
        self.similarity_index = similarity_index
        self.config = config or SuSConfig()
        self._rng = random.Random(self.config.seed) if self.config.seed is not None else random.Random()

        # Cache unique clean concept labels for the full hierarchy so Fast Initialization
        # and TBS reuse precomputed embeddings without re-encoding.
        self._all_unique_labels: List[str] = list(
            dict.fromkeys(self.hierarchy.label_of(n) for n in self.hierarchy.nodes)
        )

    def precompute_embeddings(self) -> None:
        """Eagerly encode and cache all unique concept labels in the hierarchy."""
        self.similarity_index.precompute(self._all_unique_labels)

    def search(self, entity: Entity) -> SearchResult:
        """Identify the deepest target concept t_phi in H for ``entity``."""
        rounds = 0
        tokens = 0
        trace: List[str] = []

        # Step 1: Acquire raw categories (first impression) of phi from the oracle.
        raw_resp = self.oracle.get_raw_category(entity)
        raw_category = raw_resp.value
        rounds += 1
        tokens += raw_resp.tokens
        trace.append(f"raw_category={raw_category!r}")

        # Step 2: Fast Initialization (Algorithm 3) to narrow search to a subgraph.
        if self.config.use_fast_init:
            subroot, rounds, tokens = self._fast_initialize(
                entity=entity,
                raw_category=raw_category,
                rounds=rounds,
                tokens=tokens,
                trace=trace,
            )
        else:
            subroot = self.hierarchy.root
        trace.append(f"subroot={subroot}")

        # Step 3: Upward search within the subgraph rooted at ``subroot``.
        # Per Section 5.2, overlapping verification remains active even inside a subgraph.
        if self.config.use_layer_wise:
            target, rounds, tokens = self._layer_wise_search(
                entity=entity,
                raw_category=raw_category,
                subroot=subroot,
                rounds=rounds,
                tokens=tokens,
                trace=trace,
            )
        else:
            target, rounds, tokens = self._parent_upward_search(
                entity=entity,
                raw_category=raw_category,
                subroot=subroot,
                rounds=rounds,
                tokens=tokens,
                trace=trace,
            )

        return SearchResult(
            target_node=target,
            target_label=self.hierarchy.label_of(target),
            rounds=rounds,
            tokens=tokens,
            raw_category=raw_category,
            subroot=subroot,
            trace=trace,
        )

    def _verify_matching_nodes(
        self,
        entity: Entity,
        matching_nodes: Sequence[str],
        preferred_ancestor: Optional[str],
        pruned: Set[str],
        rounds: int,
        tokens: int,
        trace: List[str],
    ) -> Tuple[Optional[str], int, int]:
        """Run overlapping verification F(phi, q | pi(r, q)) across candidate synsets."""
        if not matching_nodes:
            return None, rounds, tokens

        if not self.config.use_overlapping_verification:
            chosen = matching_nodes[0]
            trace.append(f"accept_no_ov={chosen}")
            return chosen, rounds, tokens

        for node in matching_nodes:
            path = self.hierarchy.get_path_from_root(
                node,
                preferred_ancestor=preferred_ancestor,
                rng=self._rng,
            )
            path_labels = [self.hierarchy.label_of(n) for n in path]
            concept_label = self.hierarchy.label_of(node)

            ver_resp = self.oracle.verify_path(entity, concept_label, path_labels)
            rounds += 1
            tokens += ver_resp.tokens
            trace.append(f"ov({node})={'yes' if ver_resp.value else 'no'}")

            if ver_resp.value:
                return node, rounds, tokens
            pruned.add(node)

        return None, rounds, tokens

    def _fast_initialize(
        self,
        entity: Entity,
        raw_category: str,
        rounds: int,
        tokens: int,
        trace: List[str],
    ) -> Tuple[str, int, int]:
        """Select a verified starting subroot via similarity search (Section 5.2)."""
        top_label_scores = self.similarity_index.top_k(
            self._all_unique_labels,
            raw_category,
            self.config.fast_init_k,
        )
        if not top_label_scores:
            return self.hierarchy.root, rounds, tokens

        # Expand ranked labels to all matching nodes (preserving similarity order & overlaps).
        candidate_nodes: List[str] = []
        seen_nodes: Set[str] = set()
        for label, _ in top_label_scores:
            for node in self.hierarchy.nodes_with_label(label):
                if node not in seen_nodes:
                    seen_nodes.add(node)
                    candidate_nodes.append(node)

        if self.config.fast_init_mode == "sequential":
            # Exact Algorithm 3 (lines 2-8): verify top candidates in descending similarity order.
            pruned: Set[str] = set()
            for node in candidate_nodes[: self.config.fast_init_k]:
                verified, rounds, tokens = self._verify_matching_nodes(
                    entity=entity,
                    matching_nodes=[node],
                    preferred_ancestor=None,
                    pruned=pruned,
                    rounds=rounds,
                    tokens=tokens,
                    trace=trace,
                )
                if verified is not None:
                    return verified, rounds, tokens
            return self.hierarchy.root, rounds, tokens

        # Practical multiple-choice Fast Initialization: pick from top candidates, then OV.
        pruned_roots: Set[str] = set()
        while True:
            remaining_nodes = [n for n in candidate_nodes if n not in pruned_roots]
            if not remaining_nodes:
                return self.hierarchy.root, rounds, tokens

            remaining_labels = list(
                dict.fromkeys(self.hierarchy.label_of(n) for n in remaining_nodes)
            )
            mc_resp = self.oracle.multiple_choice_query(
                entity,
                remaining_labels,
                is_root_selection=True,
            )
            rounds += 1
            tokens += mc_resp.tokens
            trace.append(f"fi_choice={mc_resp.value!r}")

            if mc_resp.value is None:
                return self.hierarchy.root, rounds, tokens

            matching = self.hierarchy.nodes_with_label(mc_resp.value, allowed=remaining_nodes)
            if not matching:
                return self.hierarchy.root, rounds, tokens

            verified, rounds, tokens = self._verify_matching_nodes(
                entity=entity,
                matching_nodes=matching,
                preferred_ancestor=None,
                pruned=pruned_roots,
                rounds=rounds,
                tokens=tokens,
                trace=trace,
            )
            if verified is not None:
                return verified, rounds, tokens

    def _layer_wise_search(
        self,
        entity: Entity,
        raw_category: str,
        subroot: str,
        rounds: int,
        tokens: int,
        trace: List[str],
    ) -> Tuple[str, int, int]:
        """Algorithm 2: Layer-wise Upward Search on the subgraph rooted at ``subroot``."""
        if self.hierarchy.is_leaf(subroot):
            return subroot, rounds, tokens

        layers, levels = self.hierarchy.compute_layers(subroot)
        max_layer = levels[subroot]
        pruned: Set[str] = set()
        cnt = 1

        while cnt <= max_layer:
            candidates = [n for n in layers.get(cnt, ()) if n not in pruned]
            if not candidates:
                cnt += 1
                continue

            if candidates == [subroot]:
                return subroot, rounds, tokens

            unique_labels = list(dict.fromkeys(self.hierarchy.label_of(n) for n in candidates))
            top_pairs = self.similarity_index.top_k(unique_labels, raw_category, self.config.k)
            top_labels = [lbl for lbl, _ in top_pairs]

            mc_resp = self.oracle.multiple_choice_query(
                entity,
                top_labels,
                is_root_selection=False,
            )
            rounds += 1
            tokens += mc_resp.tokens
            trace.append(f"layer[{cnt}]_choice={mc_resp.value!r}")

            if mc_resp.value is None:
                cnt += 1
                continue

            matching = self.hierarchy.nodes_with_label(mc_resp.value, allowed=candidates)
            if not matching:
                cnt += 1
                continue

            verified, rounds, tokens = self._verify_matching_nodes(
                entity=entity,
                matching_nodes=matching,
                preferred_ancestor=subroot,
                pruned=pruned,
                rounds=rounds,
                tokens=tokens,
                trace=trace,
            )
            if verified is not None:
                return verified, rounds, tokens
            # Verification failed for all synsets with that label: stay on the same layer
            # (Algorithm 2 line 18: cnt <- cnt - 1 before next increment).

        return subroot, rounds, tokens

    def _parent_upward_search(
        self,
        entity: Entity,
        raw_category: str,
        subroot: str,
        rounds: int,
        tokens: int,
        trace: List[str],
    ) -> Tuple[str, int, int]:
        """Algorithm 1: Parent-based Upward Search (SuS-LW-Disabled)."""
        if self.hierarchy.is_leaf(subroot):
            return subroot, rounds, tokens

        subgraph_nodes = self.hierarchy.get_subgraph_nodes(subroot)
        candidate_set: Set[str] = set(self.hierarchy.get_leaf_nodes(subroot))
        visited: Set[str] = set()
        pruned: Set[str] = set()

        while candidate_set:
            active = [n for n in candidate_set if n not in pruned]
            if not active:
                break

            if active == [subroot]:
                return subroot, rounds, tokens

            unique_labels = list(dict.fromkeys(self.hierarchy.label_of(n) for n in active))
            top_pairs = self.similarity_index.top_k(unique_labels, raw_category, self.config.k)
            top_labels = [lbl for lbl, _ in top_pairs]
            top_label_set = set(top_labels)

            pruned_candidates = [n for n in active if self.hierarchy.label_of(n) in top_label_set]

            mc_resp = self.oracle.multiple_choice_query(
                entity,
                top_labels,
                is_root_selection=False,
            )
            rounds += 1
            tokens += mc_resp.tokens
            trace.append(f"upward_choice={mc_resp.value!r}")

            if mc_resp.value is None:
                candidate_set = self._expand_parents(
                    pruned_candidates,
                    visited=visited,
                    subgraph_nodes=subgraph_nodes,
                )
                continue

            matching = self.hierarchy.nodes_with_label(mc_resp.value, allowed=pruned_candidates)
            if not matching:
                candidate_set = self._expand_parents(
                    pruned_candidates,
                    visited=visited,
                    subgraph_nodes=subgraph_nodes,
                )
                continue

            verified, rounds, tokens = self._verify_matching_nodes(
                entity=entity,
                matching_nodes=matching,
                preferred_ancestor=subroot,
                pruned=pruned,
                rounds=rounds,
                tokens=tokens,
                trace=trace,
            )
            if verified is not None:
                return verified, rounds, tokens

            # Algorithm 1 line 16: C <- C \ {q}. If no candidates remain in C, move upward.
            candidate_set.difference_update(matching)
            if not (candidate_set - pruned):
                candidate_set = self._expand_parents(
                    pruned_candidates,
                    visited=visited,
                    subgraph_nodes=subgraph_nodes,
                )

        return subroot, rounds, tokens

    def _expand_parents(
        self,
        nodes: Sequence[str],
        visited: Set[str],
        subgraph_nodes: Set[str],
    ) -> Set[str]:
        next_candidates: Set[str] = set()
        for u in nodes:
            if u not in visited:
                visited.add(u)
                for parent in self.hierarchy.get_parents(u):
                    if parent in subgraph_nodes:
                        next_candidates.add(parent)
        return next_candidates
