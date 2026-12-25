"""Classification hierarchy (DAG) and HPDFS tree representations."""

from __future__ import annotations

import json
import pickle
import random
import re
from collections import deque
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

_WORDNET_SYNSET_RE = re.compile(r"\.[nvars]\.\d+$")


def format_concept_label(node_id: str) -> str:
    """Convert a hierarchy node identifier into a clean human-readable concept label.

    Strips WordNet synset suffixes (e.g., ``edible_fruit.n.01`` -> ``edible fruit``)
    while leaving non-WordNet concept names (e.g., Amazon categories or names
    containing dots like ``U.S.A.``) intact.
    """
    cleaned = _WORDNET_SYNSET_RE.sub("", node_id.strip())
    return cleaned.replace("_", " ").strip()


def normalize_label(label: str) -> str:
    """Normalize a concept label for case- and underscore-insensitive comparison."""
    return re.sub(r"\s+", " ", label.replace("_", " ").strip().lower())


class Hierarchy:
    """Single-rooted directed acyclic graph (DAG) classification hierarchy H = G(V, E).

    Directed edge e(u, v) means concept v is a sub-concept (more specific) of u.
    - N_out(u) = children[u]
    - N_in(u) = parents[u]
    """

    def __init__(
        self,
        adjacency: Dict[str, Sequence[str]],
        root: Optional[str] = None,
    ) -> None:
        self.children: Dict[str, List[str]] = {}
        self.parents: Dict[str, List[str]] = {}

        # Ensure every referenced node appears in both children and parents maps.
        all_nodes: Set[str] = set(adjacency.keys())
        for child_list in adjacency.values():
            all_nodes.update(child_list)

        for node in all_nodes:
            self.children[node] = list(dict.fromkeys(adjacency.get(node, ())))
            self.parents[node] = []

        edge_count = 0
        for parent, child_list in self.children.items():
            for child in child_list:
                self.parents[child].append(parent)
                edge_count += 1

        self.num_nodes: int = len(all_nodes)
        self.num_edges: int = edge_count

        if root is not None:
            if root not in self.children:
                raise ValueError(f"Specified root '{root}' is not in the hierarchy.")
            self.root: str = root
        else:
            roots = [n for n, ps in self.parents.items() if len(ps) == 0]
            if len(roots) == 1:
                self.root = roots[0]
            elif len(roots) == 0:
                raise ValueError("Hierarchy has no root (in-degree 0 node); graph may contain a cycle.")
            else:
                # Section 2: add a dummy root connected to existing roots.
                dummy_root = "__root__"
                self.children[dummy_root] = list(roots)
                self.parents[dummy_root] = []
                for r in roots:
                    self.parents[r].append(dummy_root)
                self.root = dummy_root
                self.num_nodes = len(self.children)
                self.num_edges += len(roots)

        # Precompute human-readable labels and reverse mapping for overlapping nodes.
        self._node_to_label: Dict[str, str] = {
            node: format_concept_label(node) for node in self.children
        }
        self._norm_label_to_nodes: Dict[str, List[str]] = {}
        for node, label in self._node_to_label.items():
            self._norm_label_to_nodes.setdefault(normalize_label(label), []).append(node)

    @classmethod
    def from_json(cls, path: str | Path, root: Optional[str] = None) -> "Hierarchy":
        """Load a hierarchy from a JSON adjacency list mapping node -> [children]."""
        with open(path, "r", encoding="utf-8") as f:
            adjacency = json.load(f)
        return cls(adjacency=adjacency, root=root)

    @property
    def nodes(self) -> List[str]:
        return list(self.children.keys())

    def label_of(self, node: str) -> str:
        """Return the human-readable concept label for ``node``."""
        return self._node_to_label.get(node, format_concept_label(node))

    def nodes_with_label(
        self,
        label: str,
        allowed: Optional[Iterable[str]] = None,
    ) -> List[str]:
        """Return all nodes matching ``label`` (case/underscore insensitive).

        Preserves overlapping nodes (e.g., ``beacon.n.01`` and ``beacon.n.03``).
        """
        matches = self._norm_label_to_nodes.get(normalize_label(label), [])
        if allowed is None:
            return list(matches)
        allowed_set = set(allowed)
        return [n for n in matches if n in allowed_set]

    def get_children(self, node: str) -> List[str]:
        return self.children.get(node, [])

    def get_parents(self, node: str) -> List[str]:
        return self.parents.get(node, [])

    def is_leaf(self, node: str) -> bool:
        return len(self.children.get(node, ())) == 0

    def get_subgraph_nodes(self, subroot: str) -> Set[str]:
        """Return all nodes reachable from ``subroot`` (including ``subroot``)."""
        if subroot not in self.children:
            raise KeyError(f"Node '{subroot}' not found in hierarchy.")
        visited: Set[str] = {subroot}
        queue: deque[str] = deque([subroot])
        while queue:
            curr = queue.popleft()
            for child in self.children[curr]:
                if child not in visited:
                    visited.add(child)
                    queue.append(child)
        return visited

    def get_leaf_nodes(self, subroot: Optional[str] = None) -> List[str]:
        """Return all leaf nodes in the full hierarchy or the subgraph under ``subroot``."""
        scope = self.children.keys() if subroot is None else self.get_subgraph_nodes(subroot)
        return [node for node in scope if len(self.children[node]) == 0]

    def compute_layers(
        self,
        subroot: Optional[str] = None,
    ) -> Tuple[Dict[int, List[str]], Dict[str, int]]:
        """Compute bottom-up layer indices LD(v) via iterative post-order DFS (Section 5.1).

        - Leaf nodes have LD(v) = 1.
        - Non-leaf nodes have LD(v) = max_{t in N_out(v)} (LD(t) + 1).

        Returns:
            (layers, levels) where ``layers[x]`` is LD^{-1}(x) and ``levels[v] = LD(v)``.
        """
        start = self.root if subroot is None else subroot
        if start not in self.children:
            raise KeyError(f"Node '{start}' not found in hierarchy.")

        levels: Dict[str, int] = {}
        layers: Dict[int, List[str]] = {}

        # Iterative post-order DFS to avoid Python recursion limits on deep hierarchies.
        stack: List[Tuple[str, bool]] = [(start, False)]
        in_progress: Set[str] = set()

        while stack:
            node, expanded = stack.pop()
            if node in levels:
                continue
            if expanded:
                in_progress.discard(node)
                kids = self.children[node]
                if not kids:
                    level = 1
                else:
                    # Only consider children with computed levels (guards against malformed cycles).
                    child_levels = [levels[c] for c in kids if c in levels]
                    level = (max(child_levels) + 1) if child_levels else 1
                levels[node] = level
                layers.setdefault(level, []).append(node)
            else:
                if node in in_progress:
                    continue
                in_progress.add(node)
                stack.append((node, True))
                for child in self.children[node]:
                    if child not in levels and child not in in_progress:
                        stack.append((child, False))

        return layers, levels

    def get_path_from_root(
        self,
        target: str,
        preferred_ancestor: Optional[str] = None,
        rng: Optional[random.Random] = None,
    ) -> List[str]:
        """Return a directed simple path pi(root, target) from root to target.

        In DAGs where a node has multiple parents, randomly selects a parent
        (Paper Section 4, p. 11). If ``preferred_ancestor`` is provided and is an
        ancestor of ``target``, prefers a path passing through ``preferred_ancestor``
        before continuing up to ``root``.
        """
        if target not in self.children:
            raise KeyError(f"Node '{target}' not found in hierarchy.")

        if preferred_ancestor is not None and preferred_ancestor != self.root and preferred_ancestor != target:
            sub_path = self._find_path(preferred_ancestor, target, rng=rng)
            if sub_path is not None:
                prefix = self._walk_up_to_root(preferred_ancestor, rng=rng)
                return prefix[:-1] + sub_path

        return self._walk_up_to_root(target, rng=rng)

    def _walk_up_to_root(
        self,
        node: str,
        rng: Optional[random.Random] = None,
    ) -> List[str]:
        path: List[str] = [node]
        visited: Set[str] = {node}
        curr = node
        while curr != self.root:
            valid_parents = [p for p in self.parents.get(curr, ()) if p not in visited]
            if not valid_parents:
                break
            if rng is not None and len(valid_parents) > 1:
                parent = rng.choice(valid_parents)
            else:
                parent = valid_parents[0]
            visited.add(parent)
            path.append(parent)
            curr = parent
        path.reverse()
        return path

    def _find_path(
        self,
        source: str,
        target: str,
        rng: Optional[random.Random] = None,
    ) -> Optional[List[str]]:
        """Find a directed path from ``source`` to ``target`` via BFS."""
        if source == target:
            return [source]
        parent_map: Dict[str, str] = {}
        queue: deque[str] = deque([source])
        visited: Set[str] = {source}
        while queue:
            curr = queue.popleft()
            kids = list(self.children.get(curr, ()))
            if rng is not None and len(kids) > 1:
                rng.shuffle(kids)
            for child in kids:
                if child in visited:
                    continue
                visited.add(child)
                parent_map[child] = curr
                if child == target:
                    path = [target]
                    while path[-1] != source:
                        path.append(parent_map[path[-1]])
                    path.reverse()
                    return path
                queue.append(child)
        return None

    def undirected_distance(self, u: str, v: str) -> Optional[int]:
        """Compute shortest undirected distance between two nodes (for Fig. 6 evaluation)."""
        if u not in self.children or v not in self.children:
            return None
        if u == v:
            return 0
        visited: Set[str] = {u}
        queue: deque[Tuple[str, int]] = deque([(u, 0)])
        while queue:
            curr, dist = queue.popleft()
            for nbr in (*self.children[curr], *self.parents[curr]):
                if nbr == v:
                    return dist + 1
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append((nbr, dist + 1))
        return None


class HPDFSTree:
    """Indexed wrapper around a treelib hierarchy tree and heavy-path decomposition Pi.

    Replaces O(|Pi|) linear scans and O(n) repeated treelib subtree copies with
    O(1) lookups for the conventional IGS [45] baseline.
    """

    def __init__(self, tree, path_tree) -> None:
        self.tree = tree
        self.path_tree = path_tree
        self.root: str = tree.root

        self._node_to_path: Dict[str, List[str]] = {}
        for pnode in path_tree.all_nodes():
            path = list(pnode.data)
            for node_id in path:
                self._node_to_path[node_id] = path

        self._children: Dict[str, List[str]] = {}
        self._subtree_size: Dict[str, int] = {}
        self._precompute_subtree_sizes()

    @classmethod
    def from_pickles(
        cls,
        hierarchy_path: str | Path,
        path_tree_path: str | Path,
    ) -> "HPDFSTree":
        with open(hierarchy_path, "rb") as hf:
            tree = pickle.load(hf)
        with open(path_tree_path, "rb") as pf:
            path_tree = pickle.load(pf)
        return cls(tree=tree, path_tree=path_tree)

    def _precompute_subtree_sizes(self) -> None:
        stack: List[Tuple[str, bool]] = [(self.root, False)]
        while stack:
            node_id, expanded = stack.pop()
            if expanded:
                kids = self._children[node_id]
                self._subtree_size[node_id] = 1 + sum(self._subtree_size[c] for c in kids)
            else:
                kids = [c.identifier for c in self.tree.children(node_id)]
                self._children[node_id] = kids
                stack.append((node_id, True))
                for c in kids:
                    stack.append((c, False))

        # Sort each node's children in descending order of subtree size once.
        for node_id, kids in self._children.items():
            kids.sort(key=lambda c: self._subtree_size[c], reverse=True)

    def heavy_path_of(self, node_id: str) -> List[str]:
        return self._node_to_path.get(node_id, [node_id])

    def sorted_children(self, node_id: str) -> List[str]:
        return self._children.get(node_id, [])

    def subtree_size(self, node_id: str) -> int:
        return self._subtree_size.get(node_id, 1)
