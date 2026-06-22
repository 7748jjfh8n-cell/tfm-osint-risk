"""OSINT risk graph primitives built on top of NetworkX.

This module models OSINT entities and their relationships as a directed graph.
It provides:

1. Strictly-typed node and edge schemas via enums.
2. Safe mutators for agent-based incremental state updates.
3. Probabilistic cascading-risk propagation on cyclic graphs.
4. Critical attack-path extraction based on edge exploitation likelihood.

Edge semantics
--------------
Edges represent compromise vectors, not natural-language ownership.

- Direction is always ``source -> target`` in risk-flow terms.
- Read each edge as: "compromising source can compromise target".
- Example: ``breach -> email -> person`` means breach evidence can lead to
    email compromise, which can then compromise the person.

Mathematical notes
------------------

Risk propagation
~~~~~~~~~~~~~~~~
For a node ``v`` and predecessor ``u`` we define:

    c_u = decay_factor * risk(u) * confidence(u, v) * risk_weight(u, v)

Each predecessor is interpreted as an independent compromise channel. The
aggregated risk is combined in probability space:

    risk(v) = 1 - (1 - base_risk(v)) * product_u (1 - c_u)

This keeps values in ``[0, 1]`` without ad-hoc clipping from additive sums.

Cycles are handled with synchronous fixed-point iteration starting from base
risks. The update map is monotone on ``[0, 1]^n`` and bounded, so iterates from
base risks form a non-decreasing bounded sequence and converge to a fixed
point.

Critical paths
~~~~~~~~~~~~~~
For each traversable edge ``e`` we define ``p_e = confidence * risk_weight``.
Edge confidence is a membership/relationship belief, NOT a node's
certainty-of-occurrence: the latter lives on the head node's ``base_risk`` and
is injected once, so a chain starting at an uncertain seed (for example an
unverified or fabricated breach) is discounted without that certainty being
double-counted in :meth:`calculate_propagated_risk`. Path probability is then:

    P(path) = base_risk(head) * product_e p_e

Applying ``cost_e = -log(p_e)`` (and the constant head term
``-log(base_risk(head))``) transforms products into sums:

    -log(P(path)) = -log(base_risk(head)) + sum_e -log(p_e)

The head term is constant per seed, so it leaves the per-seed ranking intact
and only reweights paths across seeds of differing certainty. Therefore,
shortest paths under the edge cost remain the most probable exploitation
chains for a given seed, and the head certainty orders chains between seeds.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Any, Mapping, TypedDict

import networkx as nx


class NodeType(str, Enum):
    """Supported entity types in the OSINT graph."""

    PERSON = "PERSON"
    EMAIL = "EMAIL"
    USERNAME = "USERNAME"
    PASSWORD = "PASSWORD"
    BREACH = "BREACH"
    DOMAIN = "DOMAIN"
    SOCIAL_ACCOUNT = "SOCIAL_ACCOUNT"
    PHONE = "PHONE"
    IP_ADDRESS = "IP_ADDRESS"
    FINDING = "FINDING"           # LLM-classified finding node (taxonomy-based)
    COUNTRY = "COUNTRY"           # ISO country code; carries geographic context
    LOCATION = "LOCATION"         # city / region; finer-grained than COUNTRY
    INSTITUTION = "INSTITUTION"   # university / employer derived from email domain


class EdgeType(str, Enum):
    """Supported relationship types in the OSINT graph."""

    CONTROLS = "CONTROLS"
    LEAKED_IN = "LEAKED_IN"
    REUSES = "REUSES"
    LINKED_TO = "LINKED_TO"
    SAME_AS = "SAME_AS"
    EXPOSES = "EXPOSES"     # finding → person (the finding exposes the person)
    LOCATED_IN = "LOCATED_IN"   # phone/person/location → country/location


class NodeRiskBreakdown(TypedDict):
    """Explainable propagated risk payload for one node."""

    propagated_risk: float
    base_risk: float
    top_contributors: list[tuple[str, float]]


class AttackPathResult(TypedDict):
    """One candidate attack path and its aggregate probability."""

    path: list[str]
    total_probability: float
    hops: int


class OSINTRiskGraphError(ValueError):
    """Base exception for graph validation and modeling errors."""


class NodeNotFoundError(OSINTRiskGraphError):
    """Raised when an operation references a missing node id."""


class OSINTRiskGraph:
    """Directed graph for OSINT finding correlation and risk propagation.

    Convention
    ----------
    Every edge follows compromise-flow direction. A directed edge
    ``u -> v`` means that compromising ``u`` increases compromise risk for
    ``v``.

    Nodes carry:
    - ``type``: ``NodeType``
    - ``base_risk``: float in ``[0, 1]``

    Edges carry:
    - ``type``: ``EdgeType``
    - ``confidence``: float in ``[0, 1]``
    - ``risk_weight``: float in ``[0, 1]``
    """

    _STATE_SCHEMA_VERSION: int = 1

    def __init__(self) -> None:
        self._graph: nx.DiGraph = nx.DiGraph()

    @property
    def graph(self) -> nx.DiGraph:
        """Expose the underlying NetworkX DiGraph for advanced read-only use."""
        return self._graph

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize the graph into a node-link payload for LangGraph state.

        The returned dictionary is JSON-dumpable and suitable for checkpoints,
        debugging, and deterministic replay.
        """

        serializable = nx.DiGraph()

        for node_id, data in self._graph.nodes(data=True):
            attrs = dict(data)
            node_type = attrs.get("type")
            if isinstance(node_type, NodeType):
                attrs["type"] = node_type.value
            serializable.add_node(node_id, **attrs)

        for source_id, target_id, data in self._graph.edges(data=True):
            attrs = dict(data)
            edge_type = attrs.get("type")
            if isinstance(edge_type, EdgeType):
                attrs["type"] = edge_type.value
            serializable.add_edge(source_id, target_id, **attrs)

        node_link = nx.node_link_data(serializable, edges="edges", nodes="nodes")
        return {
            "schema_version": self._STATE_SCHEMA_VERSION,
            "graph_format": "node_link",
            "graph": node_link,
        }

    @classmethod
    def from_state_dict(cls, payload: Mapping[str, Any]) -> "OSINTRiskGraph":
        """Reconstruct an ``OSINTRiskGraph`` from ``to_state_dict`` output."""

        if not isinstance(payload, Mapping):
            raise OSINTRiskGraphError("state payload must be a mapping")

        schema_version = payload.get("schema_version")
        if schema_version != cls._STATE_SCHEMA_VERSION:
            raise OSINTRiskGraphError(
                "Unsupported graph schema_version: "
                f"{schema_version} (expected {cls._STATE_SCHEMA_VERSION})"
            )

        graph_format = payload.get("graph_format")
        if graph_format != "node_link":
            raise OSINTRiskGraphError(
                "Unsupported graph_format: "
                f"{graph_format}; expected 'node_link'"
            )

        node_link = payload.get("graph")
        if not isinstance(node_link, Mapping):
            raise OSINTRiskGraphError("state payload must include a mapping 'graph'")

        raw_graph = nx.node_link_graph(
            node_link,
            directed=True,
            multigraph=False,
            edges="edges",
            nodes="nodes",
        )

        reconstructed = cls()

        for node_id, data in raw_graph.nodes(data=True):
            if not isinstance(data, Mapping):
                raise OSINTRiskGraphError(f"Invalid node payload for node {node_id}")

            node_type_raw = data.get("type")
            if node_type_raw is None:
                raise OSINTRiskGraphError(f"Missing node type for node {node_id}")

            base_risk = data.get("base_risk", 0.0)
            extra_attrs = {
                key: value
                for key, value in data.items()
                if key not in {"type", "base_risk"}
            }

            reconstructed.add_entity(
                node_id=str(node_id),
                node_type=cls._coerce_node_type(node_type_raw),
                base_risk=float(base_risk),
                **extra_attrs,
            )

        for source_id, target_id, data in raw_graph.edges(data=True):
            if not isinstance(data, Mapping):
                raise OSINTRiskGraphError(
                    f"Invalid edge payload for edge {source_id} -> {target_id}"
                )

            edge_type_raw = data.get("type")
            if edge_type_raw is None:
                raise OSINTRiskGraphError(
                    f"Missing edge type for edge {source_id} -> {target_id}"
                )

            confidence = data.get("confidence")
            risk_weight = data.get("risk_weight")
            if confidence is None or risk_weight is None:
                raise OSINTRiskGraphError(
                    "Missing confidence or risk_weight for edge "
                    f"{source_id} -> {target_id}"
                )

            reconstructed.add_finding(
                source_id=str(source_id),
                target_id=str(target_id),
                edge_type=cls._coerce_edge_type(edge_type_raw),
                confidence=float(confidence),
                risk_weight=float(risk_weight),
            )

        return reconstructed

    @staticmethod
    def _coerce_node_type(raw: Any) -> NodeType:
        if isinstance(raw, NodeType):
            return raw
        if isinstance(raw, str):
            if raw in NodeType._value2member_map_:
                return NodeType(raw)
            if raw.startswith("NodeType."):
                member = raw.split(".", 1)[1]
                return NodeType[member]
        raise OSINTRiskGraphError(f"Invalid node type value: {raw}")

    @staticmethod
    def _coerce_edge_type(raw: Any) -> EdgeType:
        if isinstance(raw, EdgeType):
            return raw
        if isinstance(raw, str):
            if raw in EdgeType._value2member_map_:
                return EdgeType(raw)
            if raw.startswith("EdgeType."):
                member = raw.split(".", 1)[1]
                return EdgeType[member]
        raise OSINTRiskGraphError(f"Invalid edge type value: {raw}")

    @staticmethod
    def _validate_node_id(node_id: str, field_name: str = "node_id") -> str:
        if not isinstance(node_id, str):
            raise OSINTRiskGraphError(f"{field_name} must be a string")
        cleaned = node_id.strip()
        if not cleaned:
            raise OSINTRiskGraphError(f"{field_name} cannot be empty")
        return cleaned

    @staticmethod
    def _validate_unit_interval(name: str, value: float) -> float:
        if not isinstance(value, (int, float)):
            raise OSINTRiskGraphError(f"{name} must be numeric")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise OSINTRiskGraphError(f"{name} must be finite")
        if numeric < 0.0 or numeric > 1.0:
            raise OSINTRiskGraphError(f"{name} must be in [0, 1]")
        return numeric

    def _require_node(self, node_id: str) -> None:
        if node_id not in self._graph:
            raise NodeNotFoundError(f"Unknown node_id: {node_id}")

    def add_entity(
        self,
        node_id: str,
        node_type: NodeType,
        base_risk: float = 0.0,
        **kwargs: Any,
    ) -> None:
        """Create or update an entity node.

        Parameters
        ----------
        node_id:
            Stable identifier used by all agents for this entity.
        node_type:
            Strict enum-based node category.
        base_risk:
            Prior risk in ``[0, 1]`` independent of graph propagation.
        kwargs:
            Additional arbitrary metadata attached to the node.

        Raises
        ------
        OSINTRiskGraphError
            If identifiers, types, or risk values are invalid.
        """

        normalized_id = self._validate_node_id(node_id)
        validated_risk = self._validate_unit_interval("base_risk", base_risk)

        if not isinstance(node_type, NodeType):
            raise OSINTRiskGraphError("node_type must be an instance of NodeType")

        if normalized_id in self._graph:
            existing_type = self._graph.nodes[normalized_id]["type"]
            if existing_type != node_type:
                raise OSINTRiskGraphError(
                    "Cannot change node type for existing entity "
                    f"{normalized_id}: {existing_type} -> {node_type}"
                )

        attrs: dict[str, Any] = {"type": node_type, "base_risk": validated_risk}
        attrs.update(kwargs)
        self._graph.add_node(normalized_id, **attrs)

    def add_finding(
        self,
        source_id: str,
        target_id: str,
        edge_type: EdgeType,
        confidence: float,
        risk_weight: float,
    ) -> None:
        """Create or update a directed relationship between entities.

        Parameters
        ----------
        source_id:
            Source node id.
        target_id:
            Target node id.
        edge_type:
            Strict enum-based edge category.
        confidence:
            Belief that the relationship is correct, in ``[0, 1]``.
        risk_weight:
            Severity / exploitability of that relationship, in ``[0, 1]``.

        Raises
        ------
        NodeNotFoundError
            If source or target node ids are unknown.
        OSINTRiskGraphError
            If edge parameters are invalid.
        """

        src = self._validate_node_id(source_id, "source_id")
        dst = self._validate_node_id(target_id, "target_id")
        self._require_node(src)
        self._require_node(dst)

        if not isinstance(edge_type, EdgeType):
            raise OSINTRiskGraphError("edge_type must be an instance of EdgeType")

        conf = self._validate_unit_interval("confidence", confidence)
        weight = self._validate_unit_interval("risk_weight", risk_weight)

        if self._graph.has_edge(src, dst):
            existing = self._graph[src][dst]
            existing_type = existing["type"]
            if existing_type != edge_type:
                raise OSINTRiskGraphError(
                    "Cannot overwrite existing edge type for "
                    f"{src} -> {dst}: {existing_type} -> {edge_type}"
                )

            # Corroboration: a second source asserting the same edge should
            # raise our belief, not overwrite it.  Combine independent sources
            # via probabilistic OR on confidence and keep the strongest
            # risk_weight (severity stays at whichever source rated it highest).
            old_conf = float(existing.get("confidence", 0.0))
            old_weight = float(existing.get("risk_weight", 0.0))
            new_conf = 1.0 - (1.0 - old_conf) * (1.0 - conf)
            new_weight = max(old_weight, weight)
            self._graph.add_edge(
                src,
                dst,
                type=edge_type,
                confidence=new_conf,
                risk_weight=new_weight,
            )
            return

        self._graph.add_edge(
            src,
            dst,
            type=edge_type,
            confidence=conf,
            risk_weight=weight,
        )

    def calculate_propagated_risk(
        self,
        decay_factor: float = 0.6,
        epsilon: float = 1e-4,
        max_iterations: int = 100,
    ) -> dict[str, NodeRiskBreakdown]:
        """Compute fixed-point propagated risk with probabilistic combination.

        This method iterates synchronously until convergence:

        1. Initialise all node risks to ``base_risk``.
        2. Update every node using predecessor risks from the previous round:

           ``c_u = decay * risk(u) * confidence(u,v) * risk_weight(u,v)``

           ``risk(v) = 1 - (1 - base(v)) * product_u (1 - c_u)``

        3. Stop when ``max_v |risk_new(v) - risk_old(v)| < epsilon`` or when
           ``max_iterations`` is reached.

        Parameters
        ----------
        decay_factor:
            Global attenuation for each hop, in ``[0, 1]``.
        epsilon:
            Convergence tolerance on the infinity norm.
        max_iterations:
            Hard cap on synchronous update rounds.

        Returns
        -------
        dict[str, NodeRiskBreakdown]
            Per-node propagated risk, base risk, and top-3 predecessor
            contributors by marginal impact.
        """

        decay = self._validate_unit_interval("decay_factor", decay_factor)
        if epsilon <= 0:
            raise OSINTRiskGraphError("epsilon must be > 0")
        if not isinstance(max_iterations, int) or max_iterations <= 0:
            raise OSINTRiskGraphError("max_iterations must be a positive integer")

        current: dict[str, float] = {
            node_id: float(data["base_risk"])
            for node_id, data in self._graph.nodes(data=True)
        }

        for _ in range(max_iterations):
            previous = current
            updated: dict[str, float] = {}
            max_delta = 0.0

            for node_id, data in self._graph.nodes(data=True):
                base = float(data["base_risk"])
                survival = 1.0 - base

                for pred_id in self._graph.predecessors(node_id):
                    edge = self._graph[pred_id][node_id]
                    c_u = (
                        decay
                        * previous[pred_id]
                        * float(edge["confidence"])
                        * float(edge["risk_weight"])
                    )
                    c_u = min(1.0, max(0.0, c_u))
                    survival *= 1.0 - c_u

                propagated = 1.0 - survival
                propagated = min(1.0, max(0.0, propagated))
                updated[node_id] = propagated
                max_delta = max(max_delta, abs(propagated - previous[node_id]))

            current = updated
            if max_delta < epsilon:
                break

        return {
            node_id: {
                "propagated_risk": current[node_id],
                "base_risk": float(self._graph.nodes[node_id]["base_risk"]),
                "top_contributors": self._top_contributors_for_node(
                    node_id=node_id,
                    risks=current,
                    decay_factor=decay,
                    top_n=3,
                ),
            }
            for node_id in self._graph.nodes
        }

    def _top_contributors_for_node(
        self,
        node_id: str,
        risks: dict[str, float],
        decay_factor: float,
        top_n: int,
    ) -> list[tuple[str, float]]:
        base = float(self._graph.nodes[node_id]["base_risk"])
        predecessors = list(self._graph.predecessors(node_id))
        if not predecessors:
            return []

        channel_terms: dict[str, float] = {}
        for pred_id in predecessors:
            edge = self._graph[pred_id][node_id]
            term = (
                decay_factor
                * risks[pred_id]
                * float(edge["confidence"])
                * float(edge["risk_weight"])
            )
            channel_terms[pred_id] = min(1.0, max(0.0, term))

        combined_survival = 1.0 - base
        for term in channel_terms.values():
            combined_survival *= 1.0 - term
        combined_risk = 1.0 - combined_survival

        contributions: list[tuple[str, float]] = []
        for pred_id in predecessors:
            survival_without_pred = 1.0 - base
            for other_pred, other_term in channel_terms.items():
                if other_pred == pred_id:
                    continue
                survival_without_pred *= 1.0 - other_term

            risk_without_pred = 1.0 - survival_without_pred
            marginal = max(0.0, combined_risk - risk_without_pred)
            contributions.append((pred_id, marginal))

        contributions.sort(key=lambda item: item[1], reverse=True)
        return contributions[:top_n]

    def get_critical_attack_paths(
        self,
        compromised_seeds: list[str],
        target_id: str,
        k: int = 3,
    ) -> list[AttackPathResult]:
        """Return the top-k most probable attack paths to a target node.

        Edge traversal probability is:

        ``p_e = confidence * risk_weight``

        The full path probability also folds in the head node's
        certainty-of-occurrence (its ``base_risk``), injected once:

        ``P(path) = base_risk(head) * product_e p_e``

        This keeps occurrence certainty (for example "did this breach
        happen?") out of the per-edge confidence -- so it is not double-counted
        in propagation -- while still discounting chains that start from an
        uncertain seed. The head term is constant per seed, so within a single
        seed the ``cost_e = -log(p_e)`` shortest paths are unchanged; it only
        reweights paths across seeds of differing certainty.

        Edges with ``p_e == 0`` are treated as non-traversable and omitted.
        """

        if not isinstance(k, int) or k <= 0:
            raise OSINTRiskGraphError("k must be a positive integer")

        target = self._validate_node_id(target_id, "target_id")
        self._require_node(target)

        if not compromised_seeds:
            return []

        unique_seeds = list(dict.fromkeys(self._validate_node_id(s, "seed_id") for s in compromised_seeds))
        missing = [seed for seed in unique_seeds if seed not in self._graph]
        if missing:
            raise NodeNotFoundError(f"Unknown seed node(s): {', '.join(missing)}")

        weighted = nx.DiGraph()
        weighted.add_nodes_from(self._graph.nodes)
        for src, dst, data in self._graph.edges(data=True):
            edge_probability = float(data["confidence"]) * float(data["risk_weight"])
            if edge_probability <= 0.0:
                continue
            weighted.add_edge(
                src,
                dst,
                probability=edge_probability,
                cost=-math.log(edge_probability),
            )

        candidates: list[AttackPathResult] = []
        for seed in unique_seeds:
            # Certainty-of-occurrence of the chain's head (e.g. for a breach
            # seed: "did this breach actually happen?"). It lives on the node's
            # base_risk, decoupled from the edge membership confidence, so
            # injecting it once here reinstates certainty weighting WITHOUT the
            # double-counting that would occur if it also rode the edge. Being
            # constant per seed, it preserves the per-seed cost ranking and only
            # reorders paths across seeds of differing certainty.
            head_certainty = float(self._graph.nodes[seed].get("base_risk", 0.0))

            if seed == target:
                candidates.append(
                    {
                        "path": [target],
                        "total_probability": 1.0,
                        "hops": 0,
                    }
                )
                continue

            if not weighted.has_node(seed) or not weighted.has_node(target):
                continue
            if not nx.has_path(weighted, seed, target):
                continue

            path_iter = nx.shortest_simple_paths(weighted, seed, target, weight="cost")
            for idx, path in enumerate(path_iter):
                if idx >= k:
                    break
                candidates.append(
                    {
                        "path": list(path),
                        "total_probability": head_certainty
                        * self._path_probability(weighted, path),
                        "hops": max(0, len(path) - 1),
                    }
                )

        candidates.sort(
            key=lambda item: (
                -item["total_probability"],
                item["hops"],
                item["path"],
            )
        )

        top_paths: list[AttackPathResult] = []
        seen_paths: set[tuple[str, ...]] = set()
        for item in candidates:
            key = tuple(item["path"])
            if key in seen_paths:
                continue
            seen_paths.add(key)
            top_paths.append(item)
            if len(top_paths) >= k:
                break

        return top_paths

    @staticmethod
    def _path_probability(graph: nx.DiGraph, path: list[str]) -> float:
        if len(path) < 2:
            return 1.0

        prob = 1.0
        for src, dst in zip(path, path[1:]):
            prob *= float(graph[src][dst]["probability"])
        return prob
