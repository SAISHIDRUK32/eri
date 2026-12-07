"""
correlation/attack_graph.py — NetworkX-based attack relationship graph builder.

Builds an incident-specific directed graph where:
  - Nodes = relevant LogEvents (with relevance score and event attributes as node data)
  - Edges = CorrelationEdge links (with score, type, and explanation as edge data)
  - Isolated high-relevance nodes are always included even when no edge connects them.

Produces:
  - networkx.DiGraph for in-process analysis
  - Serializable dict (node/edge lists) for dashboard visualization and API responses
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import networkx as nx

from backend.schemas.schemas import AttackIncidentRead, LogEventRead
from correlation.correlator import CorrelationEdge


@dataclass
class AttackGraphResult:
    """
    Container for a fully-built incident attack graph plus human-readable summaries.
    """
    attack_id: str
    total_nodes: int
    total_edges: int
    connected_components: int
    isolated_node_count: int
    related_groups: list[list[str]]          # lists of event IDs per connected component
    isolated_event_ids: list[str]            # high-relevance nodes with no edges
    edges: list[dict[str, Any]]             # serializable edge list
    nodes: list[dict[str, Any]]             # serializable node list
    graph: nx.DiGraph = field(default_factory=nx.DiGraph, compare=False, repr=False)


def build_attack_graph(
    incident: AttackIncidentRead,
    relevant_events: Sequence[LogEventRead],
    correlation_edges: Sequence[CorrelationEdge],
    relevance_scores: Optional[dict[str, float]] = None,
    relevance_tiers: Optional[dict[str, str]] = None,
) -> AttackGraphResult:
    """
    Build a directed attack graph for `incident`.

    All `relevant_events` become nodes regardless of whether they appear in
    any edge.  Isolated high-relevance events are explicitly tracked so they
    are never silently discarded.

    Parameters
    ----------
    incident : AttackIncidentRead
    relevant_events : Sequence[LogEventRead]
        Events whose ML relevance score is above the retrieval threshold.
    correlation_edges : Sequence[CorrelationEdge]
        Edges produced by `correlate_events()` for this incident.
    relevance_scores : dict[event_id -> float] | None
        ML relevance scores for populating node attributes (optional).
    relevance_tiers : dict[event_id -> str] | None
        Tier labels (HIGH_RELEVANCE / REVIEW / LOW_RELEVANCE) for node colouring.

    Returns
    -------
    AttackGraphResult
    """
    scores = relevance_scores or {}
    tiers = relevance_tiers or {}

    G: nx.DiGraph = nx.DiGraph()

    # --- Add every relevant event as a node ---------------------------------
    for ev in relevant_events:
        ts_str = ev.timestamp.isoformat() if ev.timestamp else None
        G.add_node(
            ev.id,
            event_id=ev.id,
            timestamp=ts_str,
            source_ip=ev.source_ip,
            destination_ip=ev.destination_ip,
            source_port=ev.source_port,
            destination_port=ev.destination_port,
            username=ev.username,
            event_type=ev.event_type,
            protocol=ev.protocol,
            severity=ev.severity,
            log_source=ev.log_source,
            message=(ev.message or "")[:256],   # truncate for payload safety
            relevance_score=scores.get(ev.id),
            relevance_tier=tiers.get(ev.id, "UNKNOWN"),
        )

    # --- Add correlation edges -----------------------------------------------
    for edge in correlation_edges:
        # Both endpoints must already be nodes (defensive)
        if edge.source_event_id not in G.nodes or edge.target_event_id not in G.nodes:
            continue
        G.add_edge(
            edge.source_event_id,
            edge.target_event_id,
            correlation_id=edge.correlation_id,
            correlation_score=edge.correlation_score,
            correlation_type=edge.correlation_type,
            explanation=edge.explanation,
        )

    # --- Analyse connectivity ------------------------------------------------
    undirected = G.to_undirected()
    components = list(nx.connected_components(undirected))
    related_groups: list[list[str]] = [sorted(c) for c in components if len(c) > 1]

    # Nodes that have NO edges at all (degree=0 in directed graph)
    connected_nodes = set(G.nodes) - {n for n in G.nodes if G.degree(n) == 0}
    isolated = [n for n in G.nodes if G.degree(n) == 0]

    # --- Build serializable node and edge lists ------------------------------
    node_list: list[dict[str, Any]] = []
    for node_id, attrs in G.nodes(data=True):
        node_list.append({"id": node_id, **attrs})

    edge_list: list[dict[str, Any]] = []
    for src, tgt, attrs in G.edges(data=True):
        edge_list.append({"source": src, "target": tgt, **attrs})

    return AttackGraphResult(
        attack_id=incident.attack_id,
        total_nodes=G.number_of_nodes(),
        total_edges=G.number_of_edges(),
        connected_components=len(components),
        isolated_node_count=len(isolated),
        related_groups=related_groups,
        isolated_event_ids=isolated,
        edges=edge_list,
        nodes=node_list,
        graph=G,
    )


def graph_to_dict(result: AttackGraphResult) -> dict[str, Any]:
    """Return a plain JSON-serializable dict of the graph result for API responses."""
    return {
        "attack_id": result.attack_id,
        "total_nodes": result.total_nodes,
        "total_edges": result.total_edges,
        "connected_components": result.connected_components,
        "isolated_node_count": result.isolated_node_count,
        "related_groups": result.related_groups,
        "isolated_event_ids": result.isolated_event_ids,
        "nodes": result.nodes,
        "edges": result.edges,
    }
