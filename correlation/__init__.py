"""
correlation — Part 2 event correlation package.
"""

from correlation.correlator import (
    CorrelationEdge,
    CorrelationWeights,
    CorrelationType,
    DEFAULT_WEIGHTS,
    correlate_events,
)
from correlation.attack_graph import (
    AttackGraphResult,
    build_attack_graph,
    graph_to_dict,
)

__all__ = [
    "CorrelationEdge",
    "CorrelationWeights",
    "CorrelationType",
    "DEFAULT_WEIGHTS",
    "correlate_events",
    "AttackGraphResult",
    "build_attack_graph",
    "graph_to_dict",
]
