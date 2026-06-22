"""Typed edge inference for EvoMAS graph exports."""

from typing import TYPE_CHECKING, List

from src.graph.role_map import infer_canonical_role
from src.topology.routing import TypedEdgeSpec

if TYPE_CHECKING:
    from src.mas.spec import MasSpec


EDGE_TYPES = {
    "delegate",
    "report",
    "critique",
    "revise",
    "aggregate",
    "finalize",
    "tool_result",
}


def infer_edge_type(source_role: str, target_role: str, source_id: str, target_id: str) -> str:
    """Infer communication edge type from canonical roles and ids."""
    source = (source_role or "").lower()
    target = (target_role or "").lower()
    source_name = (source_id or "").lower()
    target_name = (target_id or "").lower()

    if source == "executor" and target != "executor":
        return "tool_result"
    if source == "planner" and target in {"solver", "researcher", "coder", "domain_expert"}:
        return "delegate"
    if source in {"solver", "coder", "researcher", "domain_expert"} and target in {"critic", "reviewer"}:
        return "critique"
    if source in {"critic", "reviewer"} and target in {"solver", "coder", "writer"}:
        return "revise"
    if source in {"solver", "researcher", "coder", "domain_expert"} and target == "aggregator":
        return "aggregate"
    if source in {"aggregator", "critic", "solver"} and target == "writer":
        return "finalize"
    if "final" in target_name and source in {"aggregator", "critic", "solver"}:
        return "finalize"
    if "tool" in source_name and target != "executor":
        return "tool_result"

    return "report"


def build_typed_edges_from_reports_to(mas_spec: "MasSpec") -> List[TypedEdgeSpec]:
    """Convert RoutingConfig.reports_to into typed edge specs using canonical roles."""
    typed_edges: List[TypedEdgeSpec] = []

    for source_id, targets in (mas_spec.topology.reports_to or {}).items():
        source_agent = mas_spec.agents.get(source_id)
        if source_agent is None:
            continue
        source_role = source_agent.canonical_role or infer_canonical_role(
            source_id,
            source_agent.role,
            source_agent.agent_type,
        )

        for target_id in targets or []:
            target_agent = mas_spec.agents.get(target_id)
            if target_agent is None:
                continue
            target_role = target_agent.canonical_role or infer_canonical_role(
                target_id,
                target_agent.role,
                target_agent.agent_type,
            )
            typed_edges.append(
                TypedEdgeSpec(
                    source=source_id,
                    target=target_id,
                    edge_type=infer_edge_type(source_role, target_role, source_id, target_id),
                )
            )

    return typed_edges
