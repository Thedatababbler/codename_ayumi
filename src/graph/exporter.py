"""Export EvoMAS MAS specs as graph-training records."""

from typing import Any, Dict, List, Optional, Tuple

from src.graph.edge_types import build_typed_edges_from_reports_to
from src.graph.role_map import infer_canonical_role, infer_role_family


def _edge_trace_metrics(trace: Optional[List[Dict[str, Any]]]) -> Dict[Tuple[str, str], Dict[str, int]]:
    metrics: Dict[Tuple[str, str], Dict[str, int]] = {}
    for entry in trace or []:
        if entry.get("action") != "edge_consumption":
            continue

        source = entry.get("source_agent")
        target = entry.get("target_agent")
        if not source or not target:
            continue

        key = (source, target)
        if key not in metrics:
            metrics[key] = {"message_count": 0, "token_count": 0, "char_count": 0}

        metrics[key]["message_count"] += 1
        metrics[key]["token_count"] += int(entry.get("token_count") or 0)
        metrics[key]["char_count"] += int(entry.get("char_count") or 0)

    return metrics


def _normalize_weights(raw_weights: List[float]) -> List[float]:
    total = sum(raw_weights)
    if total <= 0:
        return [0.0 for _ in raw_weights]
    return [weight / total for weight in raw_weights]


def mas_spec_to_graph_record(
    mas_spec,
    query: Optional[str] = None,
    query_id: Optional[str] = None,
    dataset: Optional[str] = None,
    reward: Optional[float] = None,
    stats: Optional[dict] = None,
    trace: Optional[list] = None,
) -> dict:
    """Export MAS config to a canonical graph record for topology training."""
    node_order = list(mas_spec.agents.keys())
    node_index = {agent_id: idx for idx, agent_id in enumerate(node_order)}

    nodes: List[Dict[str, Any]] = []
    for agent_id in node_order:
        agent = mas_spec.agents[agent_id]
        canonical_role = agent.canonical_role or infer_canonical_role(
            agent_id,
            agent.role,
            agent.agent_type,
        )
        role_family = agent.role_family or infer_role_family(canonical_role)
        nodes.append(
            {
                "id": agent_id,
                "role": agent.role,
                "canonical_role": canonical_role,
                "role_family": role_family,
                "slot_index": agent.slot_index,
                "agent_type": agent.agent_type,
                "model_id": agent.model_id,
                "tools": list(agent.tools or []),
            }
        )

    typed_edges = mas_spec.topology.typed_edges or build_typed_edges_from_reports_to(mas_spec)
    trace_metrics = _edge_trace_metrics(trace)

    raw_weights: List[float] = []
    edge_records: List[Dict[str, Any]] = []
    active_nodes = set()

    for typed_edge in typed_edges:
        if typed_edge.source not in node_index or typed_edge.target not in node_index:
            continue

        metrics = trace_metrics.get((typed_edge.source, typed_edge.target), {})
        token_count = metrics.get("token_count") if metrics else None
        message_count = metrics.get("message_count") if metrics else None

        if token_count:
            raw_weight = float(token_count)
        elif message_count:
            raw_weight = float(message_count)
        else:
            raw_weight = 1.0

        raw_weights.append(raw_weight)
        active_nodes.add(typed_edge.source)
        active_nodes.add(typed_edge.target)
        edge_records.append(
            {
                "source": typed_edge.source,
                "target": typed_edge.target,
                "edge_type": typed_edge.edge_type,
                "binary": 1,
                "weight": 1.0,
                "message_count": message_count,
                "token_count": token_count,
                "stage": typed_edge.stage,
            }
        )

    for edge_record, normalized_weight in zip(edge_records, _normalize_weights(raw_weights)):
        edge_record["weight"] = normalized_weight

    adjacency = [[0 for _ in node_order] for _ in node_order]
    for edge_record in edge_records:
        i = node_index[edge_record["source"]]
        j = node_index[edge_record["target"]]
        adjacency[i][j] = edge_record["binary"]

    return {
        "query_id": query_id,
        "query": query,
        "dataset": dataset,
        "mas_name": mas_spec.name,
        "reward": reward,
        "stats": stats or {},
        "nodes": nodes,
        "edges": edge_records,
        "active_nodes": [agent_id for agent_id in node_order if agent_id in active_nodes],
        "adjacency": adjacency,
        "node_order": node_order,
    }
