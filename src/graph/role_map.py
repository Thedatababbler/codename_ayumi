"""Canonical role mapping for graph exports."""

from typing import Optional


CANONICAL_ROLES = {
    "planner",
    "researcher",
    "solver",
    "coder",
    "debugger",
    "critic",
    "reviewer",
    "aggregator",
    "executor",
    "writer",
    "domain_expert",
}


DEFAULT_ROLE_MAP = {
    "worker": "solver",
    "solver": "solver",
    "reasoner": "solver",
    "debater": "solver",
    "processor": "solver",
    "team_worker": "solver",
    "aggregator": "aggregator",
    "summarizer": "aggregator",
    "synthesizer": "aggregator",
    "reviewer": "critic",
    "critic": "critic",
    "verifier": "critic",
    "checker": "critic",
    "judge": "critic",
    "moderator": "aggregator",
    "planner": "planner",
    "coordinator": "planner",
    "manager": "planner",
    "researcher": "researcher",
    "retriever": "researcher",
    "coder": "coder",
    "developer": "coder",
    "debugger": "debugger",
    "tester": "debugger",
    "executor": "executor",
    "tool_user": "executor",
    "writer": "writer",
    "finalizer": "writer",
    "expert": "domain_expert",
}


ROLE_FAMILY_MAP = {
    "planner": "planning",
    "researcher": "research",
    "solver": "reasoning",
    "coder": "tool_use",
    "debugger": "verification",
    "critic": "verification",
    "reviewer": "verification",
    "aggregator": "aggregation",
    "executor": "tool_use",
    "writer": "generation",
    "domain_expert": "reasoning",
}


def infer_canonical_role(agent_id: str, role: Optional[str], agent_type: Optional[str] = None) -> str:
    """Return a normalized role label for graph export."""
    role_key = (role or "").strip().lower()
    if role_key in DEFAULT_ROLE_MAP:
        return DEFAULT_ROLE_MAP[role_key]
    if role_key in CANONICAL_ROLES:
        return role_key

    agent_key = (agent_id or "").strip().lower()
    for key, canonical_role in DEFAULT_ROLE_MAP.items():
        if key in agent_key:
            return canonical_role

    agent_type_key = (agent_type or "").strip().lower()
    if any(marker in agent_type_key for marker in ("swe", "miniswe", "coder", "developer")):
        return "coder"

    return "solver"


def infer_role_family(canonical_role: str) -> str:
    """Return the coarse family for a canonical role."""
    return ROLE_FAMILY_MAP.get(canonical_role, "reasoning")
