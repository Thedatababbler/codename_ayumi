# EvoMAS Graph Schema Implementation Plan

## Goal

Add a lightweight graph-data layer on top of EvoMAS so evolved MAS configurations can be exported as training data for a query-conditioned topology adapter.

The implementation should support three functions:

1. Standardize agent roles into canonical node types.
2. Standardize communication edges into typed edges.
3. Record per-edge trace usage so each evolved configuration can be converted into graph labels.

Do not rewrite EvoMAS runtime. Keep the original execution behavior compatible with existing YAML configs.

---

## 1. Add canonical agent role fields

### Files to modify

- `src/agents/spec.py`
- Existing YAML files under `mas_pools/` only if needed for testing.

### Current issue

EvoMAS agents already have fields such as `id`, `role`, `agent_type`, `model_id`, `prompt`, and `tools`. However, `role` is often too generic, for example `worker` or `aggregator`. This is fine for execution but not enough for graph learning.

### Required change

Extend `AgentSpec` with optional canonical role metadata.

Add fields:

```python
canonical_role: Optional[str] = None
role_family: Optional[str] = None
slot_index: Optional[int] = None
```

Expected meaning:

```text
role: original EvoMAS execution role, e.g. worker, aggregator, reviewer
canonical_role: normalized training role, e.g. solver, critic, aggregator
role_family: optional coarse role group, e.g. reasoning, verification, aggregation, tool_use
slot_index: optional index for repeated roles, e.g. solver_1, solver_2
```

### Canonical role set

Use this default ontology:

```text
planner
researcher
solver
coder
debugger
critic
reviewer
aggregator
executor
writer
domain_expert
```

### Backward compatibility

If `canonical_role` is missing in old YAML configs, infer it from `role`, `agent_type`, and `id`.

Add a helper function, preferably in a new file:

- `src/graph/role_map.py`

```python
DEFAULT_ROLE_MAP = {
    "worker": "solver",
    "solver": "solver",
    "reasoner": "solver",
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
```

Add:

```python
def infer_canonical_role(agent_id: str, role: str | None, agent_type: str | None = None) -> str:
    """Return a normalized role label for graph export."""
```

Inference order:

1. Exact match on `role.lower()`.
2. Substring match on `agent_id.lower()`.
3. If `agent_type` contains `SWE` or code-specific backend, use `coder`.
4. Default to `solver`.

### Acceptance check

Old YAML configs should still load without requiring `canonical_role`.

Running an existing benchmark should not change behavior.

---

## 2. Add typed edge schema

### Files to modify

- `src/topology/routing.py`
- New file: `src/graph/edge_types.py`

### Current issue

EvoMAS currently uses `topology.reports_to` to define directed communication. This only tells us that source agent output is consumed by target agent. It does not tell us whether the edge means delegation, critique, revision, aggregation, or finalization.

### Required change

Keep `reports_to` as the execution source of truth. Add optional typed edge metadata for graph export and training.

In `src/topology/routing.py`, add a new Pydantic model:

```python
class TypedEdgeSpec(BaseModel):
    source: str
    target: str
    edge_type: str = "report"
    max_turns: Optional[int] = None
    budget: Optional[float] = None
    stage: Optional[int] = None
```

Extend `RoutingConfig`:

```python
typed_edges: Optional[List[TypedEdgeSpec]] = None
```

### Edge type set

Use these allowed edge types:

```text
delegate
report
critique
revise
aggregate
finalize
tool_result
```

### Backward compatibility

If `typed_edges` is missing, infer typed edges from `reports_to`.

Add helper in `src/graph/edge_types.py`:

```python
def infer_edge_type(source_role: str, target_role: str, source_id: str, target_id: str) -> str:
    """Infer communication edge type from canonical roles and ids."""
```

Suggested inference rules:

```text
planner -> solver/researcher/coder/domain_expert: delegate
solver/coder/researcher/domain_expert -> critic/reviewer: critique
critic/reviewer -> solver/coder/writer: revise
solver/researcher/coder/domain_expert -> aggregator: aggregate
aggregator/critic/solver -> writer/finalizer: finalize
executor/tool_user -> any non-executor: tool_result
otherwise: report
```

Add another helper:

```python
def build_typed_edges_from_reports_to(mas_spec) -> list[TypedEdgeSpec]:
    """Convert RoutingConfig.reports_to into typed edge specs using canonical roles."""
```

### Important behavior

Do not require runtime execution to use `typed_edges`. Runtime can continue to use `reports_to` and existing DAG logic.

Typed edges are mainly for export, training labels, and analysis.

### Acceptance check

Given this config:

```yaml
topology:
  reports_to:
    worker1: [aggregator]
```

Graph export should produce one typed edge:

```json
{"source": "worker1", "target": "aggregator", "edge_type": "aggregate"}
```

---

## 3. Add graph export layer

### Files to add

- `src/graph/__init__.py`
- `src/graph/role_map.py`
- `src/graph/edge_types.py`
- `src/graph/exporter.py`

### Functionality

Create a converter that turns an EvoMAS `MasSpec` plus optional query and runtime stats into a graph-training record.

Add in `src/graph/exporter.py`:

```python
def mas_spec_to_graph_record(
    mas_spec,
    query: str | None = None,
    query_id: str | None = None,
    dataset: str | None = None,
    reward: float | None = None,
    stats: dict | None = None,
    trace: list | None = None,
) -> dict:
    """Export MAS config to a canonical graph record for topology training."""
```

Output schema:

```json
{
  "query_id": "...",
  "query": "...",
  "dataset": "...",
  "mas_name": "...",
  "reward": 0.0,
  "stats": {},
  "nodes": [
    {
      "id": "worker1",
      "role": "worker",
      "canonical_role": "solver",
      "role_family": "reasoning",
      "agent_type": "CodeAgent",
      "model_id": "...",
      "tools": []
    }
  ],
  "edges": [
    {
      "source": "worker1",
      "target": "aggregator",
      "edge_type": "aggregate",
      "binary": 1,
      "weight": 1.0,
      "message_count": null,
      "token_count": null,
      "stage": null
    }
  ],
  "active_nodes": ["worker1", "aggregator"],
  "adjacency": [[0, 1], [0, 0]],
  "node_order": ["worker1", "aggregator"]
}
```

### Weight behavior

Initial implementation:

```text
If per-edge trace token_count exists: use normalized token_count.
Else if message_count exists: use normalized message_count.
Else: use 1.0 for active edges.
```

Normalization:

```python
weight_ij = raw_weight_ij / sum(raw_weight for all active edges)
```

If there is only one edge, its normalized weight should be `1.0`.

### Acceptance check

Add a small script or unit test that loads one YAML config from `mas_pools/`, exports it, and verifies:

```text
nodes is non-empty
edges is non-empty if reports_to is non-empty
all nodes have canonical_role
all edges have edge_type
adjacency shape is N x N
```

---

## 4. Add per-edge trace logging

### Files to modify

- `src/topology/context.py`
- `src/mas/runtime.py`

### Current issue

EvoMAS records agent reports and aggregate token usage. It does not explicitly record how many dependency reports each target agent consumes from each source agent. This prevents learning edge budget labels.

### Required change in `Context`

Add a method:

```python
def add_edge_consumption(
    self,
    source_agent: str,
    target_agent: str,
    char_count: int | None = None,
    token_count: int | None = None,
    metadata: dict | None = None,
):
    """Record that target_agent consumed source_agent's report/context."""
```

This should append to `self.trace`:

```json
{
  "action": "edge_consumption",
  "source_agent": "worker1",
  "target_agent": "aggregator",
  "char_count": 1234,
  "token_count": 256,
  "metadata": {}
}
```

### Required change in runtime

Before executing an agent, find its dependencies from topology.

Pseudo-code:

```python
deps = self.mas_spec.topology.get_dependencies(agent_id)
for src in deps:
    report_text = context.reports.get(src, "")
    context.add_edge_consumption(
        source_agent=src,
        target_agent=agent_id,
        char_count=len(report_text),
        token_count=estimate_tokens(report_text),
        metadata={"source": "dependency_report"},
    )
```

Add helper:

```python
def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0
```

Do not introduce tokenizer dependency in the first implementation. Character-based approximation is enough.

### Important behavior

This trace logging must not alter agent inputs, outputs, execution order, or reward.

It only appends trace events.

### Acceptance check

Run one existing MAS config. The final context trace should contain events like:

```json
{"action": "edge_consumption", "source_agent": "worker1", "target_agent": "aggregator"}
```

---

## 5. Export graph records from evolution runs

### Files to modify

- `main.py`
- Or add a separate utility script first: `scripts/export_graph_dataset.py`

### Minimal version

Do not change the main training/evolution loop first. Add a standalone script:

```text
scripts/export_graph_dataset.py
```

Arguments:

```text
--config_path path/to/mas_config.yaml
--query "..."
--query_id "..."
--dataset "..."
--output graph_record.json
```

Behavior:

```text
1. Load MasSpec from YAML.
2. Convert to graph record with mas_spec_to_graph_record.
3. Save JSON.
```

### Full version

After final config is selected inside `main.py`, call:

```python
graph_record = mas_spec_to_graph_record(
    mas_spec=best_config,
    query=query_text,
    query_id=query_id,
    dataset=dataset_name,
    reward=best_reward,
    stats=best_stats,
    trace=context.trace if available else None,
)
```

Append each record to:

```text
$output_root/graph_dataset.jsonl
```

### Acceptance check

After running EvoMAS on a small benchmark subset, the output directory should contain:

```text
graph_dataset.jsonl
```

Each line should contain:

```text
query
nodes
edges
active_nodes
adjacency
reward
stats
```

---

## 6. Minimal pull request checklist

The PR should include:

```text
[ ] AgentSpec supports canonical_role, role_family, slot_index.
[ ] Missing canonical_role is inferred automatically.
[ ] RoutingConfig supports optional typed_edges.
[ ] Missing typed_edges is inferred from reports_to.
[ ] Graph exporter converts MasSpec to graph record.
[ ] Context trace records edge_consumption events.
[ ] A standalone graph export script exists.
[ ] Existing EvoMAS configs still run unchanged.
[ ] At least one sample exported graph JSON is included under examples/ or outputs/.
```

---

## 7. Do not implement yet

Do not train the topology adapter in this PR.

Do not replace EvoMAS evolutionary search.

Do not change reward computation.

Do not change agent execution semantics.

This implementation only adds metadata, trace logging, and graph-data export.
