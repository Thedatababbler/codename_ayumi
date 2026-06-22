from src.graph import mas_spec_to_graph_record
from src.mas.loader import load_mas_from_file


def test_graph_exporter_loads_existing_config():
    mas_spec = load_mas_from_file("mas_pools/bbeh/majority_vote.yaml")

    record = mas_spec_to_graph_record(
        mas_spec,
        query="Example query",
        query_id="example-1",
        dataset="bbeh_mini",
    )

    assert record["nodes"]
    assert record["edges"]
    assert all(node["canonical_role"] for node in record["nodes"])
    assert all(edge["edge_type"] for edge in record["edges"])

    node_count = len(record["nodes"])
    assert len(record["adjacency"]) == node_count
    assert all(len(row) == node_count for row in record["adjacency"])

    aggregate_edges = [
        edge
        for edge in record["edges"]
        if edge["source"] == "worker1" and edge["target"] == "aggregator"
    ]
    assert aggregate_edges
    assert aggregate_edges[0]["edge_type"] == "aggregate"
