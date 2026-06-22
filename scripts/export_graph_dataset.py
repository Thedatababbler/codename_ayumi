#!/usr/bin/env python3
"""Export one EvoMAS MAS config as a graph-training JSON record."""

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.graph import mas_spec_to_graph_record  # noqa: E402
from src.mas.loader import load_mas_from_file  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config_path", required=True, help="Path to an EvoMAS MAS YAML/JSON config")
    parser.add_argument("--query", default=None, help="Optional query text")
    parser.add_argument("--query_id", default=None, help="Optional query ID")
    parser.add_argument("--dataset", default=None, help="Optional dataset name")
    parser.add_argument("--reward", type=float, default=None, help="Optional reward label")
    parser.add_argument("--output", required=True, help="Output JSON path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    mas_spec = load_mas_from_file(args.config_path)
    graph_record = mas_spec_to_graph_record(
        mas_spec=mas_spec,
        query=args.query,
        query_id=args.query_id,
        dataset=args.dataset,
        reward=args.reward,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(graph_record, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"Wrote graph record to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
