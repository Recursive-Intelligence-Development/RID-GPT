"""Recursive Intelligence Development capability-weaving compiler.

The compiler expands a verified capability dependency graph into staged,
compositional training records. It never invents answers: every leaf example
must be supplied with its own target and evidence by the dataset author.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

GRAPH_FORMAT = "rid-gpt-capability-graph-v1"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compile_capability_graph(payload: dict, *, max_depth: int) -> tuple[str, dict]:
    """Compile recursively dependent skills into compositional training records.

    A capability is eligible only when all dependencies are eligible. Its
    weave record contains the verified demonstrations from its complete
    prerequisite closure, in dependency order, followed by its own examples.
    """
    if not isinstance(payload, dict) or payload.get("format") != GRAPH_FORMAT:
        raise ValueError(f"capability graph must use {GRAPH_FORMAT}")
    if type(max_depth) is not int or max_depth < 0:
        raise ValueError("max_depth must be a non-negative integer")
    raw_nodes = payload.get("capabilities")
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise ValueError("capabilities must be a non-empty list")

    nodes: dict[str, dict] = {}
    for index, node in enumerate(raw_nodes):
        if not isinstance(node, dict):
            raise ValueError(f"capability {index} must be an object")
        identifier = node.get("id")
        name = node.get("name")
        dependencies = node.get("depends_on", [])
        examples = node.get("examples")
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError(f"capability {index} requires a non-empty id")
        if identifier in nodes:
            raise ValueError(f"duplicate capability id: {identifier}")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"capability {identifier} requires a name")
        if not isinstance(dependencies, list) or any(not isinstance(x, str) for x in dependencies):
            raise ValueError(f"capability {identifier} depends_on must be a list of IDs")
        if len(set(dependencies)) != len(dependencies) or identifier in dependencies:
            raise ValueError(f"capability {identifier} has duplicate or self dependencies")
        if not isinstance(examples, list) or not examples:
            raise ValueError(f"capability {identifier} requires at least one verified example")
        clean_examples = []
        for example in examples:
            if not isinstance(example, dict):
                raise ValueError(f"examples for {identifier} must be objects")
            values = [example.get(key) for key in ("prompt", "target", "evidence")]
            if any(not isinstance(value, str) or not value.strip() for value in values):
                raise ValueError(f"each example for {identifier} requires prompt, target and evidence")
            clean_examples.append({key: example[key].strip() for key in ("prompt", "target", "evidence")})
        nodes[identifier] = {
            "id": identifier,
            "name": name.strip(),
            "depends_on": list(dependencies),
            "examples": clean_examples,
        }

    for node in nodes.values():
        missing = set(node["depends_on"]) - nodes.keys()
        if missing:
            raise ValueError(f"capability {node['id']} has unknown dependencies: {sorted(missing)}")

    state: dict[str, int] = {}
    ordered: list[str] = []
    depths: dict[str, int] = {}

    def visit(identifier: str) -> int:
        if state.get(identifier) == 1:
            raise ValueError(f"capability dependency cycle detected at {identifier}")
        if state.get(identifier) == 2:
            return depths[identifier]
        state[identifier] = 1
        dependency_depths = [visit(dep) for dep in nodes[identifier]["depends_on"]]
        depth = 0 if not dependency_depths else 1 + max(dependency_depths)
        state[identifier] = 2
        depths[identifier] = depth
        ordered.append(identifier)
        return depth

    for identifier in nodes:
        visit(identifier)

    records: list[str] = []
    included: list[dict] = []
    for identifier in ordered:
        node = nodes[identifier]
        if depths[identifier] > max_depth:
            continue
        closure: list[str] = []

        def add_closure(current: str) -> None:
            for dependency in nodes[current]["depends_on"]:
                if dependency not in closure:
                    add_closure(dependency)
                    closure.append(dependency)

        add_closure(identifier)
        for example_index, example in enumerate(node["examples"], 1):
            stages = []
            for dependency in closure:
                dep_node = nodes[dependency]
                # Include every verified prerequisite example, not a model-generated answer.
                for dep_index, dep_example in enumerate(dep_node["examples"], 1):
                    stages.append(
                        f"Stage: {dep_node['name']} (example {dep_index})\n"
                        f"Task: {dep_example['prompt']}\n"
                        f"Verified result: {dep_example['target']}\n"
                        f"Evidence: {dep_example['evidence']}"
                    )
            stages.append(
                f"Stage: {node['name']} (example {example_index})\n"
                f"Task: {example['prompt']}\n"
                f"Verified result: {example['target']}\n"
                f"Evidence: {example['evidence']}"
            )
            record = (
                "### RID recursive capability weave\n"
                f"Capability: {node['name']} [{identifier}]\n"
                f"Recursion depth: {depths[identifier]}\n"
                "Apply the prerequisite capabilities in order, then complete the target capability.\n\n"
                + "\n\n".join(stages)
            )
            records.append(record)
            included.append({
                "capability_id": identifier,
                "example_index": example_index,
                "dependency_closure": closure,
                "depth": depths[identifier],
                "record_sha256": _sha256(record.encode("utf-8")),
            })

    if not records:
        raise ValueError("no capability records fit the requested max_depth")
    corpus = "\n\n".join(records) + "\n"
    manifest = {
        "format": "rid-gpt-recursive-weave-manifest-v1",
        "graph_sha256": _sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")),
        "max_depth": max_depth,
        "capability_count": len(nodes),
        "capability_order": ordered,
        "capability_depths": depths,
        "included_record_count": len(records),
        "included_records": included,
        "corpus_sha256": _sha256(corpus.encode("utf-8")),
        "principle": "A capability is trained through the recursively expanded closure of its prerequisites, not as an isolated topic.",
        "limitations": [
            "The compiler structures supplied demonstrations; it does not prove that a model has acquired a capability.",
            "All example targets and evidence must be independently validated before inclusion.",
            "The model still optimizes next-token prediction; this CLI does not add a symbolic planner or guarantee compositional reasoning.",
        ],
    }
    return corpus, manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile a Recursive Intelligence Development capability graph and train on its recursive capability weaves."
    )
    parser.add_argument("--capability-graph", required=True, help="JSON capability DAG with verified examples")
    parser.add_argument("--base-corpus", required=True, help="Existing UTF-8 curriculum corpus")
    parser.add_argument("--output-dir", required=True, help="New or empty directory for compiled inputs and run evidence")
    parser.add_argument("--depth", type=int, default=2, help="Maximum dependency depth to weave (root capabilities have depth 0)")
    args, remaining = parser.parse_known_args()

    graph_path = Path(args.capability_graph)
    base_path = Path(args.base_corpus)
    output_dir = Path(args.output_dir)
    if not graph_path.is_file() or not base_path.is_file():
        parser.error("--capability-graph and --base-corpus must exist")
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error("--output-dir must be new or empty")
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        payload = json.loads(graph_path.read_text(encoding="utf-8"))
        weave_text, manifest = compile_capability_graph(payload, max_depth=args.depth)
        base_text = base_path.read_text(encoding="utf-8")
        if not base_text.strip():
            raise ValueError("base corpus must not be empty")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    compiled_corpus = output_dir / "rid-recursive-weave-corpus.txt"
    compiled_corpus.write_text(base_text.rstrip() + "\n\n" + weave_text, encoding="utf-8")
    manifest.update({
        "base_corpus_sha256": _sha256(base_text.encode("utf-8")),
        "capability_graph_file_sha256": _sha256(graph_path.read_bytes()),
        "compiled_training_corpus_sha256": _sha256(compiled_corpus.read_bytes()),
    })
    (output_dir / "rid-recursive-weave-manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # Delegate the actual checkpointed training/evaluation cycle to the existing
    # runner, replacing only its base corpus with the compiled recursive corpus.
    forwarded = []
    skip = False
    for item in remaining:
        if skip:
            skip = False
            continue
        if item == "--base-corpus":
            skip = True
            continue
        forwarded.append(item)
    cycle_dir = output_dir / "cycle"\n    sys.argv = ["rid-gpt-recursive-cycle", "--base-corpus", str(compiled_corpus), "--output-dir", str(cycle_dir), *forwarded]
    from .recursive_cli import main as run_cycle
    run_cycle()


if __name__ == "__main__":
    main()
