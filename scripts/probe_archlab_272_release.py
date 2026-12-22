"""Direct public-API acceptance probe for the ArchLab 2.7.2 release."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def _record(name, fn):
    try:
        value = fn()
        return {"name": name, "status": "ok", "value": value}
    except Exception as exc:
        return {"name": name, "status": "error", "error_type": type(exc).__name__, "error": str(exc)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archlab-path", type=Path, required=True)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.archlab_path))

    import archlab
    import torch
    from archlab.application import build_example_extensions
    from archlab.application.placed_block import open_placed_block
    from archlab.application.placed_block_contracts import PhysicalPlacement, SourceInventoryEntry
    from archlab.contracts.serialization import to_jsonable

    extensions = build_example_extensions(args.examples)
    hardware = {"$ref": {"provider": "examples", "id": "A4E"}}

    Relu = type("Relu", (torch.nn.Module,), {"forward": lambda self, x: torch.relu(x)})
    relu = open_placed_block(torch.export.export(Relu(), (torch.ones((32, 128), dtype=torch.bfloat16),)), hardware, extensions=extensions)
    relu_input, = relu.input_views
    dram = PhysicalPlacement("dram", "core0")
    core0 = PhysicalPlacement("rsram", "core0")
    row_axis = relu.input_views[relu_input].logical_shape[0][0]
    row = PhysicalPlacement("rsram", "all_cores", mesh_shape={"row": 4, "col": 4}, axis_bindings={"row": row_axis}, replication_axes=("col",))

    def relu_eval():
        results = relu.evaluate(source_inventory={relu_input: SourceInventoryEntry(dram, base_alignment_bytes=64)}, requested_inputs={relu_input: core0}, max_candidates=None)
        return [{"latency_ns": item.latency_ns, "outputs": {key: value.to_dict() for key, value in item.outputs.items()}, "search": item.metrics["search"]} for item in results]

    def transition_cases():
        inventory = {relu_input: SourceInventoryEntry(dram, base_alignment_bytes=64)}
        return {
            "identity": relu.estimate_transition(source_inventory=inventory, requested_inputs={relu_input: dram}).to_dict(),
            "dram_to_core0": relu.estimate_transition(source_inventory=inventory, requested_inputs={relu_input: core0}).to_dict(),
            "dram_to_allcore_row": relu.estimate_transition(source_inventory=inventory, requested_inputs={relu_input: row}).to_dict(),
        }

    def transition_matrix():
        states = {
            "dram_core0": dram,
            "rsram_core0": core0,
            "allcore_replicated": PhysicalPlacement("rsram", "all_cores", mesh_shape={"row": 4, "col": 4}, replication_axes=("row", "col")),
            "allcore_row_d0": row,
            "allcore_col_d0": PhysicalPlacement("rsram", "all_cores", mesh_shape={"row": 4, "col": 4}, axis_bindings={"col": row_axis}, replication_axes=("row",)),
            "allcore_full_d0_d1": PhysicalPlacement("rsram", "all_cores", mesh_shape={"row": 4, "col": 4}, axis_bindings={"row": row_axis, "col": relu.input_views[relu_input].logical_shape[1][0]}),
        }
        rows = []
        for source_name, source in states.items():
            for target_name, target in states.items():
                estimate = relu.estimate_transition(
                    source_inventory={relu_input: SourceInventoryEntry(source, base_alignment_bytes=64)},
                    requested_inputs={relu_input: target},
                )
                rows.append({"source": source_name, "target": target_name, **estimate.to_dict()})
        return rows

    class Matrix(torch.nn.Module):
        def forward(self, a, b):
            return a @ b

    matrix = open_placed_block(torch.export.export(Matrix(), (
        torch.ones((128, 128), dtype=torch.bfloat16), torch.ones((128, 128), dtype=torch.bfloat16))), hardware, extensions=extensions)
    left, right = matrix.input_views.values()
    mesh = {"row": 4, "col": 4}
    requested = {
        left.tensor_id: PhysicalPlacement("rsram", "all_cores", mesh_shape=mesh,
            axis_bindings={"row": left.logical_shape[0][0], "col": left.logical_shape[1][0]}),
        right.tensor_id: PhysicalPlacement("rsram", "all_cores", mesh_shape=mesh,
            axis_bindings={"row": right.logical_shape[0][0], "col": right.logical_shape[1][0]}),
    }

    def matrix_grid():
        results = matrix.evaluate(source_inventory={name: SourceInventoryEntry(place, base_alignment_bytes=64) for name, place in requested.items()}, requested_inputs=requested, max_candidates=None)
        return [{"latency_ns": item.latency_ns, "mapping": item.metrics["compute_mapping"], "search": item.metrics["search"], "outputs": {key: value.to_dict() for key, value in item.outputs.items()}} for item in results]

    def matrix_variants():
        def allcore(**kwargs):
            return PhysicalPlacement("rsram", "all_cores", mesh_shape=mesh, **kwargs)
        variants = {
            "replicated": {
                left.tensor_id: allcore(replication_axes=("row", "col")),
                right.tensor_id: allcore(replication_axes=("row", "col")),
            },
            "ee_full_k": {
                left.tensor_id: allcore(axis_bindings={"row": left.logical_shape[0][0]}, replication_axes=("col",)),
                right.tensor_id: allcore(axis_bindings={"col": right.logical_shape[1][0]}, replication_axes=("row",)),
            },
            "ii_k_shard": requested,
        }
        report = {}
        for name, placements in variants.items():
            rows = matrix.evaluate(
                source_inventory={key: SourceInventoryEntry(value, base_alignment_bytes=64) for key, value in placements.items()},
                requested_inputs=placements, max_candidates=None,
            )
            report[name] = [{
                "latency_ns": item.latency_ns,
                "output_owner": next(iter(item.outputs.values())).placement.owner,
                "output_memory": next(iter(item.outputs.values())).placement.memory,
                "mapping_mode": item.metrics["compute_mapping"].get("mode"),
                "search": item.metrics["search"],
            } for item in rows]
        return report

    payload = {
        "archlab_version": archlab.__version__,
        "module_path": archlab.__file__,
        "release_source_root": str(args.examples.parent),
        "checks": [
            _record("core0_relu_natural_frontier", relu_eval),
            _record("transition_estimate_coverage", transition_cases),
            _record("transition_estimate_matrix", transition_matrix),
            _record("fixed_k_sharded_matrix_grid", matrix_grid),
            _record("gem5_comparable_matrix_variants", matrix_variants),
        ],
        "api_presence": {
            "estimate_transition": hasattr(relu, "estimate_transition"),
            "transition_cost": hasattr(relu, "transition_cost"),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = to_jsonable(payload)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
