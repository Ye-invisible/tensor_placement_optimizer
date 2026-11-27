"""Exercise the installed public API; no private scheduler/mapper imports.

This is a small real integration probe, not the production optimizer CLI and
not a calibration benchmark. Its JSON is a report, not resumable custody.
"""
import argparse
import json
from pathlib import Path

from tensor_placement_optimizer.backends.xpu.public_api import load_public_xpu_api


def run(hardware, cache_directory=None):
    import torch

    api = load_public_xpu_api()

    class Projection(torch.nn.Module):
        def forward(self, a, b):
            return a @ b

    class Activation(torch.nn.Module):
        def forward(self, hidden):
            return torch.nn.functional.silu(hidden)

    a = torch.ones(2, 32, dtype=torch.bfloat16)
    b = torch.ones(32, 64, dtype=torch.bfloat16)
    reference = {"$ref": {"provider": "examples", "id": hardware}}
    projection = api.open_placed_block(torch.export.export(Projection(), (a, b)), reference,
                                     cache_directory=cache_directory)
    activation = api.open_placed_block(
        torch.export.export(Activation(), (a @ b,)), reference, cache_directory=cache_directory)
    dram = api.PhysicalPlacement("dram", "global")
    local = api.PhysicalPlacement("rsram", "core0")
    # This example declares 64B-aligned source backings. Actual callers must
    # state their real guarantee, not assume it for unknown inventory.
    inventory = {name: api.SourceInventoryEntry(dram, base_alignment_bytes=64)
                 for name in projection.input_views}
    inputs = {name: dram for name in projection.input_views}
    output, = projection.output_views
    hidden, = activation.input_views
    final, = activation.output_views
    resident, = projection.evaluate(source_inventory=inventory, requested_inputs=inputs,
                                    requested_outputs={output: local})
    spilled, = projection.evaluate(source_inventory=inventory, requested_inputs=inputs,
                                   requested_outputs={output: dram})

    def consume(produced):
        # Preserve every other live allocation, including the original operands.
        stocks = dict(produced.next_inventory)
        stocks[hidden] = stocks.pop(output)
        return activation.evaluate(source_inventory=stocks,
            requested_inputs={hidden: local}, requested_outputs={final: local})[0]

    fast, replay, slow = consume(resident), consume(resident), consume(spilled)
    assert fast.state_signature == replay.state_signature
    assert fast.latency_ns == replay.latency_ns
    assert set(resident.next_inventory) - {output} <= set(fast.next_inventory)
    direct_ns = resident.latency_ns + fast.latency_ns
    dram_ns = spilled.latency_ns + slow.latency_ns
    assert direct_ns < dram_ns
    # The costs are additive only for these explicit serial complete-block barriers.
    return {"client_contract": api.identity, "engine_version": api.engine_version,
        "engine_module": api.module_path, "hardware": hardware,
        "workload": {"projection": "BF16 [2,32] @ [32,64]", "activation": "SiLU [2,64]"},
        "scope": "serial complete-block handoff; no cross-block overlap or global-optimum claim",
        "resident_serial_ns": direct_ns, "dram_serial_ns": dram_ns,
        "branch_replay_equal": True, "all_side_inventory_preserved": True,
        "results": {name: result.to_dict() for name, result in
            (("resident", resident), ("spilled", spilled), ("fast", fast), ("slow", slow))},
        "custody_note": "In-process opaque objects; JSON contains signatures only and cannot resume a call.",
        "cost_cache_identity": projection.cache_identity,
        "projection_request_signature": projection.request_signature(
            source_inventory=inventory, requested_inputs=inputs, requested_outputs={output: local}),
        "timing_note": "metrics.timing_summary reports selected/actual sources and fallback reasons; metrics.cache reports preparation/template reuse. No source tier is inferred from basis alone."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware", default="A4E")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-directory", type=Path)
    args = parser.parse_args()
    result = run(args.hardware, args.cache_directory)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in
        ("engine_version", "hardware", "resident_serial_ns", "dram_serial_ns", "branch_replay_equal")}))


if __name__ == "__main__":
    main()
