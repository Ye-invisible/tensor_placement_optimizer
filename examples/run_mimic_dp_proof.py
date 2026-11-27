from __future__ import annotations

import argparse
import json
from pathlib import Path

from tensor_placement_optimizer.backends.mimic_placed_block import (
    MimicPlacedBlockCostModel,
)
from tensor_placement_optimizer.io import load_problem
from tensor_placement_optimizer.physical_domain import (
    EnumeratedPhysicalPlacementDomainProvider,
    row_col_reference_domain,
)
from tensor_placement_optimizer.physical_dp import optimize_physical_placements


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("problem", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--record", type=Path, required=True)
    args = parser.parse_args()

    problem = load_problem(args.problem)
    domains = EnumeratedPhysicalPlacementDomainProvider(row_col_reference_domain())
    placement_domains = {
        tensor.id: domains.placements_for(tensor) for tensor in problem.tensors
    }
    model = MimicPlacedBlockCostModel(placement_domains, seed=args.seed)
    result = optimize_physical_placements(problem, domains, model)
    report = {
        "seed": args.seed,
        "total_latency_ns": result.total_latency_ns,
        "decisions": [{
            "kernel_id": item.kernel_id,
            "latency_ns": item.latency_ns,
            "evidence_digest": item.evidence_digest,
        } for item in result.decisions],
        "queries": model.records_as_dicts(),
    }
    args.record.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "seed": args.seed,
        "total_latency_ns": result.total_latency_ns,
        "query_count": len(model.records),
        "record": str(args.record),
    }, indent=2))


if __name__ == "__main__":
    main()
