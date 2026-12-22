"""Validate a real PT2 fixture and run full-placement mimic search and replay."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import signal
from time import perf_counter

import torch

from tensor_placement_optimizer.backends.mimic_placed_block import MimicPlacedBlockCostModel
from tensor_placement_optimizer.backends.xpu import XpuOptimizationSession
from tensor_placement_optimizer.fixed_baseline import FixedPlacementStep, execute_fixed_placement_plan
from tensor_placement_optimizer.physical_dp import optimize_physical_placements
from tensor_placement_optimizer.request import parse_optimization_request


class CountingMimicCostModel(MimicPlacedBlockCostModel):
    """Count evidence without retaining every query's full output frontier."""

    def __init__(self, placements, *, seed, transition_scale_ns=0):
        super().__init__(placements, seed=seed, transition_scale_ns=transition_scale_ns)
        self.query_count = 0
        self.returned_candidates = 0
        self.last_kernel = None

    def evaluate_fixed_inputs(self, kernel, *args, **kwargs):
        self.last_kernel = kernel.id
        results = super().evaluate_fixed_inputs(kernel, *args, **kwargs)
        self.query_count += 1
        self.returned_candidates += len(results)
        self._sessions[kernel.id].records.clear()
        return results


def timeout_handler(signum, frame):
    raise TimeoutError('search exceeded configured wall-time budget')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--timeout-seconds', type=int, default=60)
    parser.add_argument('--cost-cache-size', type=int, default=0)
    parser.add_argument('--transition-preselection', action='store_true')
    parser.add_argument('--mapping-baseline-pruning', action='store_true')
    parser.add_argument('--transition-alpha', type=float, default=1.0)
    parser.add_argument(
        '--exact-only', action='store_true',
        help='Run exact DP only; do not run beam baselines.',
    )
    parser.add_argument('--transition-scale-ns', type=int, default=0)
    parser.add_argument('--xpu-root', type=Path, default=Path('third_party/xpu-simulator'))
    args = parser.parse_args()
    if args.exact_only and args.mapping_baseline_pruning:
        parser.error('--exact-only conflicts with heuristic mapping-baseline pruning')
    if args.timeout_seconds <= 0:
        parser.error('--timeout-seconds must be positive')
    if args.cost_cache_size < 0:
        parser.error('--cost-cache-size must be nonnegative')
    if args.transition_scale_ns < 0:
        parser.error('--transition-scale-ns must be nonnegative')
    if not 0.0 <= args.transition_alpha <= 1.0:
        parser.error('--transition-alpha must be in [0, 1]')
    torch.set_num_threads(1)
    source = args.source.resolve()
    fixture_available = source.with_suffix('.fixtures.pt').exists()
    if fixture_available:
        fixtures = torch.load(source.with_suffix('.fixtures.pt'), weights_only=True)
        program = torch.export.load(source)
        actual = program.module()(*(fixtures['inputs'][name] for name in program.graph_signature.user_inputs))
        actual = actual if isinstance(actual, tuple) else (actual,)
        for result, expected in zip(actual, fixtures['outputs'].values(), strict=True):
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
    start = perf_counter()
    session = XpuOptimizationSession.from_request(
        parse_optimization_request({'schema_version': 2, 'source': str(source), 'hardware': 'A4E'}),
        source_root=args.xpu_root.resolve(),
    )
    problem, domains, _ = session.build_physical_kernel_cut_problem()
    placements = {tensor.id: domains.placements_for(tensor) for tensor in problem.tensors}
    report = {
        'source': str(source), 'pt2_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'seed': args.seed, 'placement_set': 'full', 'required_outputs': 'DRAM',
        'fixture_validation': 'exact_match' if fixture_available else 'unavailable', 'kernel_count': len(problem.kernels),
        'candidate_counts': {name: len(values) for name, values in placements.items()},
        'intake_seconds': perf_counter() - start, 'search_timeout_seconds': args.timeout_seconds,
        'cost_model': 'mimic synthetic costs', 'runs': [],
        'cost_cache_size': args.cost_cache_size,
        'transition_preselection': args.transition_preselection,
        'mapping_baseline_pruning': args.mapping_baseline_pruning,
        'transition_alpha': args.transition_alpha,
        'transition_scale_ns': args.transition_scale_ns,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGALRM, timeout_handler)
    upper_bound = None
    modes = [('exact', None)] if args.exact_only else [
        ('beam_1', 1), ('beam_4', 4), ('heuristic' if args.mapping_baseline_pruning else 'exact', None),
    ]
    for mode, width in modes:
        model = CountingMimicCostModel(placements, seed=args.seed,
                                      transition_scale_ns=args.transition_scale_ns)
        layers = []
        row = {'mode': mode, 'upper_bound_ns': upper_bound if width is None else None,
               'layers': layers}
        start = perf_counter()
        signal.alarm(args.timeout_seconds)
        try:
            result = optimize_physical_placements(
                problem, domains, model, max_labels_per_stage=width,
                upper_bound_ns=upper_bound if width is None else None,
                cost_cache_size=args.cost_cache_size, layer_statistics=layers,
                transition_preselection=args.transition_preselection,
                mapping_baseline_pruning=args.mapping_baseline_pruning,
                transition_alpha=args.transition_alpha,
            )
            signal.alarm(0)
            row.update(status='passed', search_seconds=perf_counter() - start,
                       synthetic_latency_ns=result.total_latency_ns, stats=result.stats.__dict__)
            plan = tuple(FixedPlacementStep(d.kernel_id, d.selected_input_placements, d.output_placements)
                         for d in result.decisions)
            replay = execute_fixed_placement_plan(problem, MimicPlacedBlockCostModel(
                placements, seed=args.seed, transition_scale_ns=args.transition_scale_ns
            ), plan)
            if replay.total_latency_ns != result.total_latency_ns:
                raise AssertionError('fixed-plan replay cost differs from DP cost')
            if any(dict(replay.final_inventory)[name] != placement for name, placement in problem.required_output_placements):
                raise AssertionError('replay violates required graph output placement')
            row['replay'] = 'passed'
            row['decisions'] = [
                {'kernel_id': d.kernel_id, 'synthetic_latency_ns': d.latency_ns,
                 'requested_inputs': {name: p.to_dict() for name, p in d.selected_input_placements},
                 'outputs': {name: p.to_dict() for name, p in d.output_placements}}
                for d in result.decisions
            ]
            upper_bound = min(upper_bound, result.total_latency_ns) if upper_bound is not None else result.total_latency_ns
        except TimeoutError as exc:
            row.update(status='timeout', search_seconds=perf_counter() - start, error=str(exc))
        except Exception as exc:
            row.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        finally:
            signal.alarm(0)
        row['query_count'] = model.query_count
        row['returned_candidates'] = model.returned_candidates
        row['last_kernel'] = model.last_kernel
        report['runs'].append(row)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps({'case': source.stem, **{key: value for key, value in row.items()
                         if key not in ('decisions', 'layers')}}), flush=True)
    if any(row['status'] == 'failed' for row in report['runs']):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
