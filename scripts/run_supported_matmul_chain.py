"""Compare fixed placements and exact full-domain search on the supported chain."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import signal
from time import perf_counter

from tensor_placement_optimizer.backends.xpu import XpuOptimizationSession
from tensor_placement_optimizer.model import thaw
from tensor_placement_optimizer.physical_dp import optimize_physical_placements
from tensor_placement_optimizer.request import parse_optimization_request


class RecordedCosts:
    def __init__(self, provider):
        self.provider = provider
        self.all_core_results = Counter()

    def __getattr__(self, name):
        return getattr(self.provider, name)

    def evaluate_fixed_inputs(self, *args, **kwargs):
        results = self.provider.evaluate_fixed_inputs(*args, **kwargs)
        kernel = args[0]
        for result in results:
            if result.feasible and any(
                thaw(placement.attributes)['owner'] == 'all_cores'
                for _, placement in result.output_placements
            ):
                self.all_core_results[kernel.id] += 1
        return results

    def evaluate_constrained_inputs(self, kernel, tensors, inventory, artifacts, selected, required):
        return self.evaluate_fixed_inputs(
            kernel, tensors, inventory, artifacts, selected, required_outputs=required
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=Path('artifacts/supported_placement_benchmark/input.pt2'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/supported_placement_benchmark/results.json'))
    parser.add_argument('--output-policy', choices=('gather', 'retain'), default='gather')
    parser.add_argument('--host-timeout-seconds', type=int, default=300)
    parser.add_argument('--initial-input-policy', choices=('dram', 'preplaced'), default='dram')
    args = parser.parse_args()

    def timed_out(signum, frame):
        raise TimeoutError('supported placement benchmark exceeded host budget')

    signal.signal(signal.SIGALRM, timed_out)
    signal.alarm(args.host_timeout_seconds)
    session = XpuOptimizationSession.from_request(
        parse_optimization_request({'schema_version': 2, 'source': str(args.source.resolve()), 'hardware': 'A4E', 'output_policy': args.output_policy}),
        source_root=Path('third_party/xpu-simulator'),
    )
    problem, domains, provider = session.build_physical_kernel_cut_problem()
    tensors = problem.tensors_by_id

    def placement(name, storage, bindings=None):
        return next(
            value for value in domains.placements_for(tensors[name])
            if thaw(value.attributes)['storage_domain'] == storage
            and (bindings is None or thaw(value.attributes)['axis_bindings'] == bindings)
        )

    def core0(name):
        return placement(name, 'core0-rsram')

    def dram(name):
        return placement(name, 'global-dram')

    def distributed(name):
        axes = [axis for axis, _ in tensors[name].shape]
        if name == 'x':
            bindings = {'row': axes[0]}
        elif name == 'p_projection_weight':
            bindings = {'col': axes[0]}
        else:
            bindings = {'row': axes[0], 'col': axes[1]}
        return placement(name, 'all-core-rsram', bindings)

    def full_shard(name):
        axes = [axis for axis, _ in tensors[name].shape]
        # The exported Linear weight is an N×K k-major view.  Its physical
        # grid contract is row=K, col=N, unlike the M×K activation.
        bindings = (
            {'row': axes[1], 'col': axes[0]}
            if name == 'p_projection_weight'
            else {'row': axes[0], 'col': axes[1]}
        )
        return placement(name, 'all-core-rsram', bindings)

    input_delivery_matrix = {
        'EE': {'x': distributed, 'p_projection_weight': distributed},
        'II': {'x': full_shard, 'p_projection_weight': full_shard},
        'IE': {'x': full_shard, 'p_projection_weight': distributed},
        'EI': {'x': distributed, 'p_projection_weight': full_shard},
    }

    report = {
        'source': str(args.source),
        'hardware': 'A4E',
        'provider': provider.identity,
        'shape': {'M': 128, 'K': 128, 'N': 128},
        'dtype': 'bf16',
        'output_policy': args.output_policy,
        'initial_input_policy': args.initial_input_policy,
        'chain': ['matmul', 'silu', 'relu'],
        'default_initial_placements': {name: value.to_dict() for name, value in problem.initial_placements},
        'required_outputs': {name: value.to_dict() for name, value in problem.required_output_placements},
        'domain_sizes': {name: len(domains.placements_for(tensor)) for name, tensor in tensors.items()},
        'baselines': {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(report, indent=2) + '\n')

    for mode in ('dram', 'core0', 'multicore', 'EE', 'II', 'IE', 'EI'):
        inventory = dict(problem.initial_placements)
        if args.initial_input_policy == 'preplaced':
            if mode in input_delivery_matrix:
                inventory = {
                    name: input_delivery_matrix[mode][name](name)
                    for name in problem.graph_inputs
                }
            else:
                initial_choice = {'dram': dram, 'core0': core0, 'multicore': distributed}[mode]
                inventory = {name: initial_choice(name) for name in problem.graph_inputs}
        baseline_initial = {name: value.to_dict() for name, value in inventory.items()}
        artifacts = {}
        steps = []
        start = perf_counter()
        for index, kernel in enumerate(problem.kernels):
            if mode in input_delivery_matrix:
                choose = full_shard
                inputs = {
                    name: input_delivery_matrix[mode][name](name) if index == 0 else choose(name)
                    for name in kernel.inputs
                }
            else:
                choose = dram if mode == 'dram' else core0
                if mode == 'multicore' and (index < 2 or args.output_policy == 'retain'):
                    choose = distributed
                inputs = {name: choose(name) for name in kernel.inputs}
            outputs = {
                name: dram(name) if index == len(problem.kernels) - 1 and args.output_policy == 'gather' else choose(name)
                for name in kernel.outputs
            }
            results = provider.evaluate_fixed_inputs(
                kernel, tensors, inventory, artifacts, inputs, required_outputs=outputs
            )
            feasible = [result for result in results if result.feasible]
            if not feasible:
                report['baselines'][mode] = {
                    'status': 'failed', 'kernel': kernel.id,
                    'diagnostics': [message for result in results for message in result.diagnostics],
                }
                save()
                break
            result = min(feasible, key=lambda value: value.latency_ns)
            metrics = thaw(result.metrics)
            if mode in ('multicore', 'EE', 'II', 'IE', 'EI') and (index < 2 or args.output_policy == 'retain'):
                members = metrics['xpu_metrics']['compute_mapping'].get('members')
                if members is not None:
                    assert len(set(members.values())) == 16
            steps.append({
                'kernel': kernel.id, 'latency_ns': result.latency_ns,
                'inputs': {name: value.to_dict() for name, value in inputs.items()},
                'outputs': {name: value.to_dict() for name, value in result.output_placements},
                'metrics': metrics, 'evidence_digest': result.evidence_digest,
            })
            inventory.update(dict(result.retained_input_placements))
            inventory.update(dict(result.output_placements))
            artifacts.update(dict(result.retained_artifacts))
            future = {name for later in problem.kernels[index + 1:] for name in later.inputs}
            live = future | set(problem.graph_outputs)
            inventory = {name: value for name, value in inventory.items() if name in live}
            artifacts = provider.update_artifacts(
                tensors=tensors,
                live_placements=inventory,
                previous_artifacts=artifacts,
                result_artifacts=dict(result.retained_artifacts),
                changed_placements=set(inputs) | set(outputs),
            )
        else:
            report['baselines'][mode] = {
                'status': 'ok', 'latency_ns': sum(step['latency_ns'] for step in steps),
                'initial_placements': baseline_initial,
                'wall_seconds': perf_counter() - start, 'steps': steps,
            }
        print(mode, report['baselines'][mode]['status'], report['baselines'][mode].get('latency_ns'), flush=True)
        save()

    recorded = RecordedCosts(provider)
    layers = []
    start = perf_counter()
    try:
        result = optimize_physical_placements(
            problem, domains, recorded, transition_preselection=True,
            mapping_baseline_pruning=False, layer_statistics=layers,
            initial_input_policy=args.initial_input_policy,
            upper_bound_ns=min(
                baseline['latency_ns'] for baseline in report['baselines'].values()
                if baseline['status'] == 'ok'
            ),
        )
        report['optimizer'] = {
            'status': 'ok', 'search': 'exact/full',
            'latency_ns': result.total_latency_ns,
            'initial_placements': {
                name: placement.to_dict() for name, placement in result.initial_placements
            },
            'wall_seconds': perf_counter() - start,
            'stats': asdict(result.stats), 'layers': layers,
            'all_core_feasible_results': dict(recorded.all_core_results),
            'decisions': [{
                'kernel': decision.kernel_id, 'latency_ns': decision.latency_ns,
                'inputs': {name: value.to_dict() for name, value in decision.selected_input_placements},
                'outputs': {name: value.to_dict() for name, value in decision.output_placements},
                'metrics': thaw(decision.metrics),
            } for decision in result.decisions],
            'diagnostics': result.diagnostics,
        }
        for baseline in report['baselines'].values():
            if baseline['status'] == 'ok':
                assert result.total_latency_ns <= baseline['latency_ns']
        print('optimizer', result.total_latency_ns, dict(recorded.all_core_results), flush=True)
    except Exception as error:
        report['optimizer'] = {'status': 'failed', 'error': repr(error), 'layers': layers}
        raise
    finally:
        report['backend_stats'] = provider.statistics
        save()
        signal.alarm(0)


if __name__ == '__main__':
    main()
