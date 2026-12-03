from __future__ import annotations

from heapq import heappop, heappush

from .model import KernelSpec, OptimizationProblem


def stable_topological_kernels(
    problem: OptimizationProblem,
) -> tuple[KernelSpec, ...]:
    """Return one deterministic serial order for a kernel DAG."""
    tensor_ids = set(problem.tensors_by_id)
    graph_inputs = set(problem.graph_inputs)
    if not graph_inputs <= tensor_ids:
        missing = sorted(graph_inputs - tensor_ids)
        raise ValueError(f"graph inputs name undeclared tensors: {missing}")

    kernel_ids = [kernel.id for kernel in problem.kernels]
    if len(set(kernel_ids)) != len(kernel_ids):
        raise ValueError("kernel ids must be unique")

    producer = {}
    for index, kernel in enumerate(problem.kernels):
        unknown = (set(kernel.inputs) | set(kernel.outputs)) - tensor_ids
        if unknown:
            raise ValueError(
                f"kernel {kernel.id!r} references undeclared tensors: "
                f"{sorted(unknown)}"
            )
        overwritten_inputs = set(kernel.outputs) & graph_inputs
        if overwritten_inputs:
            raise ValueError(
                f"kernel {kernel.id!r} overwrites graph inputs: "
                f"{sorted(overwritten_inputs)}"
            )
        for tensor_id in kernel.outputs:
            previous = producer.get(tensor_id)
            if previous is not None:
                raise ValueError(
                    f"tensor {tensor_id!r} has multiple producers: "
                    f"{problem.kernels[previous].id!r}, {kernel.id!r}"
                )
            producer[tensor_id] = index

    dependencies = [set() for _kernel in problem.kernels]
    consumers = [[] for _kernel in problem.kernels]
    for index, kernel in enumerate(problem.kernels):
        for tensor_id in kernel.inputs:
            if tensor_id in graph_inputs:
                continue
            source = producer.get(tensor_id)
            if source is None:
                raise ValueError(
                    f"kernel {kernel.id!r} reads tensor {tensor_id!r} "
                    "without a graph input or producer"
                )
            dependencies[index].add(source)
        for source in dependencies[index]:
            consumers[source].append(index)

    ready = []
    for index, predecessors in enumerate(dependencies):
        if not predecessors:
            heappush(ready, index)

    ordered = []
    while ready:
        index = heappop(ready)
        ordered.append(problem.kernels[index])
        for consumer in consumers[index]:
            dependencies[consumer].remove(index)
            if not dependencies[consumer]:
                heappush(ready, consumer)

    if len(ordered) != len(problem.kernels):
        cyclic = [
            problem.kernels[index].id
            for index, predecessors in enumerate(dependencies)
            if predecessors
        ]
        raise ValueError(
            "kernel graph contains a cycle involving: "
            + ", ".join(cyclic)
        )
    return tuple(ordered)
