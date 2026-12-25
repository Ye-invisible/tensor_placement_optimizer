"""Generate legal XPU cut sets and compare independent placement searches."""
from heapq import heappop, heappush


def block_boundaries(session):
    ops = session.source.program.operations
    overrides = session.request.overrides
    forced = set(overrides.force_cuts)
    forbidden = set(overrides.forbid_cuts)
    accepted = {c.value_id: c for c in session.cut_candidates if c.accepted}
    blocks = []
    for op, following in zip(ops, ops[1:]):
        values = set(op.outputs)
        required = values & forced
        if len(required) > 1 or (required and values & forbidden):
            raise ValueError(f"conflicting cuts at {op.id}")
        if values & forbidden:
            continue
        value = next((v for v in op.outputs if v in (required or accepted)), None)
        if value is None or value not in accepted:
            continue
        # Only hide a single-use edge feeding an adjacent map.
        if (required or len(values) != 1 or value in session.source.program.result_values
                or op.kind.value not in ("map", "contraction") or following.kind.value != "map"
                or tuple(accepted[value].consumer_ids) != (following.id,)):
            blocks.append(value)
    if not forced <= set(blocks):
        raise ValueError("forced cuts must be accepted internal boundaries")
    return tuple(blocks)


def best_partition(boundaries, solve, *, forced=(), limit=16):
    """Expand one-divider changes around the cheapest measured partition."""
    fixed = set(forced)
    if not fixed.issubset(boundaries) or limit < 1:
        raise ValueError("invalid forced boundaries or partition budget")
    trials = []
    best = None
    frontier = []
    seen = set()

    def evaluate(cuts):
        nonlocal best
        if cuts in seen:
            return
        seen.add(cuts)
        try:
            result, incumbent, model = solve(cuts)
        except ValueError as error:
            if not str(error).startswith(("no feasible physical transition", "no feasible initial inventory")):
                raise
            trials.append(dict(cuts=cuts, error=str(error)))
            cost = float("inf")
        else:
            cost = result.total_latency_ns
            trial = dict(cuts=cuts, latency_ns=cost)
            if incumbent is not None and incumbent.baseline is not None:
                trial["baseline_ns"] = incumbent.baseline.total_latency_ns
            trials.append(trial)
            if best is None or cost < best[0].total_latency_ns:
                best = result, incumbent, model, cuts
        # Even an infeasible grouping may have feasible neighbors.
        heappush(frontier, (cost, len(trials), cuts))

    evaluate(boundaries)
    if limit > 1:
        evaluate(tuple(v for v in boundaries if v in fixed))
    while frontier and len(trials) < limit:
        _, _, parent = heappop(frontier)
        for divider in boundaries:
            if divider in fixed:
                continue
            selected = set(parent) ^ {divider}
            evaluate(tuple(v for v in boundaries if v in selected))
            if len(trials) >= limit:
                break
    if best is None:
        raise ValueError(f"no feasible partition among {len(trials)} trials: {trials}")
    return *best, trials


def contraction_groups(segments, contraction, split):
    """Keep launch boundaries and isolate contractions in selected launches."""
    groups = []
    for index, segment in enumerate(segments):
        pending = []
        for op in segment.operations:
            if index in split and op.kind == contraction:
                if pending:
                    groups.append(tuple(pending))
                    pending.clear()
                groups.append((op.id,))
            else:
                pending.append(op.id)
        if pending:
            groups.append(tuple(pending))
    return tuple(groups)


def best_contraction_partition(segments, contraction, solve, *, limit=16, forbidden=()):
    """Search one binary split decision per composite matrix launch.

    The existing search starts with all boundaries enabled. Here enabled
    means keeping a launch fused, so the original always wins a tie.
    """
    eligible = []
    forbidden = set(forbidden)
    for i, segment in enumerate(segments):
        ops = segment.operations
        if len(ops) < 2 or not any(op.kind == contraction for op in ops):
            continue
        if any(forbidden.intersection(a.outputs) for a, b in zip(ops, ops[1:])
               if contraction in (a.kind, b.kind)):
            continue
        eligible.append(i)

    def split(fused):
        return tuple(i for i in eligible if i not in fused)

    def evaluate(fused):
        return solve(contraction_groups(segments, contraction, split(fused)))

    result, baseline, model, fused, trials = best_partition(tuple(eligible), evaluate, limit=limit)
    for trial in trials:
        trial["split_kernels"] = split(trial.pop("cuts"))
    selected = split(fused)
    baseline_trials = [trial for trial in trials if "baseline_ns" in trial]
    return result, baseline, model, {
        "original_baseline_ns": trials[0].get("baseline_ns"),
        "best_partition_baseline": min(baseline_trials, key=lambda x: x["baseline_ns"], default=None),
        "eligible_kernels": eligible,
        "split_kernels": selected,
        "operation_groups": contraction_groups(segments, contraction, selected),
        "partition_trials": trials,
    }
