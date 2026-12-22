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
            trials.append(dict(cuts=cuts, latency_ns=cost))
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
