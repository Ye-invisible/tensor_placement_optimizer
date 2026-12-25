"""Exact min-sum elimination for explicitly local, immutable placement costs.

One variable per producer. Its value may encode multiple output placements.
A cost callback sees only its declared scope. Include every live-state constraint
as a separate factor. Stateful or opaque backends must use physical_dp.
"""
from itertools import product
from math import inf, prod


def eliminate(domains, factors, *, order=None, max_rows=1000000):
    """Factors are (ordered variable names, cost callback), inf means infeasible."""
    tables = []
    remaining = list(domains)
    trace = []
    work = peak = calls = 0

    def size(scope):
        count = prod(len(domains[n]) for n in scope)
        if count > max_rows:
            raise OverflowError(f"factor exceeds row limit: {scope}")
        return count

    if order is not None and sorted(order) != sorted(remaining):
        raise ValueError("order must cover all variables exactly once")
    for scope, cost in factors:
        scope = tuple(scope)
        if len(scope) != len(set(scope)):
            raise ValueError("duplicate variable")
        calls += size(scope)
        table = {key: cost(*key) for key in product(*(domains[n] for n in scope))}
        tables.append((scope, table))

    while remaining:
        def neighbors(name):
            return set().union(*(set(s) for s, _ in tables if name in s)) - {name}

        def weight(name):
            return prod(len(domains[n]) for n in neighbors(name))

        name = min(remaining, key=weight) if order is None else order[len(trace)]
        remaining.remove(name)
        adjacent = neighbors(name)
        boundary = tuple(n for n in remaining if n in adjacent)
        size(boundary + (name,))
        bucket = [(s, t) for s, t in tables if name in s]
        tables = [(s, t) for s, t in tables if name not in s]
        reduced, choices = {}, {}
        for key in product(*(domains[n] for n in boundary)):
            pos = dict(zip(boundary, key))
            best = inf
            for value in domains[name]:
                pos[name] = value
                work += 1
                total = sum(t[tuple(pos[n] for n in s)] for s, t in bucket)
                if total < best:
                    best, choices[key] = total, value
            reduced[key] = best
        tables.append((boundary, reduced))
        trace.append((name, boundary, choices))
        peak = max(peak, len(reduced))

    optimum = sum(t[()] for _, t in tables)
    if optimum == inf:
        raise ValueError("No feasible placement")
    plan = {}
    for name, boundary, choices in reversed(trace):
        plan[name] = choices[tuple(plan[n] for n in boundary)]
    return dict(cost=optimum, plan=plan, factor_rows=calls, combinations=work,
                peak_message_rows=peak, order=[n for n, _, _ in trace])


def serial_replay(domains, factors, checks, *, max_rows=1000000):
    """Add violated hard constraints in serial cut order, reusing local costs.

    checks contains (scope, predicate) pairs. Each predicate must depend only
    on its scope and return True for a feasible assignment. Include transient
    workspace in predicates if the cost model needs it.
    """
    from functools import lru_cache

    active = [(tuple(scope), lru_cache(None)(cost)) for scope, cost in factors]
    base_count = len(active)
    checks = [(tuple(scope), predicate) for scope, predicate in checks]
    history = []
    applied = set()
    while True:
        result = eliminate(domains, active, max_rows=max_rows)
        plan = result['plan']
        conflicts = [i for i, (scope, valid) in enumerate(checks)
                     if not valid(*(plan[n] for n in scope))]
        history.append(dict(cost=result['cost'], conflicts=conflicts,
                            combinations=result['combinations']))
        if not conflicts:
            return dict(result, rounds=history,
                        total_combinations=sum(r['combinations'] for r in history),
                        local_calls=sum(f.cache_info().misses for _, f in active[:base_count]))
        for i in conflicts:
            if i in applied:
                raise ValueError("Non-deterministic capacity check")
            applied.add(i)
            scope, valid = checks[i]
            active.append((scope, lambda *v, valid=valid: 0 if valid(*v) else inf))
