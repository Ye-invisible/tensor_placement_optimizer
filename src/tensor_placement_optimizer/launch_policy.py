"""Offline selection among measured contiguous launch policies for small graphs."""
from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True)
class Coverage:
    # Each key represents the complete external input/output placement tuple.
    separate: frozenset
    fused: frozenset
    exhaustive: bool = False

    def safe(self):
        return self.exhaustive and bool(self.separate) and self.separate <= self.fused


def eligible(plan, coverage):
    """Require a certificate for each maximal fused span, not just its pairs."""
    if set(plan) - set("01F"):
        raise ValueError("Use 0 for Connect, 1 for Cut and F for Fuse")
    start = 0
    for i, edge in enumerate(plan + "1"):
        if edge == "F":
            continue
        if i > start:
            proof = coverage.get((start, i))
            if proof is None or not proof.safe():
                return False
        start = i + 1
    return True


def candidates(launches, coverage):
    if launches < 1:
        raise ValueError("Expected at least one launch")
    for edges in product("01F" if coverage else "01", repeat=launches - 1):
        plan = "".join(edges)
        if eligible(plan, coverage):
            yield plan


def choose(records, coverage):
    if len({len(plan) for plan in records}) != 1:
        raise ValueError("Expected results for one graph")
    valid = [plan for plan, row in records.items()
             if eligible(plan, coverage) and row.get("ns") is not None and not row.get("error")]
    if not valid:
        raise ValueError("No feasible evaluated policy")
    best = min(valid, key=lambda p: (records[p]["ns"], records[p]["queries"], p.count("1"), p))
    return dict(plan=best, actions=[{"0":"Connect","1":"Cut","F":"Fuse"}[e] for e in best],
                ns=records[best]["ns"], chosen_queries=records[best]["queries"],
                total_dp_queries=sum(row["queries"] for row in records.values()))
