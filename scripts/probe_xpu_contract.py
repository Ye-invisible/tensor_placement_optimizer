"""Check placement construction without scheduling a kernel."""
import json
from archlab.application.placed_block_contracts import PhysicalPlacement

cases = [
    dict(owner="core0"),
    dict(owner="core1"),
    dict(owner="all_cores", mesh_shape={"row": 4, "col": 4}, replication_axes=("row", "col")),
    dict(owner="all_cores", members=[0, 1, 4, 5]),
    dict(owner="all_cores", mesh_shape={"row": 4, "col": 4}, replication_axes=("row", "col"), value_state="partial"),
]
for args in cases:
    try:
        PhysicalPlacement(memory="rsram", **args)
    except (ValueError, NotImplementedError, TypeError) as exc:
        print(json.dumps(dict(request=args, error=type(exc).__name__, reason=str(exc))))
    else:
        print(json.dumps(dict(request=args, accepted=True)))
