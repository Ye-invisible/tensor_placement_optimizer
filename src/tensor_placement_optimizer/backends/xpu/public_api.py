"""Load the installed simulator's public placed-block contract in one place.

This module does not use the revision-pinned private mapping adapter. It is the
first integration boundary, not an implementation of the DP-to-inventory bridge.
"""
from dataclasses import dataclass
from importlib import import_module
from typing import Callable


PUBLIC_CLIENT_CONTRACT = "xpu-public-placed-block-client/1"


@dataclass(frozen=True)
class PublicXpuApi:
    engine_version: str
    module_path: str
    open_placed_block: Callable
    PhysicalPlacement: type
    SourceInventoryEntry: type
    InvalidPlacementRequest: type
    UnsupportedPlacementContract: type
    InfeasiblePlacementTransition: type
    InternalXpuError: type

    @property
    def identity(self) -> str:
        # Client identity only; a cost cache also needs hardware, timing data,
        # block and the full source/requested inventory. Paths are provenance.
        return f"{PUBLIC_CLIENT_CONTRACT}:engine={self.engine_version}"


def load_public_xpu_api() -> PublicXpuApi:
    """Use the installed Python package, without changing sys.path or Git pins.

    Import/contract failures are setup errors. Actual evaluation exceptions are
    left untouched: an implementation error must not become an infeasible label.
    """
    try:
        engine = import_module("xpu_roofline")
        version = import_module("xpu_roofline._version").__version__
        blocks = import_module("xpu_roofline.application.placed_block")
        contracts = import_module("xpu_roofline.application.placed_block_contracts")
    except (ImportError, AttributeError) as error:
        raise RuntimeError(
            "Install an XPU wheel exposing the public placed-block API; "
            "the revision-pinned private adapter is not a fallback"
        ) from error
    names = ("PhysicalPlacement", "SourceInventoryEntry", "InvalidPlacementRequest",
             "UnsupportedPlacementContract", "InfeasiblePlacementTransition", "InternalXpuError")
    missing = [name for name in names if not hasattr(contracts, name)]
    if not callable(getattr(blocks, "open_placed_block", None)):
        missing.append("open_placed_block")
    result_type = getattr(contracts, "PlacedBlockCostResult", None)
    if not hasattr(result_type, "state_signature") or not hasattr(result_type, "to_dict"):
        missing.append("PlacedBlockCostResult.state_signature/to_dict")
    fields = getattr(result_type, "__dataclass_fields__", {})
    for name in ("latency_ns", "retained_inputs", "outputs", "next_inventory", "evidence_digest", "metrics"):
        if name not in fields:
            missing.append("PlacedBlockCostResult." + name)
    if missing:
        raise RuntimeError("Unsupported public XPU contract: " + ", ".join(missing))
    return PublicXpuApi(str(version), str(getattr(engine, "__file__", "")),
                        blocks.open_placed_block,
                        *(getattr(contracts, name) for name in names))
