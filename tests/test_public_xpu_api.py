from types import SimpleNamespace
from dataclasses import make_dataclass
from unittest.mock import patch

import pytest

from tensor_placement_optimizer.backends.xpu.public_api import load_public_xpu_api


def modules(path="/installed/xpu_roofline/__init__.py"):
    Result = make_dataclass("Result", [(name, object) for name in (
        "latency_ns", "retained_inputs", "outputs", "next_inventory", "evidence_digest", "metrics")])
    Result.state_signature = property(lambda self: "state")
    Result.to_dict = lambda self: {}
    contracts = SimpleNamespace(PlacedBlockCostResult=Result,
        **{name: type(name, (Exception,), {}) for name in (
            "InvalidPlacementRequest", "UnsupportedPlacementContract",
            "InfeasiblePlacementTransition", "InternalXpuError")},
        PhysicalPlacement=type("PhysicalPlacement", (), {}),
        SourceInventoryEntry=type("SourceInventoryEntry", (), {}))
    blocks = SimpleNamespace(open_placed_block=lambda *a, **k: (a, k))
    return {"xpu_roofline": SimpleNamespace(__file__=path),
        "xpu_roofline._version": SimpleNamespace(__version__="2.7.0"),
        "xpu_roofline.application.placed_block": blocks,
        "xpu_roofline.application.placed_block_contracts": contracts}


def test_installed_package_contract_needs_no_git_checkout_and_preserves_arguments():
    data = modules()
    with patch("tensor_placement_optimizer.backends.xpu.public_api.import_module", side_effect=data.__getitem__), \
         patch("subprocess.run", side_effect=AssertionError("no Git or process probing")):
        api = load_public_xpu_api()
        block, hardware = object(), object()
        args, kwargs = api.open_placed_block(block, hardware, scheduler="greedy")
    assert args == (block, hardware) and kwargs == {"scheduler": "greedy"}
    assert api.engine_version == "2.7.0" and api.module_path.startswith("/installed/")


def test_missing_public_api_is_setup_error_without_private_fallback():
    with patch("tensor_placement_optimizer.backends.xpu.public_api.import_module", side_effect=ImportError("no package")):
        with pytest.raises(RuntimeError, match="not a fallback"):
            load_public_xpu_api()


def test_missing_inventory_contract_fails_before_evaluation():
    data = modules()
    del data["xpu_roofline.application.placed_block_contracts"].SourceInventoryEntry
    with patch("tensor_placement_optimizer.backends.xpu.public_api.import_module", side_effect=data.__getitem__):
        with pytest.raises(RuntimeError, match="SourceInventoryEntry"):
            load_public_xpu_api()


def test_path_is_provenance_not_client_identity():
    values = []
    for path in ("/a/package", "/b/package"):
        data = modules(path)
        with patch("tensor_placement_optimizer.backends.xpu.public_api.import_module", side_effect=data.__getitem__):
            values.append(load_public_xpu_api())
    assert values[0].identity == values[1].identity
    assert values[0].module_path != values[1].module_path


def test_internal_error_escapes_unchanged():
    data = modules()
    error = RuntimeError("real implementation fault")
    def fail(*args, **kwargs):
        raise error
    data["xpu_roofline.application.placed_block"].open_placed_block = fail
    with patch("tensor_placement_optimizer.backends.xpu.public_api.import_module", side_effect=data.__getitem__):
        api = load_public_xpu_api()
    with pytest.raises(RuntimeError) as caught:
        api.open_placed_block(object(), object())
    assert caught.value is error


def test_missing_full_inventory_result_contract_fails_before_search():
    data = modules()
    result = data["xpu_roofline.application.placed_block_contracts"].PlacedBlockCostResult
    del result.__dataclass_fields__["next_inventory"]
    with patch("tensor_placement_optimizer.backends.xpu.public_api.import_module", side_effect=data.__getitem__):
        with pytest.raises(RuntimeError, match="PlacedBlockCostResult.next_inventory"):
            load_public_xpu_api()
