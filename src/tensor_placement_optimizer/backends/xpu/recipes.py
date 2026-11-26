from __future__ import annotations

from dataclasses import dataclass


RECIPE_CATALOG_VERSION = "xpu-recipe-catalog/2"


@dataclass(frozen=True)
class RecipePlan:
    """A validated XPU mapping family to evaluate for a fixed boundary."""

    id: str
    mapping_mode: str


def recipe_plans(operation: str) -> tuple[RecipePlan, ...]:
    # XPU performs the final shape/hardware compatibility checks and binds the
    # concrete authored recipe for each mapping family.
    family = "pointwise" if operation in {"gelu", "silu", "relu"} else "dense"
    return (
        RecipePlan(f"{family}-core0", "core0"),
        RecipePlan(f"{family}-batch-shard", "all_cores_batch"),
        RecipePlan(f"{family}-query-shard", "all_cores_query"),
    )
