"""Apply contraction search to the audited 18-launch Layer 0 ordering."""
import sys
from tensor_placement_optimizer.cli import main
from layer0_boundaries import separate_launches


def layer_segments(session):
    _, (_, _, provider) = separate_launches(session)
    return provider._segments


if __name__ == "__main__":
    raise SystemExit(main([*sys.argv[1:], "--partition-search", "contraction"],
                          launch_segments=layer_segments))
