"""Shared upper-bound options for physical placement searches."""

_WIDTHS = {"combined": 4, "full-inherit": None, "beam-1": 1, "beam-4": 4, "off": 0}


def add_baseline_options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--baseline", choices=tuple(_WIDTHS),
                       help="Upper-bound strategy before DP (default combined: full-inherit and beam-4).")
    group.add_argument("--incumbent-beam-width", type=int, default=None,
                       help="Custom baseline beam width (0 disables the baseline).")


def resolve_baseline(parser, args):
    if args.incumbent_beam_width is not None and args.incumbent_beam_width < 0:
        parser.error("--incumbent-beam-width must be nonnegative")
    if args.beam_width is not None:
        if args.baseline and args.baseline != "off":
            parser.error("--beam-width runs beam-only search and conflicts with --baseline")
        return None, None
    if args.baseline is None and args.incumbent_beam_width is None:
        return "combined", 4
    width = _WIDTHS.get(args.baseline, args.incumbent_beam_width)
    if width == 0:
        return None, None
    return args.baseline or f"beam-{width}", width
