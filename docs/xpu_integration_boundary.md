# XPU Integration Boundary

> Historical 2.6.6 private-integration boundary. The active 2.7.0 public API
> migration is documented in `xpu_2_7_migration_zh.md`.

## Invariant

The optimizer never modifies vendored XPU source. Runtime validation requires:

```text
revision = 2a6d3a74a5390e781f654863e31f72f57cb5917a
tracked XPU worktree = clean
```

## Native Workload Input

Production intake uses XPU's supported Torch path:

```text
saved PT2 bytes
  -> load_exported_program_bytes
  -> import_exported_semantic_program
  -> source facts + SemanticProgram
```

Whole-program evaluation uses `schedule_exported_card` with the PT2 embedded
`xroof.card.json` profile. Kernel/segment evaluation uses XPU-produced semantic
stages and `schedule_imported_semantic_card`.

The optimizer does not parse ATen graphs or reconstruct parameter, state,
alias, or mutation semantics outside XPU.

## Core Decoupling

Modules outside `backends/xpu` do not import `xpu_roofline`. They depend only
on declarative placements, mapping contracts, transition results, and opaque
backend artifacts.

## Historical Pinned Private Surface

Distributed handoff and mapping projection currently require pinned XPU
application/compiler APIs:

```text
prepare_card_mapping
schedule_prepared_card
terminal_card_handoff_source_states
distributed_card_handoff_states
bind_card_mapping
MappingPolicy.rule_for_operation
```

These calls are confined to the XPU backend and are revision-pinned. They are
not considered stable public APIs. A future `XpuRuntimeFacade` should be the
only module importing them.

## Known Hardware Coupling

The validated adapter currently supports only A4E and contains assumptions for
its 4x4/16-member core topology and named RSRAM endpoints. These assumptions
must be replaced by resolved execution-group/member facts before supporting
another hardware product.

## Prohibited Shortcuts

- editing XPU to expose an optimizer-specific path;
- manually interpreting PT2 operation semantics in the generic optimizer;
- fabricating boundary states without producer custody;
- treating a schedulable collective as a completed placement without terminal
  publication and consumer handoff;
- silently mapping generic row/col placement to XPU's flattened core axis.
