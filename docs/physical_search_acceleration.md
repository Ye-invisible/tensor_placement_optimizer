# Physical search acceleration

The physical DP restricts terminal output candidates before backend evaluation when a graph output has no later consumer. A graph output reused later keeps its full producer domain. The existing final placement checks still validate returned results.

Backends may implement `evaluate_constrained_inputs(kernel, tensors, inventory, artifacts, selected, required)` to generate a filtered output frontier. The result for a surviving candidate must equal its original full-frontier result. Mimic applies the filter independently of its seeded request key, preserving latency, custody and evidence. XPU filters its existing output placement enumeration before evaluating candidates.

Backends may implement `query_cache_key(kernel, inventory, artifacts, selected)` to opt into deterministic query reuse. The key must include every dependency of feasibility, cost and returned artifacts. Mimic includes consumed input placements and custody plus requested input placements. XPU uses the entire inventory and custody signature plus requested inputs. Each kernel owns a separate LRU cache, so the kernel, tensor definitions and terminal output filter are fixed for its lifetime. Cache keys are never shared between kernels or optimization calls. Only result tuples containing a feasible result are cached.

`optimize_physical_placements(..., cost_cache_size=1024)` bounds the cache to 1024 query entries per layer. Setting it to zero disables query reuse. This is an entry limit, so memory also depends on frontier sizes. `stats.cost_queries` counts actual backend calls and `stats.cost_cache_hits` counts reused calls. Candidate-processing counters include cached candidates.

Placement legality uses precomputed sets. Immutable Placement values cache their hash. Public serialization and equality retain their existing representation, and pickle omits process-specific cached hashes.

Validation includes legacy full-frontier versus accelerated exact-search comparisons across 20 seeds, terminal outputs with later consumers, custody-sensitive cache keys, eviction with a one-entry cache, candidate evidence equality, and placement serialization. The real workload runner preserves the full placement domain, final DRAM requirements, and fixed-path replay. Result files are under `artifacts/deepseek_glm_inputs/mimic_optimized` and `artifacts/xpu-experiments/*optimized.json`.
