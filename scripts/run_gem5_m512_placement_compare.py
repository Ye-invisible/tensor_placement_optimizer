"""gem5 comparison for core0, EE, and mesh-as-line M-shard GEMM chains."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import ml_dtypes
import numpy as np
import sunsim
import tilelang
import tilelang.language as T
from tilelang.layout import make_zz_layout


M, K, N, BLOCK = 512, 128, 128, 32
MESH = (4, 4)


def _core0_gemm():
    @T.prim_func
    def main(X: T.MeshTensor((M, K), T.placement.replicated(), T.bfloat16, layout=make_zz_layout((M, K))),
             W: T.MeshTensor((K, N), T.placement.replicated(), T.bfloat16, layout=make_zz_layout((K, N))),
             Y: T.MeshTensor((M, N), T.placement.replicated(), T.bfloat16, layout=make_zz_layout((M, N)))):
        with T.Kernel(T.mesh_ncores()) as cid:
            if cid == 0:
                x = T.alloc_shared((BLOCK, K), T.bfloat16)
                w = T.alloc_shared((K, BLOCK), T.bfloat16)
                acc = T.alloc_shared((BLOCK, BLOCK), T.float32)
                out = T.alloc_shared((BLOCK, BLOCK), T.bfloat16)
                for bm, bn in T.Grid(M // BLOCK, N // BLOCK):
                    T.clear(acc)
                    T.copy(X[bm * BLOCK:(bm + 1) * BLOCK, :], x)
                    T.copy(W[:, bn * BLOCK:(bn + 1) * BLOCK], w)
                    T.gemm(x, w, acc)
                    for i, j in T.Tiles((BLOCK, BLOCK), parallel=True):
                        out[i, j] = T.Cast(T.bfloat16, acc[i, j])
                    T.copy(out, Y[bm * BLOCK:(bm + 1) * BLOCK, bn * BLOCK:(bn + 1) * BLOCK])
    return main


def _mesh_line_gemm():
    @T.prim_func
    def main(X: T.MeshTensor((M, K), T.placement.mesh_as_line(0), T.bfloat16, layout=make_zz_layout((M, K))),
             W: T.MeshTensor((K, N), T.placement.replicated(), T.bfloat16, layout=make_zz_layout((K, N))),
             Y: T.MeshTensor((M, N), T.placement.mesh_as_line(0), T.bfloat16, layout=make_zz_layout((M, N)))):
        with T.Kernel(T.mesh_ncores()):
            x = T.alloc_shared((BLOCK, K), T.bfloat16)
            w = T.alloc_shared((K, BLOCK), T.bfloat16)
            acc = T.alloc_shared((BLOCK, BLOCK), T.float32)
            out = T.alloc_shared((BLOCK, BLOCK), T.bfloat16)
            T.copy(X, x)
            for bn in T.serial(N // BLOCK):
                T.clear(acc)
                T.copy(W[:, bn * BLOCK:(bn + 1) * BLOCK], w)
                T.gemm(x, w, acc)
                for i, j in T.Tiles((BLOCK, BLOCK), parallel=True):
                    out[i, j] = T.Cast(T.bfloat16, acc[i, j])
                T.copy(out, Y[:, bn * BLOCK:(bn + 1) * BLOCK])
    return main


def _pointwise(kind: str, placement_kind: str):
    placement = {
        "core0": T.placement.replicated,
        "ee": lambda: T.placement.full_shard(0, 1),
        "exact": lambda: T.placement.mesh_as_line(0),
    }[placement_kind]
    if placement_kind == "core0":
        @T.prim_func
        def main(X: T.MeshTensor((M, N), T.placement.replicated(), T.bfloat16, layout=make_zz_layout((M, N))),
                 Y: T.MeshTensor((M, N), T.placement.replicated(), T.bfloat16, layout=make_zz_layout((M, N)))):
            with T.Kernel(T.mesh_ncores()) as cid:
                if cid == 0:
                    x = T.alloc_shared(X.local_shape, T.bfloat16)
                    y = T.alloc_shared(Y.local_shape, T.bfloat16)
                    T.copy(X, x)
                    for i, j in T.Tiles(Y.local_shape, parallel=True):
                        value = T.Cast(T.float32, x[i, j])
                        y[i, j] = T.Cast(T.bfloat16, value / (1.0 + T.exp(-value))) if kind == "silu" else T.Cast(T.bfloat16, T.max(value, 0.0))
                    T.copy(y, Y)
        return main
    if placement_kind == "ee":
        @T.prim_func
        def main(X: T.MeshTensor((M, N), T.placement.full_shard(0, 1), T.bfloat16, layout=make_zz_layout((M, N))),
                 Y: T.MeshTensor((M, N), T.placement.full_shard(0, 1), T.bfloat16, layout=make_zz_layout((M, N)))):
            with T.Kernel(T.mesh_ncores()):
                x = T.alloc_shared(X.local_shape, T.bfloat16)
                y = T.alloc_shared(Y.local_shape, T.bfloat16)
                T.copy(X, x)
                for i, j in T.Tiles(Y.local_shape, parallel=True):
                    value = T.Cast(T.float32, x[i, j])
                    y[i, j] = T.Cast(T.bfloat16, value / (1.0 + T.exp(-value))) if kind == "silu" else T.Cast(T.bfloat16, T.max(value, 0.0))
                T.copy(y, Y)
        return main
    @T.prim_func
    def main(X: T.MeshTensor((M, N), T.placement.mesh_as_line(0), T.bfloat16, layout=make_zz_layout((M, N))),
             Y: T.MeshTensor((M, N), T.placement.mesh_as_line(0), T.bfloat16, layout=make_zz_layout((M, N)))):
        with T.Kernel(T.mesh_ncores()) as cid:
            x = T.alloc_shared(X.local_shape, T.bfloat16)
            y = T.alloc_shared(Y.local_shape, T.bfloat16)
            T.copy(X, x)
            for i, j in T.Tiles(Y.local_shape, parallel=True):
                value = T.Cast(T.float32, x[i, j])
                y[i, j] = T.Cast(T.bfloat16, value / (1.0 + T.exp(-value))) if kind == "silu" else T.Cast(T.bfloat16, T.max(value, 0.0))
            T.copy(y, Y)
    return main


def _compile(func):
    return tilelang.compile(func, target="sunmmio", execution_backend="sunmmio_sunsim")


def _output_data(marker, *, core0=False):
    if marker.data is not None:
        return marker.data.astype(np.float32)
    if core0 and marker.raw_slots:
        return np.frombuffer(marker.raw_slots[0], dtype=ml_dtypes.bfloat16, count=M * N).reshape(M, N).astype(np.float32)
    raise RuntimeError("no reassembled output available")


def main():
    from samples.placement_optimizer_blocks.gemm_allgather_strategies import gemm_local
    rng = np.random.default_rng(42)
    x = rng.normal(0, 0.05, (M, K)).astype(ml_dtypes.bfloat16)
    w = rng.normal(0, 0.03, (K, N)).astype(ml_dtypes.bfloat16)
    gemm_reference = (x.astype(np.float32) @ w.astype(np.float32)).astype(
        ml_dtypes.bfloat16
    ).astype(np.float32)
    silu_reference = gemm_reference / (1.0 + np.exp(-gemm_reference))
    expected = np.maximum(silu_reference, 0).astype(ml_dtypes.bfloat16).astype(
        np.float32
    )
    specs = {
        "core0": (T.placement.replicated(), T.placement.replicated(), T.placement.replicated(), _core0_gemm, True),
        "ee": (T.placement.row_shard(0), T.placement.col_shard(1), T.placement.full_shard(0, 1), gemm_local, False),
        "exact_mesh_line": (T.placement.mesh_as_line(0), T.placement.replicated(), T.placement.mesh_as_line(0), _mesh_line_gemm, False),
    }
    report = {"shape": {"M": M, "K": K, "N": N}, "paths": {}}
    for name, (xp, wp, yp, gemm_factory, is_core0) in specs.items():
        try:
            x_in = sunsim.Input(x, placement=xp, layout=sunsim.layout.blockwise(dims=(0, 1)))
            w_in = sunsim.Input(w, placement=wp, layout=sunsim.layout.blockwise(dims=(0, 1)))
            y = sunsim.Output((M, N), ml_dtypes.bfloat16, placement=yp, layout=sunsim.layout.blockwise(dims=(0, 1)))
            z = sunsim.Output((M, N), ml_dtypes.bfloat16, placement=yp, layout=sunsim.layout.blockwise(dims=(0, 1)))
            out = sunsim.Output((M, N), ml_dtypes.bfloat16, placement=yp, layout=sunsim.layout.blockwise(dims=(0, 1)))
            placement_kind = {"core0": "core0", "ee": "ee", "exact_mesh_line": "exact"}[name]
            kernels = (_compile(gemm_factory(M, K, N) if name == "ee" else gemm_factory()), _compile(_pointwise("silu", placement_kind)), _compile(_pointwise("relu", placement_kind)))
            work = Path("/tmp/gem5-placement-compare") / name
            stream = None
            results = []
            for kernel, args in zip(kernels, ((x_in, w_in, y), (y, z), (z, out)), strict=True):
                results.append(kernel(*args, mesh=MESH, timeout=600, working_dir=work / str(len(results))))
            if any(result.exit_code != 0 for result in results):
                raise RuntimeError("gem5 returned nonzero exit code")
            actual = _output_data(out, core0=is_core0)
            np.testing.assert_allclose(actual, expected, rtol=8e-2, atol=3e-1)
            report["paths"][name] = {"status": "ok", "launch_cycles": [r.stats.cycles for r in results], "total_cycles": sum(r.stats.cycles for r in results), "max_abs_error": float(np.max(np.abs(actual - expected)))}
        except Exception as error:
            report["paths"][name] = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
        print(json.dumps({name: report["paths"][name]}), flush=True)
    Path("/tmp/gem5-placement-compare-result.json").write_text(json.dumps(report, indent=2) + "\n")
    if any(row["status"] != "ok" for row in report["paths"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
