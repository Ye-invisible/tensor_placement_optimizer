#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS=1
out=$(mktemp -d artifacts/arch_free.XXXXXX)
echo "$out"
pids=()
for cfg in examples/real_inputs/*.yaml; do
  name=$(basename "$cfg" .yaml)
  cuts=--no-kernel-cuts
  case "$name" in
    glm52_dense_ffn|deepseek_compressor_projection)
      cfg=artifacts/arch_retry/$name.yaml
      ;;
    tilelang*) .venv-pt2/bin/python artifacts/arch_exact7/tile.py strip --output "$out/$name.json" >"$out/$name.log" 2>&1 &
      pids+=($!)
      continue ;;
  esac
  .venv-pt2/bin/python -m tensor_placement_optimizer.cli "$cfg" --archlab-root ~/archlab-2.7.2-source/xpu-simulator-v2.7.2 "$cuts" --placement-set full --initial-input-policy preplaced --output-policy retain --incumbent-beam-width 0 --transition-preselection --mapping-baseline-pruning --output "$out/$name.json" >"$out/$name.log" 2>&1 &
  pids+=($!)
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit "$failed"
