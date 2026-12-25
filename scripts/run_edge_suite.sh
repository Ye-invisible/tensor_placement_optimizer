#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS=1
out=$(mktemp -d artifacts/edge_suite.XXXXXX)
echo "$out"
for cfg in examples/real_inputs/*.yaml; do
  n=$(basename "$cfg" .yaml)
  if [[ -n ${CASES:-} && ! $n =~ $CASES ]]; then continue; fi
  src=examples/real_inputs/$(awk '/^source:/ {print $2}' "$cfg")
  case "$n" in
    glm52_dense_ffn|deepseek_compressor_projection) src=artifacts/arch_retry/$n.pt2 ;;
  esac
  .venv-pt2/bin/python scripts/run_physical_pt2_experiment.py "$src" --archlab-root ~/archlab-2.7.2-source/xpu-simulator-v2.7.2 --segmentation "${1:-auto-edges}" --initial-input-policy preplaced --output-policy retain --incumbent-beam-width 0 --transition-preselection --mapping-baseline-pruning --host-timeout-seconds "${2:-180}" --output "$out/$n.json" >"$out/$n.log" 2>&1 &
done
wait
