#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
out=$(mktemp -d artifacts/free_suite.XXXXXX)
echo "$out"
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for cfg in examples/real_inputs/*.yaml; do
  name=$(basename "$cfg" .yaml)
  source=$(dirname "$cfg")/$(awk '/^source:/ {print $2}' "$cfg")
  (
  baseline="$out/$name.baseline.json"
  .venv-pt2/bin/python scripts/run_lazy_fixed_baseline.py "$source" --output "$baseline" > "$out/$name.baseline.log" 2>&1 || test -s "$baseline"
  bound=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_upper_bound_ns"] or "")' "$baseline")
  args=()
  if [[ -n "$bound" ]]; then args+=(--upper-bound-ns "$bound"); fi
  .venv-pt2/bin/python scripts/run_physical_pt2_experiment.py "$source" \
    --initial-input-policy preplaced --output-policy retain --incumbent-beam-width 0 \
    --transition-preselection --mapping-baseline-pruning --host-timeout-seconds 120 \
    "${args[@]}" --output "$out/$name.json" > "$out/$name.log" 2>&1
  ) &
done
wait
for cfg in examples/real_inputs/*.yaml; do
  test -s "$out/$(basename "$cfg" .yaml).json"
done
