export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=artifacts/supplement
for mode in auto fixed transition plain; do
 (
  while pgrep -u "$(id -u)" -f "^.venv-pt2/bin/python -u scripts/supplement_xpu.py 4_32_1 ($mode|mapping)$" >/dev/null; do sleep 20; done
  file=0
  if [ "$mode" = auto ]; then file=result; fi
  if [ ! -s "$root/4_32_1_$mode/$file.json" ]; then
    .venv-pt2/bin/python -u scripts/supplement_xpu.py 4_32_1 "$mode" >"$root/4_32_1_$mode.resume.log" 2>&1
  fi
 ) &
done
wait
