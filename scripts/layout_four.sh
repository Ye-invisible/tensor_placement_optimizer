set -e
mkdir -p artifacts/layout_four
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for m in 384 256 128 32 512 1024; do
 for i in 1 2 4 5 10 13 28 29 37; do
  if [ "$m" -lt 512 ]; then echo "$m 0 $i-$i-$i"; fi
  echo "$m 1 $i-$i-$i"
 done
done | xargs -P 16 -n 3 .venv-pt2/bin/python scripts/layout_four.py
for m in 384 256 128 32; do
 for code in 13-37-37 29-37-37 13-10-10 29-28-28 10-13-13 28-29-29; do
  echo "$m 0 $code"
 done
done | xargs -P 12 -n 3 .venv-pt2/bin/python scripts/layout_four.py
python3 scripts/report_layout_four.py
