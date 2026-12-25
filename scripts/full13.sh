export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p artifacts/full13_exact
for size in 32 128 256 384 512 1024; do
 .venv-pt2/bin/python -u scripts/full13.py "$size" >artifacts/full13_exact/$size.log 2>&1 &
done
wait
