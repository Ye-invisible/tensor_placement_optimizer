export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p artifacts/combined
for size in 32_1 128_1 128_2; do for mode in fixed semantic; do echo "4_$size $mode"; done; done |
xargs -P6 -n2 bash -c '.venv-pt2/bin/python -u scripts/supplement_xpu.py "$1" "$2" --baseline combined >artifacts/combined/$1_$2.log 2>&1; echo "$1 $2 $?"' _
