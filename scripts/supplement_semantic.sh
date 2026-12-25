export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo {4,3,qb}_{128_1,32_1,128_2} | xargs -P 9 -n1 bash -c 'mode=semantic; if [[ $1 == qb_* ]]; then mode=semantic_checked; fi; .venv-pt2/bin/python -u scripts/supplement_xpu.py "$1" "$mode" >artifacts/supplement/${1}_$mode.log 2>&1; echo "$1 $?"' _
