export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo 18 {3,4,qb}_{32_1,128_1,128_2} | xargs -P 10 -n1 bash -c '.venv-pt2/bin/python -u scripts/supplement_baselines.py "$1" >artifacts/supplement/${1}_baseline.log 2>&1; echo status $? "$1"' _
