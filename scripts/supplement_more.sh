export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for case in {3,4,qb}_{128_1,128_2}; do
  for mode in group inherit fixed transition plain; do echo "$case $mode"; done
done | xargs -P 18 -n2 bash -c 'echo start "$@"; .venv-pt2/bin/python -u scripts/supplement_xpu.py "$1" "$2" >artifacts/supplement/$1_$2.log 2>&1; echo status $? "$@"' _
