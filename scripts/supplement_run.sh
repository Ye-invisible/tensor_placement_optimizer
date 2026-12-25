export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for case in {3,4,qb}_{32_1,128_1,128_2}; do echo "$case auto"; done
for case in 3_32_1 4_32_1 qb_32_1; do for mode in inherit group plain transition fixed; do echo "$case $mode"; done; done
