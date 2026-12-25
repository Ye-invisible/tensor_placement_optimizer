export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=artifacts/supplement
while pgrep -u "$(id -u)" -f '^.venv-pt2/bin/python -u scripts/supplement_(xpu|baselines).py ' >/dev/null; do
    python3 scripts/supplement_summary.py
    sleep 60
done
bash scripts/supplement_run.sh | while read -r case mode; do
    file=0
    if [ "$mode" = auto ]; then file=result; fi
    if [ ! -s "$root/${case}_${mode}/$file.json" ]; then echo "$case $mode"; fi
done | xargs -r -P 12 -n2 bash -c '.venv-pt2/bin/python -u scripts/supplement_xpu.py "$1" "$2" >artifacts/supplement/$1_$2.retry.log 2>&1' _
python3 scripts/supplement_summary.py
