while true; do
  python3 scripts/supplement_summary.py && python3 scripts/supplement_report.py
  if ! grep -q '待回填|' docs/final/README.md && grep -q '状态为 .*全部完成' docs/final/README.md; then break; fi
  sleep 60
done
