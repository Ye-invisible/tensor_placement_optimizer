import ast,glob
for f in glob.glob('artifacts/full13_exact/*.log'):
 a=[ast.literal_eval(x) for x in open(f) if x.startswith("{'kernel_id'")]
 print(f,[(r['input_combinations'],r['retained_states'],round(r['elapsed_seconds'])) for r in a],open(f).readlines()[-1][:16])
