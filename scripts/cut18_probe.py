import independent_layer0 as L
from archlab.application.card_stage_chain import ImportedCardStage
from archlab.application.card_stage_partition import partition_imported_card_stage
from archlab.ir.semantic import SemanticKind
import multiprocessing as mp
import sys
program=L.session.source.program
groups=[]
labels=[]
probe='--probe' in sys.argv
for name,segment in zip(L.names,L.m._segments):
    ops=segment.operations
    cuts={0,len(ops)}
    if name in ('qb','index_k','dense') or (probe and name in ('absorb','sparse_mla','v_up')):
        for i,o in enumerate(ops):
            if o.kind==SemanticKind.CONTRACTION:
                cuts.update((i,i+1))
                if probe and name in ('absorb','sparse_mla','v_up'):
                    break
    for i,j in zip(sorted(cuts),sorted(cuts)[1:]):
        groups.append(tuple(o.id for o in ops[i:j]))
        labels.append(name if len(cuts)==2 else f'{name}_{i}')
part=partition_imported_card_stage(ImportedCardStage(program,program.external_tensor_ids),
    handoff_memory='dram',operation_groups=tuple(groups))
L.names=labels
L.p,L.d,L.m=L.session._build_physical_partition(part,'segment')
L.m=L.m.for_placement_domains(L.d)
L.t=L.p.tensors_by_id
L.out=L.root/('cut_probe' if probe else 'cut23')
L.out.mkdir(exist_ok=True)
print(labels)
if __name__=='__main__':
    todo=[]
    for i,n in enumerate(labels):
        k=L.p.kernels[i]
        if probe:
            if n.startswith(('absorb_','sparse_mla_','v_up_')) and len(groups[i])==1:
                todo.append(i)
        elif (L.root/'full18'/f'{n}.json').exists():
            import shutil
            shutil.copyfile(L.root/'full18'/f'{n}.json',L.out/f'{n}.json')
        else:
            todo.append(i)
        if i in todo: print(n,k.inputs,k.outputs,[len(L.domain(x)) for x in k.inputs])
    with mp.get_context('fork').Pool(8) as pool:
        list(pool.imap_unordered(L.build,todo))
