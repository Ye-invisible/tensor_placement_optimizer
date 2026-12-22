"""Conservative contiguous groups for the 32-token no-cast reference export."""
import hashlib

# The export computes q_norm before kv and defers latent_store padding
# until after absorb. Keep interleaved launches together.
GROUPS = (
    (5, 'mul_1', 'input_norm'),
    (6, 'einsum', 'qa'),
    (68, 'pad_2', 'kv kpe q_norm latent_store qb q_rope absorb'),
    (97, 'cat_4', 'index_k_gate index_q cache_store score_topk'),
    (708, 'cat_5', 'sparse_mla'),
    (713, '_unsafe_view', 'v_up'),
    (714, 'einsum_5', 'output'),
    (721, 'mul_53', 'post_attention_norm'),
    (727, 'matmul_98', 'dense'),
    (728, 'add_42', 'add'),
)

def select(session, source):
    with source.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != 'a796fba803d6fef217a08542798b4d1ad709d226f1f5f96845747829ea8de224':
        raise ValueError('Layer 0 boundary map requires the audited no-cast export')
    ops = session.source.program.operations
    accepted = {c.value_id for c in session.cut_candidates if c.accepted}
    preferred = set(session.recommended_cuts)
    cuts = []
    pending = False
    start = 0
    for end, value, launches in GROUPS:
        if value not in ops[end].outputs:
            raise ValueError(f'Unexpected export at {launches}')
        pending |= any(preferred.intersection(op.outputs) for op in ops[start:end+1])
        if pending and value in accepted and end < len(ops)-1:
            cuts.append(value)
            pending = False
        start = end+1
    if start != len(ops):
        raise ValueError('Unmapped Layer 0 operations')
    return tuple(cuts)


def partition_groups(session):
    from archlab.application.card_stage_chain import ImportedCardStage
    from archlab.application.card_stage_partition import (
        operation_groups_at_values, partition_imported_card_stage,
    )
    program = session.source.program
    cuts = tuple(value for _, value, _ in GROUPS[:-1])
    groups = operation_groups_at_values(program, tuple((v,) for v in cuts))
    partition = partition_imported_card_stage(
        ImportedCardStage(program, program.external_tensor_ids),
        handoff_memory='dram', operation_groups=groups)
    return cuts, session._build_physical_partition(partition, 'segment')
