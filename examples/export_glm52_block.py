"""GLM-5.2 layer 0, single-lane 32-token prefill from empty caches."""
import dataclasses
import json
import sys
from types import SimpleNamespace
from pathlib import Path

import torch
from torch.nn.functional import pad
from export_deepseek_glm_inputs import ROOT, digest, XpuOptimizationSession, parse_optimization_request

samples = ROOT.parent / "projects/tilelang-samples/samples/glm_5_2"
sys.path.insert(0, str(samples))
from transformer_block.support import dsa_reference as dsa
from transformer_block.support.block_reference import block_stage_reference
from transformer_block.support.config import SMOKE_CONFIG as cfg
from transformer_block.support.fixtures import make_block_weights, make_hidden
from transformer_block.support.static_cache import StaticCacheMetadata
from transformer_block.support.mla_prepare_reference import bf16_linear, bf16_rms_norm, rope_table_for_step
from transformer_block.support.reference import residual_add_rms_norm_stage
from transformer_block.support.ffn_reference import dense_stage_reference

T = 32
step = StaticCacheMetadata(cfg.batch_size, cfg.cache_capacity).prepare((T, 0, 0, 0))


class Layer(torch.nn.Module):
    def __init__(self, weights):
        super().__init__()

        def register(obj, prefix):
            if isinstance(obj, torch.Tensor):
                self.register_buffer(prefix, obj)
            elif dataclasses.is_dataclass(obj):
                for field in dataclasses.fields(obj):
                    register(getattr(obj, field.name), prefix + "_" + field.name)

        register(weights, "w")
        self.weights = weights
        cos, sin = dsa.make_dsa_rope(torch.arange(T), rope_dim=cfg.index_rope_head_dim,
                                     theta=cfg.rope_theta)
        table = rope_table_for_step(step, T, cfg.qk_rope_head_dim, cfg.rope_theta)
        self.register_buffer("table", table)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)
        self.register_buffer("mask", torch.ones(T, T, dtype=torch.bool).triu(1))
        self.register_buffer("earlier", self.mask.T.float().contiguous())
        self.register_buffer("tail", torch.full((T, 256 - cfg.index_topk), -1, dtype=torch.int32))
        self.register_buffer("ranks", torch.arange(cfg.index_topk).float().reshape(1,-1,1))
        self.register_buffer("lookup", torch.arange(T, dtype=torch.int32).repeat(T,1))
        self.register_buffer("ones", torch.ones(T, T))
        self.register_buffer("zeros", torch.zeros(T, T))
        self.register_buffer("valid", (~self.mask[:, :cfg.index_topk]).float())
        self.register_buffer("bias", torch.zeros(T, T).masked_fill(self.mask, -torch.inf))

    def rotate(self, x):
        cos, sin = self.table.float().chunk(2, -1)
        if x.ndim == 3:
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        pairs = x.float().reshape(*x.shape[:-1], -1, 2)
        even, odd = pairs[..., 0], pairs[..., 1]
        return torch.cat(((even*cos - odd*sin).unsqueeze(-1), (odd*cos + even*sin).unsqueeze(-1)), -1).reshape_as(x).bfloat16()

    def prepare_mla(self, hidden, w):
        y = bf16_rms_norm(hidden, w.attention_gamma)
        q = bf16_rms_norm(bf16_linear(y, w.w_qa), w.q_gamma)
        kv = bf16_rms_norm(bf16_linear(y, w.w_kv), w.kv_gamma)
        kr = self.rotate(bf16_linear(y, w.w_kpe))
        projected = bf16_linear(q, w.w_qb).reshape(T, cfg.num_attention_heads, cfg.qk_head_dim)
        nope = projected[:, :, :cfg.qk_nope_head_dim]
        qr = self.rotate(projected[:, :, cfg.qk_nope_head_dim:])
        latent = torch.bmm(nope.transpose(0, 1).float(), w.w_uk.float().transpose(1, 2)).transpose(0, 1).bfloat16()
        entry = torch.cat((pad(kv, (0, 512 - kv.size(1))), pad(kr, (0, 512 - kr.size(1)))), 1)
        cache = pad(entry, (0, 0, 0, cfg.batch_size * cfg.cache_capacity - T))
        return SimpleNamespace(normed_hidden=y, q_c=q, q_latent=latent, q_rope=qr, cache=cache)

    def forward(self, hidden):
        a, w, f = self.weights.attention, self.weights.dsa, self.weights.ffn
        m = self.prepare_mla(hidden, a.mla)
        def index_rope(v, cos, sin):
            dim = cfg.index_rope_head_dim
            pairs = v[..., :dim].reshape(*v.shape[:-1], dim // 2, 2)
            even, odd = pairs[..., 0], pairs[..., 1]
            return torch.cat((even*cos - odd*sin, odd*cos + even*sin, v[..., dim:]), -1).bfloat16()

        k = bf16_linear(m.normed_hidden, w.k).float()
        centered = k - k.mean(-1, keepdim=True)
        normed = centered * torch.rsqrt(centered.square().mean(-1, keepdim=True) + cfg.index_layer_norm_eps)
        key = index_rope(normed * w.norm_weight.float() + w.norm_bias.float(),
                         self.cos.float(), self.sin.float())
        gate = ((m.normed_hidden.float() @ w.gate.float().T) * cfg.index_n_heads ** -0.5).bfloat16()
        q = (m.q_c.float() @ w.q.float().T).reshape(T, cfg.index_n_heads, cfg.index_head_dim)
        q = index_rope(q, self.cos[:, None].float(), self.sin[:, None].float())
        index_cache = pad(pad(key, (0, 512 - cfg.index_head_dim)), (0, 0, 0, cfg.batch_size * cfg.cache_capacity - T))
        scores = torch.relu(q.float() @ key.float().T)
        scores = (scores * gate.float().unsqueeze(-1)).transpose(1, 2).sum(-1) * cfg.index_head_dim ** -0.5
        # Unique integer rank counts higher scores and earlier equal scores.
        values = scores + self.bias
        candidate, other = values.unsqueeze(-1), values.unsqueeze(1)
        ahead = torch.where(other > candidate, self.ones, torch.where(other == candidate, self.earlier, self.zeros))
        rank = ahead.sum(-1)
        ids = torch.topk(-rank, cfg.index_topk).indices
        indices = torch.gather(self.lookup, -1, ids)
        indices = torch.cat((torch.where(self.valid > 0, indices, -1), self.tail), -1)
        selector = torch.where(rank.unsqueeze(1) == self.ranks, self.ones[:1], self.zeros[:1])
        selected = selector.reshape(-1, T) @ m.cache[:T].float()
        selected = selected.reshape(T, cfg.index_topk, -1)
        kv = selected[:, :, :cfg.kv_lora_rank]
        kr = selected[:, :, 512:512 + cfg.qk_rope_head_dim]
        logits = m.q_latent.float() @ kv.transpose(1, 2) + m.q_rope.float() @ kr.transpose(1, 2)
        logits = logits * cfg.attention_softmax_scale + self.bias[:, None, :cfg.index_topk]
        prob = torch.exp(logits - logits.amax(-1, keepdim=True))
        latent = ((prob @ kv) / prob.sum(-1, keepdim=True)).bfloat16()
        up = torch.bmm(latent.transpose(0, 1).float(), a.w_uv.float()).transpose(0, 1).bfloat16()
        delta = bf16_linear(up.reshape(T, -1), a.o)
        norm, residual = residual_add_rms_norm_stage(delta, hidden, a.ffn_gamma, cfg.rms_norm_eps)
        output = dense_stage_reference(norm, f.gate, f.up, f.down, residual)[-1]
        return output, m.cache, index_cache, indices


def main():
    torch.set_num_threads(1)
    weights = make_block_weights(0, seed=2026)
    model = Layer(weights).eval()
    x = make_hidden(T, seed=0)
    out = ROOT / "artifacts/glm52_rank"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "layer0.pt2"
    program = torch.export.export(model, (x,), strict=False)
    profile = dict(schema_version="saved-card-profiles/2", scope="card_local",
                   profiles=[dict(id="default", default_input_shapes={"hidden": list(x.shape)},
                                  options=dict(mapping_mode="core0", entry_source_memory="dram",
                                               output_memory="dram"))])
    torch.export.save(program, path, extra_files={"xroof.card.json": json.dumps(profile)})
    loaded = torch.export.load(path).module()
    for sample in (x, make_hidden(T, seed=1), torch.zeros_like(x)):
        ref = block_stage_reference(sample, weights, step, layer_index=0)
        expected = ref.output, ref.latent_cache, ref.index_cache, ref.indices
        for fn in (model, program.module(), loaded):
            torch.testing.assert_close(fn(sample), expected, atol=0, rtol=0)
    req = dict(schema_version=2, source=str(path), hardware="A4E", output_policy="retain")
    (out / "request.json").write_text(json.dumps(req, indent=2))
    result = dict(validation="exact seeds 0,1 and zero", sha256=digest(path),
                  nodes=sum(n.op == "call_function" for n in program.graph.nodes),
                  sources={p.name: digest(p) for p in (samples / "transformer_block/support").glob("*.py")},
                  outputs=[list(t.shape) for t in expected], torch=torch.__version__)
    try:
        session = XpuOptimizationSession.from_request(parse_optimization_request(req),
            source_root=ROOT / "third_party/xpu-simulator")
        result["auto"] = [len(s.program.operations) for s in session.partition().stages]
    except Exception as exc:
        result["intake_error"] = repr(exc)
    (out / "manifest.json").write_text(json.dumps(result, indent=2))
    print(result["nodes"], str(result.get("intake_error",result.get("auto")))[:200])


if __name__ == "__main__":
    main()
