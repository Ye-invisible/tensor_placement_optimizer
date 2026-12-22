"""Export static CPU reference compositions from a trusted tilelang-samples checkout."""
import argparse
import json
import subprocess
from pathlib import Path

import torch
from torch import nn

from export_deepseek_glm_inputs import (
    ROOT, GLM, DenseFfn, ResidualNorm, parameter, source_function, digest,
    XpuOptimizationSession, parse_optimization_request,
)


def cases(root, hashes, bf16=False):
    def bf16_ffn(m, x):
        gate = (x @ m.gate).float()
        up = (x @ m.up).float()
        return (gate * torch.sigmoid(gate) * up).bfloat16() @ m.down

    def read(path, name):
        hashes[path] = digest(root / path)
        return source_function(root / path, name)

    support = GLM + "support/"
    norm = read(support + "reference.py", "residual_add_rms_norm_stage")
    dense = read(support + "ffn_reference.py", "dense_stage_reference")
    rms = read(support + "mla_prepare_reference.py", "bf16_rms_norm")
    linear = read(support + "mla_prepare_reference.py", "bf16_linear")
    mhc = "samples/deepseek_v4/mhc/mhc_"
    project = read(mhc + "pre_projection.py", "ref_program")
    pre = read(mhc + "pre.py", "ref_program")
    pre.__globals__["_sinkhorn"] = read(mhc + "pre.py", "_sinkhorn")
    sinkhorn = pre.__globals__["_sinkhorn"]
    post = read(mhc + "post.py", "ref_program")

    def expert(m, x):
        return dense(x, m.gate.T, m.up.T, m.down.T)[1]

    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = ResidualNorm()
            self.ffn = DenseFfn()

        def forward(self, x, residual):
            y, skip = self.norm(x, residual)
            if bf16:
                return (skip.float() + bf16_ffn(self.ffn, y).float()).bfloat16()
            return self.ffn(y, skip)

        def reference(self, x, residual):
            y, skip = norm(x, residual, self.norm.weight)
            m = self.ffn
            return dense(y, m.gate.T, m.up.T, m.down.T, skip)[-1]

    class MLA(nn.Module):
        def __init__(self):
            super().__init__()
            self.gamma = parameter(128)
            self.qa = parameter(128, 128)
            self.kv = parameter(128, 64)
            self.kpe = parameter(128, 32)
            self.qgamma = parameter(128)
            self.kgamma = parameter(64)

        def forward(self, x):
            y = rms(x, self.gamma).float()
            q = (y @ self.qa.float()).bfloat16()
            k = (y @ self.kv.float()).bfloat16()
            return rms(q, self.qgamma), rms(k, self.kgamma), (y @ self.kpe.float()).bfloat16()

        def reference(self, x):
            y = rms(x, self.gamma)
            return (rms(linear(y, self.qa.T), self.qgamma),
                    rms(linear(y, self.kv.T), self.kgamma), linear(y, self.kpe.T))

    class Projection(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = parameter(512, 32)

        def forward(self, x):
            if bf16:
                return (x @ self.weight).float(), x.float().square().sum(1)
            return x.float() @ self.weight.float(), x.float().square().sum(1)

        def reference(self, x):
            return project(x, self.weight.T)

    class Mix(Projection):
        def __init__(self):
            super().__init__()
            self.scale = parameter(1, 3).float()
            self.base = parameter(1, 32).float()
            self.ffn = DenseFfn()

        def mix(self, x, pair):
            p, c, y = pre(*pair, self.scale, self.base, x, hc=4,
                          sinkhorn_repeat=20, post_pad=32, comb_pad=32)
            return post(expert(self.ffn, y).bfloat16(), x, p, c)

        def forward(self, x):
            # Keep scales rank two and omit padding consumed only by post.
            logits, squares = super().forward(x.reshape(-1, 512))
            z = logits[:, :24] * torch.rsqrt(squares / 512 + 1e-6).unsqueeze(1)
            gate = torch.sigmoid(z[:, :4] * self.scale[:, :1] + self.base[:, :4]) + 1e-6
            p = torch.sigmoid(z[:, 4:8] * self.scale[:, 1:2] + self.base[:, 4:8])
            c = (z[:, 8:] * self.scale[:, 2:] + self.base[:, 8:24]).reshape(-1, 4, 4)
            c = torch.exp(c - c.amax(-1, keepdim=True))
            for i in range(20):
                rows = c.sum(-1, keepdim=True)
                c = c / rows + 1e-6 if i == 0 else c / (rows + 1e-6)
                cols = c.transpose(1, 2).sum(-1, keepdim=True).transpose(1, 2)
                c = c / (cols + 1e-6)
            y = (x.float() * gate.unsqueeze(-1)).transpose(1, 2).sum(-1).bfloat16()
            delta = bf16_ffn(self.ffn, y) if bf16 else expert(self.ffn, y).bfloat16()
            if bf16:
                # Sum over the four input streams in FP32 without a Dense BMM.
                products = c.unsqueeze(-1) * x.float().unsqueeze(2)
                mixed = products.transpose(1, 3).sum(-1).transpose(1, 2)
                return (delta.float().unsqueeze(1) * p.unsqueeze(-1) + mixed).bfloat16()
            return post(delta, x, p, c)

        def reference(self, x):
            return self.mix(x, super().reference(x.flatten(1)))

    class FixedMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = DenseFfn()
            self.a = DenseFfn()
            self.b = DenseFfn()

        def forward(self, x, wa, wb):
            a = expert(self.a, x).bfloat16().float()
            b = expert(self.b, x).bfloat16().float()
            return (a * wa + b * wb + expert(self.shared, x)).bfloat16()

        def reference(self, x, wa, wb):
            routed = torch.stack([expert(m, x).bfloat16() for m in (self.a, self.b)], 1)
            weights = torch.stack([wa, wb], 1)
            return ((routed.float() * weights).sum(1) + expert(self.shared, x)).bfloat16()

    yield "glm52_residual_dense_ffn_residual", Residual(), [(128,), (128,)], ["out"]
    yield "glm52_mla_prepare_prefix", MLA(), [(128,)], ["q_c", "kv_normed", "kpe_raw"]
    yield "deepseek_v4_mhc_pre_projection", Projection(), [(512,)], ["projection", "square_sum"]
    yield "deepseek_v4_mhc_ffn_post", Mix(), [(4, 128)], ["streams"]
    yield "glm52_shared_routed_expert_combine", FixedMoE(), [(128,), (1,), (1,)], ["delta"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-root", type=Path, default=ROOT.parent / "projects/tilelang-samples")
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--bf16-matmul", action="store_true", help="Export BF16 GEMMs for residual FFN and mHC FFN only")
    args = parser.parse_args()
    out = ROOT / "artifacts" / ("branch_bf16_v3" if args.bf16_matmul else "branch_blocks") / str(args.rows)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    hashes = {}
    records = {}
    for name, module, shapes, names in cases(args.samples_root, hashes, args.bf16_matmul):
        if args.bf16_matmul and name not in {"glm52_residual_dense_ffn_residual", "deepseek_v4_mhc_ffn_post"}:
            continue
        errors = []
        def sample(seed):
            gen = torch.Generator().manual_seed(seed)
            values = tuple(torch.randn(args.rows, *s, generator=gen) for s in shapes)
            return tuple(v if s == (1,) else v.bfloat16() for v, s in zip(values, shapes))

        inputs = sample(0)
        path = out / (name + ".pt2")
        program = torch.export.export(module, inputs)
        sizes = dict(zip(program.graph_signature.user_inputs, map(list, [v.shape for v in inputs])))
        profile = dict(schema_version="saved-card-profiles/2", scope="card_local", profiles=[dict(id="default", default_input_shapes=sizes,
            options=dict(mapping_mode="core0", entry_source_memory="dram", output_memory="dram"))])
        torch.export.save(program, path, extra_files={"xroof.card.json": json.dumps(profile)})
        loaded = torch.export.load(path).module()
        for batch in (inputs, sample(1), tuple(map(torch.zeros_like, inputs))):
            expected = module.reference(*batch)
            if args.bf16_matmul:
                eager = module(*batch)
                errors.append((eager.float() - expected.float()).abs().max().item())
                expected = eager
            for target in (module, program.module(), loaded):
                torch.testing.assert_close(target(*batch), expected, rtol=0, atol=0)
        request = dict(schema_version=2, source=str(path), hardware="A4E")
        (out / (name + ".request.json")).write_text(json.dumps(request, indent=2))
        record = records[name] = dict(sha256=digest(path), outputs=names,
            inputs=[(list(t.shape), str(t.dtype)) for t in inputs], validation="export matches eager seeds 0,1 and zero",
            max_abs_vs_reference=errors or [0, 0, 0],
            ops=sorted({str(n.target) for n in program.graph.nodes if n.op == "call_function"}))
        try:
            session = XpuOptimizationSession.from_request(parse_optimization_request(request),
                source_root=ROOT / "third_party/xpu-simulator")
            problem, domains, _ = session.build_physical_kernel_cut_problem()
            record.update(intake="passed", kernels=[k.id for k in problem.kernels],
                candidates={t.id: len(domains.placements_for(t)) for t in problem.tensors})
        except Exception as error:
            record.update(intake="failed", error=repr(error))
        print(name, record["intake"], record.get("error", "")[:180], flush=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.samples_root, text=True)
    manifest = dict(samples_commit=commit.strip(), sources=hashes, seed=42, torch=torch.__version__,
        cases=records, device="untested", gem5="untested", exporter=digest(Path(__file__)))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
