"""Unified Blackwell (SM100a B200, SM103a B300 & SM120a RTX PRO 6000 / RTX 5090) benchmark for Sol-Attn2.

Measures:
  1. Dense BF16 SDPA baseline (PyTorch SDPA)
  2. 4-bit Sol-Attn2 Dense fast path (0% sparsity, ``prefix=T``)
  3. 4-bit Sol-Attn2 Sparse Core & Full Forward (Prep + Core)
  4. On SM100a (B200) / SM103a (B300): zero-copy permutation-fused attention & tcgen05 FP8 K64_bar
     hierarchical K256->K64 self-refinement, plus optional ``--audit-sass`` zero-spill check.

Examples:
  python3 techniques/sparse_backends/sol_attn2/benchmarks/bench_kernel.py \
      --tokens 32768 --heads 56 --prefix 479 --target-density 0.20 --audit-sass
  python3 techniques/sparse_backends/sol_attn2/benchmarks/bench_kernel.py \
      --tokens 65536 --heads 56 --prefix 479 --target-density 0.10
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess

import torch
import torch.nn.functional as F

import sol_attn2


def cuda_median_ms(fn, *, warmup: int = 10, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1))
    return statistics.median(times)


def audit_zero_spill(binary_path: str, tag: str) -> int:
    sass = subprocess.check_output(["cuobjdump", "--dump-sass", str(binary_path)], text=True)
    max_stl = 0
    for blk in sass.split("Function : ")[1:]:
        hdr = blk.splitlines()[0]
        lns = [l for l in blk.splitlines() if re.search(r"/\*[0-9a-f]+\*/", l)]
        stl = sum(1 for l in lns if "STL" in l or "LDL" in l)
        max_stl = max(max_stl, stl)
        print(f"  [SASS {tag}] {hdr[-52:]:52s} | insts={len(lns):4d} | LDL/STL={stl}")
    if max_stl != 0:
        raise RuntimeError(f"{tag} spill detected: {max_stl}")
    return max_stl


def load_inputs(args, device):
    if args.input:
        data = torch.load(args.input, map_location="cpu", weights_only=True)
        q, k, v = data["q"], data["k"], data["v"]
        if q.ndim == 3:
            q, k, v = [x.transpose(0, 1).unsqueeze(0) for x in (q, k, v)]
        if args.heads is not None:
            h = q.size(2)
            rep = (args.heads + h - 1) // h
            q, k, v = [x.repeat(1, 1, rep, 1)[:, :, :args.heads] for x in (q, k, v)]
        if args.repeat > 1:
            q, k, v = [x.repeat(1, args.repeat, 1, 1) for x in (q, k, v)]
        return [x.to(device=device, dtype=torch.bfloat16).contiguous() for x in (q, k, v)]
    torch.manual_seed(args.seed)
    heads = args.heads if args.heads is not None else 56
    shape = (1, args.tokens, heads, 128)
    return [torch.randn(shape, device=device, dtype=torch.bfloat16) for _ in range(3)]


def calibrate_beta_sm103(mod, q, k, v, prefix: int, target_density: float, *, perm=None, p_pin: int = 0):
    from sol_attn2.sm103 import api, runtime

    H = q.size(2)
    b = api._prepare(mod, q, k, v, prefix, perm=perm, p_pin=p_pin)
    sink, skip = (prefix + 63) // 64, (prefix + 127) // 128
    cnt_q = H * (b["NQ"] - skip)
    lo, hi, best = -8.0, 16.0, (1.0, 0.0, 0.0)
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        runtime.run_core(mod, b, 64 * sink, mid, True, False, perm=perm, p_pin=p_pin)
        ed = (b["ec"][:, skip:].sum(dtype=torch.int32).item() - cnt_q * sink) / (cnt_q * (b["NB64"] - sink))
        best = min(best, (abs(ed - target_density), mid, ed))
        if best[0] <= 5e-5:
            break
        if ed > target_density:
            lo = mid
        else:
            hi = mid
    return best[1], best[2], b


def run_benchmark(args):
    device = torch.device("cuda", 0)
    torch.set_grad_enabled(False)
    cap = torch.cuda.get_device_capability(device)
    gpu_name = torch.cuda.get_device_name(device)
    q, k, v = load_inputs(args, device)
    T, H = q.size(1), q.size(2)
    prefix = args.prefix
    p_pin = args.p_pin if args.p_pin is not None else ((prefix + 127) // 128) * 128
    tflop = 4.0 * H * T * T * 128 / 1e12

    print(f"=== Sol-Attn2 Benchmark | GPU={gpu_name} (SM{cap[0]}{cap[1]}) | T={T}, H={H}, prefix={prefix} ===")
    result = dict(gpu=gpu_name, sm=f"sm_{cap[0]}{cap[1]}a", tokens=T, heads=H, prefix=prefix)

    q_bh, k_bh, v_bh = (x.transpose(1, 2).contiguous() for x in (q, k, v))
    dense_ms = cuda_median_ms(
        lambda: F.scaled_dot_product_attention(q_bh, k_bh, v_bh), warmup=args.warmup, iters=args.iters
    )
    result["dense_bf16_sdpa_ms"] = round(dense_ms, 4)
    print(f"  Dense BF16 SDPA            : {dense_ms:.3f} ms ({tflop / (dense_ms / 1e3):.1f} TF)")
    del q_bh, k_bh, v_bh

    sol_attn2.load()
    dense4_ms = cuda_median_ms(
        lambda: sol_attn2.attention(q, k, v, 0.0, prefix=T), warmup=args.warmup, iters=args.iters
    )
    result["dense_4bit_forward_ms"] = round(dense4_ms, 4)
    result["dense_4bit_speedup"] = round(dense_ms / dense4_ms, 2)
    print(
        f"  Sol-Attn2 4-bit Dense (0%) : {dense4_ms:.3f} ms ({tflop / (dense4_ms / 1e3):.1f} TF, "
        f"{dense_ms / dense4_ms:.2f}x vs Dense)"
    )

    if cap in ((10, 0), (10, 3)):
        from sol_attn2 import sm103

        arch_tag = f"SM{cap[0]}{cap[1]}"
        mod = sm103.load(training=False)
        mod_perm = sm103.load_perm()
        mod_k64 = sm103.load_k64bar()
        if args.audit_sass:
            audit_zero_spill(mod.__file__, f"{arch_tag}_CORE")
            audit_zero_spill(mod_perm.__file__, f"{arch_tag}_CORE_PERM")
            audit_zero_spill(mod_k64.__file__, f"{arch_tag}_K64_PERM")

        target_density = None if (args.target_density is None or args.target_density < 0) else args.target_density
        if target_density is not None:
            beta, ed, b = calibrate_beta_sm103(mod, q, k, v, prefix, target_density)
        else:
            beta = args.beta
            b = sm103.api._prepare(mod, q, k, v, prefix)
            sink, skip = (prefix + 63) // 64, (prefix + 127) // 128
            sm103.runtime.run_core(mod, b, 64 * sink, beta, True, False)
            cnt_q = H * (b["NQ"] - skip)
            ed = (b["ec"][:, skip:].sum(dtype=torch.int32).item() - cnt_q * sink) / (cnt_q * (b["NB64"] - sink))

        sink = (prefix + 63) // 64
        prep_ms = cuda_median_ms(
            lambda: sm103.api._prepare(mod, q, k, v, prefix, bufs=b, fresh_o=False),
            warmup=args.warmup, iters=args.iters,
        )
        core_ms = cuda_median_ms(
            lambda: sm103.runtime.run_core(mod, b, 64 * sink, beta, True, False),
            warmup=args.warmup, iters=args.iters,
        )
        fwd_ms = cuda_median_ms(
            lambda: sm103.attention(q, k, v, beta, prefix=prefix), warmup=args.warmup, iters=args.iters
        )
        result.update(
            beta=round(beta, 4),
            exact_density=round(ed, 5),
            sparse_prep_ms=round(prep_ms, 4),
            sparse_core_ms=round(core_ms, 4),
            sparse_forward_ms=round(fwd_ms, 4),
            speedup_vs_dense=round(dense_ms / fwd_ms, 2),
        )
        print(
            f"  Sol-Attn2 Sparse (ed={ed * 100:.2f}%): prep={prep_ms:.3f} ms | core={core_ms:.3f} ms | "
            f"forward={fwd_ms:.3f} ms ({dense_ms / fwd_ms:.2f}x vs Dense)"
        )

        st = sm103.K64BarPermState(T, H, p_pin, device=device)
        st.init_cube444(prefix)
        perm = st.step(k, q_bthd=q, alpha_q=0.25, hierarchical=True, fine_topk=1)

        fused_fwd_ms = cuda_median_ms(
            lambda: sm103.attention(q, k, v, beta, prefix=prefix, perm=perm, p_pin=p_pin),
            warmup=args.warmup, iters=args.iters,
        )
        step_hier_kq4 = cuda_median_ms(
            lambda: st.step(k, q_bthd=q, alpha_q=0.25, hierarchical=True, fine_topk=1),
            warmup=args.warmup, iters=args.iters,
        )
        result["reordering"] = dict(
            fused_perm_forward_ms=round(fused_fwd_ms, 4),
            step_hier_k025q_fine4_ms=round(step_hier_kq4, 4),
        )
        print(
            f"  Sol-Attn2 FusedPerm        : forward={fused_fwd_ms:.3f} ms | "
            f"K64_bar step={step_hier_kq4:.3f} ms"
        )

    elif cap == (12, 0):
        from sol_attn2 import sm120
        from sol_attn2.sm120 import build as sm120_build
        from sol_attn2.sm120.fixed import unpack

        if args.audit_sass:
            for name in ("core", "dense_core"):
                so_path, _, _ = sm120_build.resolve(name)
                audit_zero_spill(str(so_path), f"SM120_{name.upper()}")

        p = sm120.api.prepare(q, k, v)
        y = sm120.api._output(p)
        st = sm120.api._state(p)
        nb = (p.tk + 63) // 64
        sink, skip = (prefix + 63) // 64, (prefix + 127) // 128

        def _sm120_ed(words):
            mask = unpack(words, nb)
            if mask.size(1) > skip and nb > sink:
                sub = mask[:, skip:, sink:]
                return float(sub.sum().item()) / float(sub.numel())
            return float(mask.sum().item()) / float(mask.numel())

        beta = args.beta
        ed = None
        target_density = None if (args.target_density is None or args.target_density < 0) else args.target_density
        if target_density is not None:
            lo, hi, best = -8.0, 16.0, (1.0, beta, 0.0)
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                sm120.api._launch(p, mid, prefix, y, st)
                cur = _sm120_ed(st.words)
                best = min(best, (abs(cur - target_density), mid, cur))
                if best[0] <= 5e-5:
                    break
                if cur > target_density:
                    lo = mid
                else:
                    hi = mid
            beta, ed = best[1], best[2]
        else:
            sm120.api._launch(p, beta, prefix, y, st)
            ed = _sm120_ed(st.words)

        core_ms = cuda_median_ms(
            lambda: sm120.api._launch(p, beta, prefix, y), warmup=args.warmup, iters=args.iters
        )
        fwd_ms = cuda_median_ms(
            lambda: sm120.attention(q, k, v, beta, prefix=prefix), warmup=args.warmup, iters=args.iters
        )
        result.update(
            beta=round(beta, 4),
            exact_density=round(ed, 5) if ed is not None else None,
            sparse_core_ms=round(core_ms, 4),
            sparse_forward_ms=round(fwd_ms, 4),
            speedup_vs_dense=round(dense_ms / fwd_ms, 2),
        )
        ed_str = f"ed={ed * 100:.2f}%" if ed is not None else f"beta={beta:.2f}"
        print(
            f"  Sol-Attn2 Sparse ({ed_str}): core={core_ms:.3f} ms | "
            f"forward={fwd_ms:.3f} ms ({dense_ms / fwd_ms:.2f}x vs Dense)"
        )
    else:
        raise RuntimeError(f"Unsupported SM{cap[0]}{cap[1]}; expected SM100a, SM103a, or SM120a.")

    if args.out_json:
        with open(args.out_json, "w") as fh:
            json.dump(result, fh, indent=2)
            fh.write("\n")
        print(f"Wrote {args.out_json}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=int, default=32768)
    p.add_argument("--heads", type=int, default=None, help="Attention heads (default: 56 for synthetic; preserves --input heads if omitted)")
    p.add_argument("--prefix", type=int, default=479)
    p.add_argument("--p-pin", type=int, default=None)
    p.add_argument("--beta", type=float, default=1.35)
    p.add_argument(
        "--target-density",
        type=float,
        default=0.20,
        help="Target video Exact density (0.20 = 80%% sparsity; pass negative value to use --beta directly)",
    )
    p.add_argument("--input", type=str, default=None, help="Optional .pt capture dict with keys q, k, v")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--audit-sass", action="store_true", help="Verify strict 0 LDL/STL via cuobjdump")
    p.add_argument("--out-json", type=str, default=None)
    run_benchmark(p.parse_args())


if __name__ == "__main__":
    main()
