"""Allocation, preparation and single-launch Core API for the SM103 extension."""


def alloc_true512_bufs(T_q: int, T_k: int, H: int, dev, *, route_output=True):
    import torch
    NQ = (T_q + 127) // 128
    NB64 = (T_k + 63) // 64
    NB256 = (T_k + 255) // 256
    NB_A256 = (NB64 + 255) // 256
    NB_A128 = (NB64 + 127) // 128
    return dict(
        T_q=T_q, T_k=T_k, H=H, NQ=NQ, NB64=NB64, NB256=NB256, NB_A256=NB_A256, NB_A128=NB_A128,
        q4=torch.empty((H, NQ, 11264), dtype=torch.uint8, device=dev),
        k64=torch.empty((H, NB256 * 4, 4096), dtype=torch.uint8, device=dev),
        sfk64=torch.empty((H, NB64, 512), dtype=torch.uint8, device=dev),
        sfk256=torch.empty((H, NB256, 2048), dtype=torch.uint8, device=dev),
        v64t=torch.empty((H, NB256 * 4, 4608), dtype=torch.uint8, device=dev),
        k64b=torch.empty((H, NB64, 128), dtype=torch.bfloat16, device=dev),
        v64b=torch.empty((H, NB64, 128), dtype=torch.bfloat16, device=dev),
        kc256=torch.empty((H, NB_A256, 18432), dtype=torch.uint8, device=dev),
        vc4t=torch.empty((H, NB_A128, 9216), dtype=torch.uint8, device=dev),
        kmean=torch.empty((H, 128), dtype=torch.float32, device=dev),
        kvar=torch.empty((H, 128), dtype=torch.float32, device=dev),
        q8mu=torch.empty((H, NQ, 16), dtype=torch.float32, device=dev),
        rdev=torch.empty((H, NQ, 128), dtype=torch.float32, device=dev),
        hdev=torch.empty((H,), dtype=torch.float32, device=dev),
        o=torch.empty((1, T_q, H, 128), dtype=torch.bfloat16, device=dev),
        ec=torch.empty((H, NQ), dtype=torch.int32, device=dev),
        ro=torch.empty((H, NQ, NB64), dtype=torch.uint8, device=dev) if route_output else None,
        ro_empty=torch.empty((0,), dtype=torch.uint8, device=dev),
        ctr=torch.zeros((2,), dtype=torch.int32, device=dev),
    )


def run_prep(ext, q, k, v, b, pfx=256, smooth_k=True, perm=None, p_pin=0):
    if perm is None:
        ext.prep(q, k, v, b["q4"], b["k64"], b["sfk64"], b["sfk256"], b["v64t"],
                 b["k64b"], b["v64b"], b["kc256"], b["vc4t"], b["kmean"], b["kvar"],
                 b["q8mu"], b["rdev"], b["hdev"], pfx, smooth_k)
    else:
        ext.prep(q, k, v, b["q4"], b["k64"], b["sfk64"], b["sfk256"], b["v64t"],
                 b["k64b"], b["v64b"], b["kc256"], b["vc4t"], b["kmean"], b["kvar"],
                 b["q8mu"], b["rdev"], b["hdev"], pfx, smooth_k, perm, int(p_pin))


def run_core(ext, b, pfx=256, z_tau=0.0, smooth_k=True, dump_route=False, perm=None, p_pin=0):
    ro = b["ro"] if dump_route else b["ro_empty"]
    if perm is None:
        ext.run(b["q4"], b["k64"], b["sfk64"], b["sfk256"], b["v64t"], b["kc256"], b["vc4t"],
                b["q8mu"], b["hdev"], b["o"], b["ec"], ro, b["ctr"],
                b["T_q"], b["T_k"], pfx, float(z_tau), smooth_k, dump_route)
    else:
        ext.run(b["q4"], b["k64"], b["sfk64"], b["sfk256"], b["v64t"], b["kc256"], b["vc4t"],
                b["q8mu"], b["hdev"], b["o"], b["ec"], ro, b["ctr"],
                b["T_q"], b["T_k"], pfx, float(z_tau), smooth_k, dump_route, perm, int(p_pin))


def full_stats(qc, kc, out):
    """Mean and population std of Qc Kc^T rows via centered 128 x 128 FP32 moments."""
    import torch
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        # k is centered in-place below. FP32 inputs must stay intact for scoring.
        q, k = qc.float(), kc.to(dtype=torch.float32, copy=True)
        mu = k.mean(1, keepdim=True)
        k.sub_(mu)
        cov = torch.bmm(k.transpose(1, 2), k).div_(k.shape[1])
        out[..., 0] = (q * mu).sum(-1)
        out[..., 1] = torch.bmm(q, cov).mul_(q).sum(-1).clamp_min_(0.).sqrt_()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
