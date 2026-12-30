"""Allocation, preparation and single-launch Core API for the SM103 extension."""


def alloc_true512_bufs(T_q: int, T_k: int, H: int, dev, *, route_output=True):
    import torch
    NQ = (T_q + 127) // 128
    NB64 = (T_k + 63) // 64
    NB256 = (T_k + 255) // 256
    NB_A256 = (NB64 + 255) // 256
    NB_A128 = (NB64 + 127) // 128
    dummy_f32 = torch.empty((1,), dtype=torch.float32, device=dev)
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
        kmean=dummy_f32,
        kvar=dummy_f32,
        q8mu=torch.empty((H, NQ, 2), dtype=torch.float32, device=dev),
        qc=torch.empty((H, NQ, 128), dtype=torch.float32, device=dev),
        kc=torch.empty((H, NB64, 128), dtype=torch.float32, device=dev),
        kmu=torch.empty((H, 1, 128), dtype=torch.float32, device=dev),
        rdev=dummy_f32,
        hdev=dummy_f32,
        o=torch.empty((1, T_q, H, 128), dtype=torch.bfloat16, device=dev),
        ec=torch.empty((H, NQ), dtype=torch.int32, device=dev),
        ro=torch.empty((H, NQ, NB64), dtype=torch.uint8, device=dev) if route_output else None,
        ro_empty=torch.empty((0,), dtype=torch.uint8, device=dev),
        empty_bf16=torch.empty((0,), dtype=torch.bfloat16, device=dev),
        empty_i32=torch.empty((0,), dtype=torch.int32, device=dev),
        ctr=torch.zeros((2,), dtype=torch.int32, device=dev),
    )


def run_prep(ext, q, k, v, b, pfx=256, smooth_k=True, perm=None, p_pin=0, *, qk_fuse=None):
    if qk_fuse is not None:
        if len(qk_fuse) == 8:
            apply_norm, qw, kw, q_eps, k_eps, cos, sin, rot_dim = qk_fuse
        else:
            apply_norm, qw, kw, q_eps, k_eps, cos, sin = qk_fuse
            rot_dim = int(cos.shape[-1]) if cos is not None else 0
        empty = b.get("empty_bf16")
        if empty is None:
            import torch
            empty = torch.empty((0,), dtype=torch.bfloat16, device=q.device)
            b["empty_bf16"] = empty
        qw_t = empty if qw is None else qw
        kw_t = empty if kw is None else kw
        c_t = empty if cos is None else cos
        s_t = empty if sin is None else sin
        if perm is None:
            ext.prep_qknorm_rope(
                q, k, v, b["q4"], b["k64"], b["sfk64"], b["sfk256"], b["v64t"],
                b["k64b"], b["v64b"], b["kc256"], b["vc4t"], b["kmean"], b["kvar"],
                b["q8mu"], b["rdev"], b["hdev"], pfx, smooth_k,
                bool(apply_norm), qw_t, kw_t, float(q_eps), float(k_eps), c_t, s_t, int(rot_dim),
            )
        else:
            ext.prep_qknorm_rope(
                q, k, v, b["q4"], b["k64"], b["sfk64"], b["sfk256"], b["v64t"],
                b["k64b"], b["v64b"], b["kc256"], b["vc4t"], b["kmean"], b["kvar"],
                b["q8mu"], b["rdev"], b["hdev"], pfx, smooth_k, perm, int(p_pin),
                bool(apply_norm), qw_t, kw_t, float(q_eps), float(k_eps), c_t, s_t, int(rot_dim),
            )
        return
    if perm is None:
        ext.prep(q, k, v, b["q4"], b["k64"], b["sfk64"], b["sfk256"], b["v64t"],
                 b["k64b"], b["v64b"], b["kc256"], b["vc4t"], b["kmean"], b["kvar"],
                 b["q8mu"], b["rdev"], b["hdev"], pfx, smooth_k)
    else:
        ext.prep(q, k, v, b["q4"], b["k64"], b["sfk64"], b["sfk256"], b["v64t"],
                 b["k64b"], b["v64b"], b["kc256"], b["vc4t"], b["kmean"], b["kvar"],
                 b["q8mu"], b["rdev"], b["hdev"], pfx, smooth_k, perm, int(p_pin))


def run_qknorm_rope(
    ext, x, out, *, order=None, apply_norm=True, weight=None, eps=1e-6, cos=None, sin=None, rotary_dim=None
):
    import torch
    empty_bf = torch.empty((0,), dtype=torch.bfloat16, device=x.device)
    empty_i32 = torch.empty((0,), dtype=torch.int32, device=x.device)
    rd = 0 if cos is None else (int(rotary_dim) if rotary_dim is not None else int(cos.shape[-1]))
    ext.qknorm_rope(
        x,
        out,
        empty_i32 if order is None else order,
        bool(apply_norm),
        empty_bf if weight is None else weight,
        float(eps),
        empty_bf if cos is None else cos,
        empty_bf if sin is None else sin,
        rd,
    )
    return out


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


def full_stats(qc, kc, out, *, ext=None, reuse_kc=False, mu=None):
    """Mean and population std of Qc Kc^T rows via centered 128 x 128 FP32 moments."""
    import torch
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        # k is centered in-place below. FP32 inputs must stay intact for scoring unless reuse_kc=True.
        q = qc.float()
        if reuse_kc and kc.dtype == torch.float32 and kc.is_contiguous():
            k = kc
        else:
            k = kc.to(dtype=torch.float32, copy=True)

        center = getattr(ext, "center_keys", None) if (ext is not None and k.is_cuda) else None
        dots = getattr(ext, "moment_dots", None) if (ext is not None and q.is_cuda) else None

        if mu is None or mu.shape != (k.shape[0], 1, k.shape[2]) or mu.device != k.device:
            mu = torch.empty((k.shape[0], 1, k.shape[2]), dtype=torch.float32, device=k.device)

        if center is None or not (k.is_contiguous() and (k.data_ptr() & 15) == 0 and center(k, mu)):
            torch.mean(k, 1, keepdim=True, out=mu)
            k.sub_(mu)

        cov = torch.bmm(k.transpose(1, 2), k).div_(k.shape[1])
        qcov = torch.bmm(q, cov)
        if dots is not None and all(
            t.is_contiguous() and (t.data_ptr() & 15) == 0 for t in (q, mu, qcov, out)
        ):
            dots(q, mu, qcov, out)
        else:
            out[..., 0] = (q * mu).sum(-1)
            out[..., 1] = qcov.mul_(q).sum(-1).clamp_min_(0.).sqrt_()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def prepare_moments(ext, b, *, prefix=0):
    """Populate b['q8mu'] directly from packed Q8/KC256 anchors via fused SM103 decode_mean."""
    if prefix >= b["T_k"]:
        b["q8mu"].zero_()
        return
    if hasattr(ext, "decode_mean"):
        ext.decode_mean(b["q4"], b["kc256"], b["qc"], b["kc"], b["T_q"])
        full_stats(b["qc"], b["kc"], b["q8mu"], ext=ext, reuse_kc=True, mu=b.get("kmu"))
    else:
        from .api import _inputs
        anchors, centres, counts = _inputs(b)
        qc = anchors.sum(2) / counts
        kc = centres[:, :b["NB64"]]
        full_stats(qc, kc, b["q8mu"])
