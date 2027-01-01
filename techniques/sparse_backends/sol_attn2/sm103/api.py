"""Full4 BF16 input API for SM100a (B200) and SM103a (B300). Compilation is lazy and content-addressed."""
from functools import lru_cache
import math
from numbers import Real
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

# Default only after both deployment and packed training have been verified.
DEFAULT_ARM = 'full4'
DEPLOY_SHA = 'e8616b22b13a55daf069066571eb78a59fcd374378228132a014abce6b76a7fa'
TRAIN_SHA = '85b448f3e995a80813f73f2bbc2dde49595e97e2ee4ae46cd72e5b658e406b7c'
K64BAR_SHA = 'b5779446cdad9e8616d6c29523d9b4e6bfa052910c2448692df7329cd5b5e7f2'
ANCHOR_SHA = '64e7d2a1f7c526065d424d32b267967c75344920a4f07e643278eba481ea7b69'
SUPPORTED_ROTARY_DIMS = (0, 32, 64, 96, 128)


class State(NamedTuple):
    """One bit per K64 in increasing order, plus log2 basis and denominator."""
    words: object
    basis: object
    denominator: object


def source(arm, training=False):
    from hashlib import sha256
    from . import saved
    if arm != DEFAULT_ARM:
        raise ValueError("unexpected kernel selection")
    code = Path(__file__).with_name("core.cu").read_text()
    if training:
        code = saved.render(code, tagged=True)
    expected = (DEPLOY_SHA, TRAIN_SHA)
    if sha256(code.encode()).hexdigest() != expected[int(bool(training))]:
        raise RuntimeError("Full4 native source mismatch. Check the package revision.")
    return code


@lru_cache(maxsize=8)
def _load_cap(arm, training, cap):
    from .build import compile_cuda
    root = os.environ.get('TORCH_EXTENSIONS_DIR') or Path.home()/'.cache'/'torch_extensions'
    tag = f'sm{cap[0]}{cap[1]}'
    with TemporaryDirectory(prefix='sol2_full4_') as d:
        path = Path(d)/(f'sol2_{tag}_train.cu' if training else f'sol2_{tag}_deploy.cu')
        path.write_text(source(arm,training))
        mod, _ = compile_cuda(path,cache_root=root,cap=cap)
    if bool(getattr(mod,'packed_training',False)) != training:
        raise RuntimeError('unexpected Full4 extension')
    return mod


def _load(arm, training):
    import torch
    return _load_cap(arm, training, torch.cuda.get_device_capability())


def load(*, training=False):
    """Compile or retrieve the forward module before beginning graph capture."""
    return _load(DEFAULT_ARM,training)


def _check(q, k, v, beta, prefix, torch):
    if (isinstance(beta,bool) or not isinstance(beta,Real)
            or not math.isfinite(beta) or abs(beta)>1.e10):
        raise ValueError('beta must be a finite, fixed routing scalar with abs(beta) <= 1e10')
    if not all(isinstance(x,torch.Tensor) and x.ndim==4 for x in (q,k,v)):
        raise ValueError('expected Q, K and V tensors of rank four')
    h, tq, tk = q.shape[2],q.shape[1],k.shape[1]
    if type(prefix) is not int or not 0<=prefix<=tk:
        raise ValueError('prefix must be an integer in [0, Tk]')
    if min(h,tq,tk)<=0 or h>65535 or max(tq,tk)>2**31-256 or h*((tq+127)//128)>=2**31:
        raise ValueError('invalid tensor extent for the SM100a/SM103a kernels')
    for x,t in ((q,tq),(k,tk),(v,tk)):
        if (x.shape != (1,t,h,128) or x.dtype != torch.bfloat16 or not x.is_cuda
                or x.device!=q.device or not x.is_contiguous() or x.data_ptr()%16):
            raise ValueError('expected aligned contiguous BF16 [1,T,H,128] on one CUDA device')
    if torch.cuda.get_device_capability(q.device) not in ((10,0), (10,3)):
        raise ValueError('Full4 is compiled for SM100a (B200) or SM103a (B300)')


@lru_cache(maxsize=2)
def _anchors_cap(cap):
    from hashlib import sha256
    from .build import compile_cuda
    path = Path(__file__).with_name('anchors.cu')
    if ANCHOR_SHA is not None and sha256(path.read_bytes()).hexdigest() != ANCHOR_SHA:
        raise RuntimeError('Full4 threshold preparation source mismatch')
    root = os.environ.get('TORCH_EXTENSIONS_DIR') or Path.home()/'.cache'/'torch_extensions'
    return compile_cuda(path,cache_root=root,cap=cap)[0]


def _anchors():
    import torch
    return _anchors_cap(torch.cuda.get_device_capability())


def _inputs(b):
    import torch
    h,nq,ng = b['H'],b['NQ'],b['NB_A256']
    options = dict(device=b['q4'].device,dtype=torch.float32)
    anchors = torch.empty((h,nq,16,128),**options)
    centres = torch.empty((h,ng*256,128),**options)
    counts = torch.empty((nq,1),**options)
    _anchors().decode(b['q4'],b['kc256'],anchors,centres,counts,b['T_q'])
    return anchors,centres,counts


def _normalize_rope_tensor(t, T, device, torch, *, rotary_dim=None):
    if not isinstance(t, torch.Tensor):
        raise ValueError('cos/sin must be CUDA float32 or bfloat16 tensors')
    if t.dtype not in (torch.float32, torch.bfloat16) or not t.is_cuda or t.device != device:
        raise ValueError('cos/sin must be CUDA float32 or bfloat16 on the same device as Q')
    if t.ndim == 2 and t.shape[0] == T:
        out = t
    elif t.ndim == 3 and ((t.shape[0] == 1 and t.shape[1] == T) or (t.shape[0] == T and t.shape[1] == 1)):
        out = t.reshape(T, t.shape[-1])
    elif t.ndim == 4 and t.shape[0] == 1 and t.shape[1] == T and t.shape[2] == 1:
        out = t.reshape(T, t.shape[-1])
    else:
        raise ValueError(f'expected cos/sin shape [T, D_r] (or broadcast [1,T,1,D_r]) for T={T}, got {tuple(t.shape)}')
    cs_w = int(out.shape[-1])
    rd = cs_w if rotary_dim is None else int(rotary_dim)
    if rd not in (32, 64, 96, 128) or (cs_w != rd and cs_w * 2 != rd):
        raise ValueError(f'fused RoPE supports rotary_dim in (32, 64, 96, 128) with width rd or rd/2, got width={cs_w}, rotary_dim={rd}')
    if not out.is_contiguous():
        out = out.contiguous()
    if out.data_ptr() % 16 != 0:
        out = out.clone()
    return out, rd


def _check_norm_weight(w, device, torch):
    if w is None:
        return None
    if (not isinstance(w, torch.Tensor) or w.shape != (128,)
            or w.dtype not in (torch.bfloat16, torch.float32)
            or not w.is_cuda or w.device != device):
        raise ValueError('RMSNorm weight must be CUDA bfloat16/float32 [128] on the same device as Q')
    if not w.is_contiguous():
        w = w.contiguous()
    if (w.data_ptr() % 16) != 0:
        w = w.clone()
    return w


def _check_qknorm_rope(
    q, k, q_norm_weight, k_norm_weight, q_norm_eps, k_norm_eps, cos, sin, apply_norm, torch, *, rotary_dim=None
):
    has_norm_w = (q_norm_weight is not None) or (k_norm_weight is not None)
    has_rope = (cos is not None) or (sin is not None)
    if apply_norm is None:
        apply_norm = has_norm_w
    else:
        apply_norm = bool(apply_norm)
    if not apply_norm and not has_rope:
        return None
    for eps_val, name in ((q_norm_eps, 'q_norm_eps'), (k_norm_eps, 'k_norm_eps')):
        if isinstance(eps_val, bool) or not isinstance(eps_val, Real) or not math.isfinite(eps_val) or eps_val < 0:
            raise ValueError(f'{name} must be a non-negative finite real scalar')
    qw = _check_norm_weight(q_norm_weight, q.device, torch) if apply_norm else None
    kw = _check_norm_weight(k_norm_weight, q.device, torch) if apply_norm else None
    if has_rope:
        if cos is None or sin is None:
            raise ValueError('cos and sin must both be provided for fused RoPE')
        if q.size(1) != k.size(1):
            raise ValueError('fused RoPE requires self-attention (Tq == Tk)')
        cos_2d, rd = _normalize_rope_tensor(cos, q.size(1), q.device, torch, rotary_dim=rotary_dim)
        sin_2d, _ = _normalize_rope_tensor(sin, q.size(1), q.device, torch, rotary_dim=rd)
        if cos_2d.shape != sin_2d.shape or cos_2d.dtype != sin_2d.dtype:
            raise ValueError('cos and sin must have matching shape and dtype')
    else:
        cos_2d = sin_2d = None
        rd = 0
    return (apply_norm, qw, kw, float(q_norm_eps), float(k_norm_eps), cos_2d, sin_2d, rd)


def qknorm_rope(
    x, *, weight=None, eps=1e-6, cos=None, sin=None, rotary_dim=None, apply_norm=True,
    order=None, out=None, module=None, check_bounds=True,
):
    """Apply fused per-head D=128 RMSNorm + Partial/Full RoPE (and optional 1D order gather) on SM100a/SM103a."""
    import torch
    from .runtime import run_qknorm_rope
    if (not isinstance(x, torch.Tensor) or x.ndim != 4 or x.shape[0] != 1 or x.shape[3] != 128
            or x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous() or x.data_ptr() % 16):
        raise ValueError('expected aligned contiguous CUDA BF16 [1, T, H, 128]')
    if x.size(1) > 65535 * 8:
        raise ValueError(f'qknorm_rope supports at most {65535 * 8} tokens (gridDim.y <= 65535), got {x.size(1)}')
    if isinstance(eps, bool) or not isinstance(eps, Real) or not math.isfinite(eps) or eps < 0:
        raise ValueError('eps must be a non-negative finite real scalar')
    w = _check_norm_weight(weight, x.device, torch) if apply_norm else None
    if (cos is None) != (sin is None):
        raise ValueError('cos and sin must both be provided or both None')
    if cos is not None:
        cos_2d, rd = _normalize_rope_tensor(cos, x.size(1), x.device, torch, rotary_dim=rotary_dim)
        sin_2d, _ = _normalize_rope_tensor(sin, x.size(1), x.device, torch, rotary_dim=rd)
        if cos_2d.shape != sin_2d.shape or cos_2d.dtype != sin_2d.dtype:
            raise ValueError('cos and sin must have matching shape and dtype')
    else:
        cos_2d = sin_2d = None
        rd = 0
    ord_i32 = None
    if order is not None:
        if (not isinstance(order, torch.Tensor) or order.shape != (x.size(1),)
                or order.dtype not in (torch.int32, torch.int64)
                or not order.is_cuda or order.device != x.device):
            raise ValueError('order must be a 1D CUDA int32/int64 tensor of length T on the same device as x')
        ord_i32 = order if (order.dtype == torch.int32 and order.is_contiguous()) else order.to(torch.int32).contiguous()
        if check_bounds and ord_i32.numel() > 0:
            lo, hi = ord_i32.aminmax()
            if int(lo.item()) < 0 or int(hi.item()) >= x.size(1):
                raise ValueError(f'order indices out of bounds for T={x.size(1)}')
    if out is None:
        out = torch.empty_like(x)
    else:
        if (not isinstance(out, torch.Tensor) or out.shape != x.shape
                or out.dtype != torch.bfloat16 or not out.is_cuda or out.device != x.device
                or not out.is_contiguous() or out.data_ptr() % 16):
            raise ValueError('out must be aligned contiguous CUDA BF16 with the same shape and device as x')
        if ord_i32 is not None and out.data_ptr() == x.data_ptr():
            raise ValueError('out must not alias x when order is provided')
    with torch.cuda.device(x.device), torch.autocast('cuda', enabled=False), torch.no_grad():
        mod = module if module is not None else load()
        return run_qknorm_rope(
            mod, x, out, order=ord_i32, apply_norm=apply_norm, weight=w, eps=eps, cos=cos_2d, sin=sin_2d, rotary_dim=rd
        )


def _prepare(module, q, k, v, prefix, *, perm=None, p_pin=0, bufs=None, fresh_o=True, qk_fuse=None):
    import torch
    from .runtime import alloc_true512_bufs, prepare_moments, run_prep
    h, tq, tk = q.size(2), q.size(1), k.size(1)
    if (
        bufs is not None
        and bufs["T_q"] == tq
        and bufs["T_k"] == tk
        and bufs["H"] == h
        and bufs["q4"].device == q.device
    ):
        b = bufs
        if fresh_o:
            b["o"] = torch.empty((1, tq, h, 128), dtype=torch.bfloat16, device=q.device)
    else:
        b = alloc_true512_bufs(tq, tk, h, q.device, route_output=False)
    run_prep(module, q, k, v, b, prefix, perm=perm, p_pin=p_pin, qk_fuse=qk_fuse)
    prepare_moments(module, b, prefix=prefix)
    return b


def _check_perm(perm, p_pin, q, k, torch, *, prefix=0, check_bounds=True):
    h, tq, tk = q.shape[2], q.shape[1], k.shape[1]
    if tq != tk:
        raise ValueError('zero-copy perm requires self-attention (Tq == Tk)')
    if type(p_pin) is not int or p_pin < 0 or p_pin >= tq or (p_pin % 128) != 0:
        raise ValueError('p_pin must be an integer multiple of 128 in [0, T)')
    if p_pin != 0 and prefix > p_pin:
        raise ValueError(
            'expected prefix <= p_pin when p_pin > 0 '
            '(or pass p_pin=0 with a full [H, T] per-head bijection)'
        )
    if (not isinstance(perm, torch.Tensor) or perm.shape != (h, tq - p_pin)
            or perm.dtype != torch.int32 or not perm.is_cuda
            or perm.device != q.device or not perm.is_contiguous()):
        raise ValueError('perm must be contiguous CUDA int32 [H, T - p_pin] on the same device as Q')
    if check_bounds and perm.numel() > 0:
        lo, hi = perm.aminmax()
        if int(lo.item()) < 0 or int(hi.item()) >= tq - p_pin:
            raise ValueError(f'perm entries must lie in [0, {tq - p_pin})')


def _run(
    arm, q, k, v, beta, *,
    prefix=0, return_state=False, perm=None, p_pin=0,
    q_norm_weight=None, k_norm_weight=None, q_norm_eps=1e-6, k_norm_eps=1e-6,
    cos=None, sin=None, rotary_dim=None, apply_norm=None,
):
    import torch
    from . import saved
    from .runtime import run_core
    _check(q,k,v,beta,prefix,torch)
    qk_fuse = _check_qknorm_rope(
        q, k, q_norm_weight, k_norm_weight, q_norm_eps, k_norm_eps, cos, sin, apply_norm, torch,
        rotary_dim=rotary_dim,
    )
    grad = torch.is_grad_enabled() and any(x.requires_grad for x in (q,k,v))
    save = grad or bool(return_state)
    if qk_fuse is not None and grad:
        raise ValueError('fused QK-Norm/RoPE prep is inference-only (disable autograd)')
    if perm is not None:
        if save:
            raise ValueError('zero-copy perm is currently deploy-only (grad/return_state not supported)')
        _check_perm(perm, p_pin, q, k, torch, prefix=prefix, check_bounds=True)
    with torch.cuda.device(q.device), torch.autocast('cuda',enabled=False), torch.no_grad():
        if perm is not None:
            from .k64bar_perm import load_perm
            module = load_perm()
        else:
            module = _load(arm,save)
        b = _prepare(module,q,k,v,prefix,perm=perm,p_pin=p_pin,qk_fuse=qk_fuse)
        if save:
            b,tensors = saved.allocate(b)
            state = State(*tensors)
        run_core(module,b,((prefix+63)//64)*64,beta,True,save,perm=perm,p_pin=p_pin)
    out = b['o']
    if grad:
        from .train import _Frozen
        out = _Frozen.apply(q,k,v,out,state.words)
    return (out,state) if return_state else out


def attention(
    q, k, v, beta, *,
    prefix=0, return_state=False, perm=None, p_pin=0,
    q_norm_weight=None, k_norm_weight=None, q_norm_eps=1e-6, k_norm_eps=1e-6,
    cos=None, sin=None, rotary_dim=None, apply_norm=None,
):
    """Run Full4 on contiguous CUDA BF16 [1, T, H, 128].

    beta is a fixed threshold coefficient. prefix forces selection of the
    intersecting leading K64 blocks (pass prefix=T_k for 0% sparsity dense 4-bit).
    Passing optional `perm` (int32 [H, T - p_pin]) and `p_pin` (multiple of 128)
    fuses token permutation zero-copy into Prep & Core. `perm` must be a
    per-head bijection over [0, T - p_pin) (duplicate indices cause data races
    on output scatter); either pin the prefix with `prefix <= p_pin`, or pass
    `p_pin=0` with a full `[H, T]` per-head bijection placing prefix tokens in
    logical slots `[0, prefix)`.
    Passing optional `q_norm_weight`/`k_norm_weight` and/or `cos`/`sin`
    (rotary_dim in {32, 64, 96, 128}; full [T, rd] or symmetric half [T, rd//2])
    fuses per-head D=128 RMSNorm + Partial/Full RoPE directly into prep_k64 and
    prep_q4_and_q8bar with zero extra HBM passes.
    """
    return _run(
        DEFAULT_ARM, q, k, v, beta,
        prefix=prefix, return_state=return_state, perm=perm, p_pin=p_pin,
        q_norm_weight=q_norm_weight, k_norm_weight=k_norm_weight,
        q_norm_eps=q_norm_eps, k_norm_eps=k_norm_eps,
        cos=cos, sin=sin, rotary_dim=rotary_dim, apply_norm=apply_norm,
    )
