"""Full4 BF16 input API for SM103a. Compilation is lazy and content-addressed."""
from functools import lru_cache
import math
from numbers import Real
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

# Default only after both deployment and packed training have been verified.
DEFAULT_ARM = 'PeakAt14'
ANCHOR_SHA = '64e7d2a1f7c526065d424d32b267967c75344920a4f07e643278eba481ea7b69'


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
    expected = ("51212b105a9e27a2352577d3f68783b31925bb4f38d03a5c554584c3d8d6ea7d",
                "d1dc8f73d9b0dc10ba210ac4fa8f1a9628ad00d8c919a4398ac3d30ff8257694")
    if sha256(code.encode()).hexdigest() != expected[int(bool(training))]:
        raise RuntimeError("Full4 native source mismatch. Check the package revision.")
    return code


@lru_cache(maxsize=4)
def _load(arm, training):
    from .build import compile_cuda
    root = os.environ.get('TORCH_EXTENSIONS_DIR') or Path.home()/'.cache'/'torch_extensions'
    with TemporaryDirectory(prefix='sol2_full4_') as d:
        # Same basenames and source bytes as the deploy/training parity check.
        path = Path(d)/('compare_Train.cu' if training else 'compare_Deploy.cu')
        path.write_text(source(arm,training))
        mod, _ = compile_cuda(path,cache_root=root)
    if bool(getattr(mod,'packed_training',False)) != training:
        raise RuntimeError('unexpected Full4 extension')
    return mod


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
        raise ValueError('invalid tensor extent for the SM103a kernels')
    for x,t in ((q,tq),(k,tk),(v,tk)):
        if (x.shape != (1,t,h,128) or x.dtype != torch.bfloat16 or not x.is_cuda
                or x.device!=q.device or not x.is_contiguous() or x.data_ptr()%16):
            raise ValueError('expected aligned contiguous BF16 [1,T,H,128] on one CUDA device')
    if torch.cuda.get_device_capability(q.device) != (10,3):
        raise ValueError('Full4 is compiled for SM103a')


@lru_cache(maxsize=1)
def _anchors():
    from hashlib import sha256
    from .build import compile_cuda
    path = Path(__file__).with_name('anchors.cu')
    if ANCHOR_SHA is not None and sha256(path.read_bytes()).hexdigest() != ANCHOR_SHA:
        raise RuntimeError('Full4 threshold preparation source mismatch')
    root = os.environ.get('TORCH_EXTENSIONS_DIR') or Path.home()/'.cache'/'torch_extensions'
    return compile_cuda(path,cache_root=root)[0]


def _inputs(b):
    import torch
    h,nq,ng = b['H'],b['NQ'],b['NB_A256']
    options = dict(device=b['q4'].device,dtype=torch.float32)
    anchors = torch.empty((h,nq,16,128),**options)
    centres = torch.empty((h,ng*256,128),**options)
    counts = torch.empty((nq,1),**options)
    _anchors().decode(b['q4'],b['kc256'],anchors,centres,counts,b['T_q'])
    return anchors,centres,counts


def _prepare(module, q, k, v, prefix, *, perm=None, p_pin=0, bufs=None, fresh_o=True):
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
    run_prep(module, q, k, v, b, prefix, perm=perm, p_pin=p_pin)
    prepare_moments(module, b, prefix=prefix)
    return b


def _check_perm(perm, p_pin, q, k, torch):
    h, tq, tk = q.shape[2], q.shape[1], k.shape[1]
    if tq != tk:
        raise ValueError('zero-copy perm requires self-attention (Tq == Tk)')
    if type(p_pin) is not int or p_pin < 0 or p_pin >= tq or (p_pin % 128) != 0:
        raise ValueError('p_pin must be an integer multiple of 128 in [0, T)')
    if (not isinstance(perm, torch.Tensor) or perm.shape != (h, tq - p_pin)
            or perm.dtype != torch.int32 or not perm.is_cuda
            or perm.device != q.device or not perm.is_contiguous()):
        raise ValueError('perm must be contiguous CUDA int32 [H, T - p_pin] on the same device as Q')


def _run(arm,q,k,v,beta,*,prefix=0,return_state=False,perm=None,p_pin=0):
    import torch
    from . import saved
    from .runtime import run_core
    _check(q,k,v,beta,prefix,torch)
    grad = torch.is_grad_enabled() and any(x.requires_grad for x in (q,k,v))
    save = grad or bool(return_state)
    if perm is not None:
        if save:
            raise ValueError('zero-copy perm is currently deploy-only (grad/return_state not supported)')
        _check_perm(perm, p_pin, q, k, torch)
    with torch.cuda.device(q.device), torch.autocast('cuda',enabled=False), torch.no_grad():
        if perm is not None:
            from .k64bar_perm import load_perm
            module = load_perm()
        else:
            module = _load(arm,save)
        b = _prepare(module,q,k,v,prefix,perm=perm,p_pin=p_pin)
        if save:
            b,tensors = saved.allocate(b)
            state = State(*tensors)
        run_core(module,b,((prefix+63)//64)*64,beta,True,save,perm=perm,p_pin=p_pin)
    out = b['o']
    if grad:
        from .train import _Frozen
        out = _Frozen.apply(q,k,v,out,state.words)
    return (out,state) if return_state else out


def attention(q, k, v, beta, *, prefix=0, return_state=False, perm=None, p_pin=0):
    """Run Full4 on contiguous CUDA BF16 [1, T, H, 128].

    beta is a fixed threshold coefficient. prefix forces selection of the
    intersecting leading K64 blocks (pass prefix=T_k for 0% sparsity dense 4-bit).
    Passing optional `perm` (int32 [H, T - p_pin]) and `p_pin` (multiple of 128)
    fuses token permutation zero-copy into Prep & Core.
    """
    return _run(DEFAULT_ARM,q,k,v,beta,prefix=prefix,return_state=return_state,perm=perm,p_pin=p_pin)
