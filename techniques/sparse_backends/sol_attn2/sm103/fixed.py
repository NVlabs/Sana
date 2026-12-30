"""Floating-point surrogate VJP with frozen K64 choices. No score tape."""
import torch


def unpack(words, nk):
    if words.dtype != torch.uint32 or words.shape[-1] != (nk + 31) // 32:
        raise ValueError("expected ceil(nk/32) uint32 words")
    bit = torch.arange(32, device=words.device, dtype=torch.int32)
    return ((words.view(torch.int32)[..., None] >> bit) & 1).flatten(-2)[..., :nk].bool()


def mixed(q, k, v, words, dout=None):
    """Inputs [head, token, channel]. Recompute one Q tile at a time.

    Returns output alone or (output, dQ, dK, dV). This is the derivative of
    the real-valued fixed-mask model, not of the discontinuous FP4 coding.
    """
    import torch.nn.functional as F
    h, tq, d = q.shape
    tk = k.shape[1]
    nk, nq = (tk+63)//64, (tq+127)//128
    if k.shape != v.shape or k.shape != (h, tk, d) or words.shape[:2] != (h, nq) or min(tk, tq) <= 0:
        raise ValueError("inconsistent sparse attention shapes")
    mask = unpack(words, nk)
    count = (tk-64*torch.arange(nk, device=k.device)).clamp_max(64).to(q.dtype)
    ids = torch.arange(tk, device=k.device) // 64

    def mean(x):
        return F.pad(x, (0, 0, 0, nk*64-tk)).reshape(h, nk, 64, d).sum(2) / count[:, None]

    kc, vc = mean(k), mean(v)
    scale = d ** -.5
    y = torch.empty_like(q)
    if dout is not None:
        dq, dk, dv = (torch.zeros_like(x) for x in (q, k, v))
        dkc, dvc = torch.zeros_like(kc), torch.zeros_like(vc)
    for i in range(nq):
        sl = slice(i*128, (i+1)*128)
        x = q[:, sl]
        hit = mask[:, i, None]
        a = (x @ kc.mT * scale + count.log()).masked_fill(hit, -torch.inf)
        b = (x @ k.mT * scale).masked_fill(~hit.index_select(-1, ids), -torch.inf)
        pa, pb = torch.cat((a, b), -1).softmax(-1).split((nk, tk), -1)
        o = pa @ vc + pb @ v
        y[:, sl] = o
        if dout is None:
            continue
        g = dout[:, sl]
        center = (g * o).sum(-1, keepdim=True)
        da = pa * (g @ vc.mT - center) * scale
        db = pb * (g @ v.mT - center) * scale
        dq[:, sl] = da @ kc + db @ k
        dkc += da.mT @ x
        dvc += pa.mT @ g
        dk += db.mT @ x
        dv += pb.mT @ g
    if dout is None:
        return y
    dk += (dkc / count[:, None]).index_select(1, ids)
    dv += (dvc / count[:, None]).index_select(1, ids)
    return y, dq, dk, dv
