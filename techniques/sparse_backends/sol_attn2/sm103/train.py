"""Fixed-mask surrogate backward."""
import torch
from . import fixed


class _Frozen(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, out, words):
        ctx.save_for_backward(q, k, v, words)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dout):
        q, k, v, words = ctx.saved_tensors
        def heads(x):
            return x[0].transpose(0, 1).float()
        _, *grad = fixed.mixed(heads(q), heads(k), heads(v), words, heads(dout))
        return (*(x.transpose(0, 1).unsqueeze(0).to(q.dtype) for x in grad), None, None)
