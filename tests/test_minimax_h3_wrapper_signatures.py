"""The H3 forward wrappers must keep the wrapped signature (#591, #592)."""

import ast
import inspect
import sys
from pathlib import Path

import torch

H3 = Path(__file__).resolve().parents[1] / "models" / "minimax_h3"
WRAPPER_FILES = [
    "GB10/cache_line.py",
    "GB10/gpu_infer.py",
    "GB200/cache_line.py",
    "GB200/cp_plan.py",
    "GB200/gpu_infer_cp.py",
    "Sol-H3/h3_runtime/cp_plan.py",
]


def test_every_forwarding_wrapper_uses_functools_wraps():
    for name in WRAPPER_FILES:
        for node in ast.walk(ast.parse((H3 / name).read_text())):
            if isinstance(node, ast.FunctionDef) and node.args.vararg and node.args.kwarg:
                calls = {c.func.id for c in ast.walk(node) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
                if "original" in calls:
                    assert any("functools.wraps" in ast.unparse(d) for d in node.decorator_list), (name, node.name)


def test_bound_forward_keeps_signature():
    sys.path.insert(0, str(H3 / "GB200"))
    from cache_line import bind_cache_context

    class Transformer(torch.nn.Module):
        def forward(self, hidden_states, *, token_tags=None, position_ids=None):
            return hidden_states

        def cache_context(self, name):
            return torch.no_grad()

    model = Transformer()
    expected = inspect.signature(model.forward)
    bind_cache_context(model)
    assert inspect.signature(model.forward) == expected
    assert model.forward(1, token_tags=2) == 1
