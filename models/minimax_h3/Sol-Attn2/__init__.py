"""MiniMax-H3 integration for Sol-Attn2 4-bit sparse attention."""
from .attention_hook import (
    SolAttn2H3Operator,
    clip_geometry,
    install_h3_hooks,
    make_refresh_calls,
)

__all__ = [
    "SolAttn2H3Operator",
    "clip_geometry",
    "install_h3_hooks",
    "make_refresh_calls",
]
