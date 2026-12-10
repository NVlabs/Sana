"""CPU regressions for MiniMax-H3 wrapper signature preservation (Issues #591, #592)."""

from __future__ import annotations

import contextlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import types

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
MINIMAX_H3_DIR = REPO / "models" / "minimax_h3"

STRUCTURAL_KWARGS = (
    "token_tags",
    "position_ids",
    "video_indices",
    "audio_indices",
    "text_indices",
)


class _FakeTimer:
    def __init__(self) -> None:
        self.devices: list[torch.device] = []

    @contextlib.contextmanager
    def span(self, device: torch.device):
        self.devices.append(device)
        yield

    def __len__(self) -> int:
        return len(self.devices)


class _DummyRoPE(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("inv_freq", torch.ones(4), persistent=False)
        self.recorded_calls: list[tuple[torch.Tensor, float]] = []

    def forward(self, position_ids: torch.Tensor, *, scale: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
        self.recorded_calls.append((position_ids, scale))
        scaled = position_ids.float() * scale
        return scaled, scaled


class _DummyTransformer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.rope = _DummyRoPE()
        self.is_cache_enabled = False
        self.cache_configs: list[object] = []
        self._active_contexts: list[str] = []
        self.recorded_calls: list[dict] = []

    def enable_cache(self, config: object) -> None:
        self.cache_configs.append(config)
        self.is_cache_enabled = True

    def disable_cache(self) -> None:
        self.is_cache_enabled = False

    @contextlib.contextmanager
    def cache_context(self, name: str):
        self._active_contexts.append(name)
        try:
            yield
        finally:
            self._active_contexts.pop()

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        timestep: torch.Tensor | None = None,
        audio_hidden_states: torch.Tensor | None = None,
        timestep_indices: torch.Tensor | None = None,
        token_tags: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        video_indices: torch.Tensor | None = None,
        audio_indices: torch.Tensor | None = None,
        text_indices: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        return_dict: bool = True,
    ) -> torch.Tensor:
        if position_ids is not None:
            self.rope(position_ids, scale=2.0)
        self.recorded_calls.append(
            {
                "hidden_states": hidden_states,
                "encoder_hidden_states": encoder_hidden_states,
                "timestep": timestep,
                "audio_hidden_states": audio_hidden_states,
                "timestep_indices": timestep_indices,
                "token_tags": token_tags,
                "position_ids": position_ids,
                "video_indices": video_indices,
                "audio_indices": audio_indices,
                "text_indices": text_indices,
                "attention_mask": attention_mask,
                "return_dict": return_dict,
                "cache_contexts": tuple(self._active_contexts),
            }
        )
        return hidden_states + 1.0


class _DummyVAE(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.recorded_calls: list[dict] = []

    def decode(
        self,
        z: torch.Tensor,
        return_dict: bool = True,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        self.recorded_calls.append({"z": z, "return_dict": return_dict, "generator": generator})
        return z * 2.0


def _structural_inputs(seq_len: int = 12) -> dict[str, torch.Tensor]:
    return {
        "token_tags": torch.zeros(seq_len, dtype=torch.long),
        "position_ids": torch.arange(seq_len * 3, dtype=torch.long).view(seq_len, 3),
        "video_indices": torch.arange(4, seq_len, dtype=torch.long),
        "audio_indices": torch.tensor([2, 3], dtype=torch.long),
        "text_indices": torch.tensor([0, 1], dtype=torch.long),
    }


def _filter_kwargs_like_diffusers(fn, kwargs: dict) -> dict:
    """Simulate diffusers >= 0.40's inspect.signature(module.forward).parameters kwarg filter."""
    accepted = set(inspect.signature(fn).parameters)
    return {key: value for key, value in kwargs.items() if key in accepted}


def _install_diffusers_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    diffusers_mod = types.ModuleType("diffusers")
    diffusers_mod.__path__ = []

    hooks_mod = types.ModuleType("diffusers.hooks")
    hooks_mod.__path__ = []

    class FirstBlockCacheConfig:
        def __init__(self, threshold: float = 0.08) -> None:
            self.threshold = threshold

    hooks_mod.FirstBlockCacheConfig = FirstBlockCacheConfig

    helpers_mod = types.ModuleType("diffusers.hooks._helpers")

    class TransformerBlockMetadata:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    class TransformerBlockRegistry:
        _entries: dict[type, object] = {}

        @classmethod
        def get(cls, model_class: type):
            if model_class not in cls._entries:
                raise KeyError(model_class)
            return cls._entries[model_class]

        @classmethod
        def register(cls, model_class: type, metadata: object) -> None:
            cls._entries[model_class] = metadata

    helpers_mod.TransformerBlockMetadata = TransformerBlockMetadata
    helpers_mod.TransformerBlockRegistry = TransformerBlockRegistry

    models_mod = types.ModuleType("diffusers.models")
    models_mod.__path__ = []

    parallel_mod = types.ModuleType("diffusers.models._modeling_parallel")

    class ContextParallelInput:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    class ContextParallelOutput:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    parallel_mod.ContextParallelInput = ContextParallelInput
    parallel_mod.ContextParallelOutput = ContextParallelOutput

    transformers_mod = types.ModuleType("diffusers.models.transformers")
    transformers_mod.__path__ = []

    h3_mod = types.ModuleType("diffusers.models.transformers.transformer_minimax_h3")

    class MiniMaxH3TransformerBlock:
        pass

    h3_mod.MiniMaxH3TransformerBlock = MiniMaxH3TransformerBlock

    diffusers_mod.hooks = hooks_mod
    hooks_mod._helpers = helpers_mod
    diffusers_mod.models = models_mod
    models_mod._modeling_parallel = parallel_mod
    models_mod.transformers = transformers_mod
    transformers_mod.transformer_minimax_h3 = h3_mod

    for name, mod in (
        ("diffusers", diffusers_mod),
        ("diffusers.hooks", hooks_mod),
        ("diffusers.hooks._helpers", helpers_mod),
        ("diffusers.models", models_mod),
        ("diffusers.models._modeling_parallel", parallel_mod),
        ("diffusers.models.transformers", transformers_mod),
        ("diffusers.models.transformers.transformer_minimax_h3", h3_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)


def _load_module(monkeypatch: pytest.MonkeyPatch, path: Path, name: str):
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def _load_gb10_module(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, filename: str, name: str):
    qwen_dir = tmp_path / "qwen_fp8"
    qwen_dir.mkdir(exist_ok=True)
    (qwen_dir / "config.json").write_text(
        json.dumps({"quantization_config": {"ignored_layers": []}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_cache"))
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.setenv("H3_MODEL_ROOT", str(tmp_path / "h3_snapshot"))
    monkeypatch.setenv("H3_QWEN_FP8", str(qwen_dir))
    monkeypatch.setenv("H3_DIT_CHECKPOINT", str(tmp_path / "dit.safetensors"))

    paths_mod = _load_module(monkeypatch, MINIMAX_H3_DIR / "GB10" / "paths.py", "paths")
    assert paths_mod is sys.modules["paths"]
    return _load_module(monkeypatch, MINIMAX_H3_DIR / "GB10" / filename, name)


def test_gb10_instrument_preserves_forward_and_decode_signatures(monkeypatch, tmp_path):
    gpu_infer = _load_gb10_module(monkeypatch, tmp_path, "gpu_infer.py", "minimax_h3_gb10_gpu_infer_test")

    transformer = _DummyTransformer()
    expected_forward_sig = inspect.signature(transformer.forward)
    denoise_timer = _FakeTimer()

    gpu_infer.instrument(transformer, denoise_timer)

    assert inspect.signature(transformer.forward) == expected_forward_sig
    assert transformer.forward.__name__ == "forward"
    for name in STRUCTURAL_KWARGS:
        assert name in inspect.signature(transformer.forward).parameters

    hidden_states = torch.zeros(1, 12, 4)
    structural = _structural_inputs(seq_len=12)
    filtered = _filter_kwargs_like_diffusers(transformer.forward, structural)
    assert set(filtered) == set(STRUCTURAL_KWARGS)

    out = transformer(hidden_states, **filtered)
    assert torch.equal(out, hidden_states + 1.0)
    assert len(denoise_timer) == 1
    assert denoise_timer.devices == [torch.device("cpu")]
    for name, expected in structural.items():
        assert torch.equal(transformer.recorded_calls[-1][name], expected)

    vae = _DummyVAE()
    expected_decode_sig = inspect.signature(vae.decode)
    decode_timer = _FakeTimer()

    gpu_infer.instrument(vae, decode_timer, method="decode")

    assert inspect.signature(vae.decode) == expected_decode_sig
    assert vae.decode.__name__ == "decode"
    z = torch.ones(1, 4, 2, 2)
    filtered_decode = _filter_kwargs_like_diffusers(vae.decode, {"return_dict": False, "generator": None})
    assert filtered_decode == {"return_dict": False, "generator": None}
    decoded = vae.decode(z, **filtered_decode)
    assert torch.equal(decoded, z * 2.0)
    assert len(decode_timer) == 1
    assert decode_timer.devices == [torch.device("cpu")]
    assert vae.recorded_calls[-1]["return_dict"] is False


def test_gb200_instrument_and_probe_sequence_length_preserve_signatures(monkeypatch):
    gpu_infer_cp = _load_module(
        monkeypatch,
        MINIMAX_H3_DIR / "GB200" / "gpu_infer_cp.py",
        "minimax_h3_gb200_gpu_infer_cp_test",
    )

    transformer = _DummyTransformer()
    expected_forward_sig = inspect.signature(transformer.forward)
    expected_rope_sig = inspect.signature(transformer.rope.forward)

    probe: dict[str, int] = {}
    gpu_infer_cp.probe_sequence_length(transformer, probe)
    assert inspect.signature(transformer.rope.forward) == expected_rope_sig
    assert transformer.rope.forward.__name__ == "forward"

    denoise_timer = _FakeTimer()
    gpu_infer_cp.instrument(transformer, denoise_timer)
    assert inspect.signature(transformer.forward) == expected_forward_sig
    assert transformer.forward.__name__ == "forward"

    rope_timer = _FakeTimer()
    gpu_infer_cp.instrument(transformer.rope, rope_timer)
    assert inspect.signature(transformer.rope.forward) == expected_rope_sig

    hidden_states = torch.zeros(1, 15, 4)
    structural = _structural_inputs(seq_len=15)
    filtered = _filter_kwargs_like_diffusers(transformer.forward, structural)
    assert set(filtered) == set(STRUCTURAL_KWARGS)

    out = transformer(hidden_states, **filtered)
    assert torch.equal(out, hidden_states + 1.0)
    assert probe["packed_sequence_length"] == 15
    assert len(denoise_timer) == 1
    assert len(rope_timer) == 1
    assert transformer.rope.recorded_calls[-1][1] == 2.0
    for name, expected in structural.items():
        assert torch.equal(transformer.recorded_calls[-1][name], expected)

    rope_filtered = _filter_kwargs_like_diffusers(
        transformer.rope.forward,
        {"position_ids": structural["position_ids"], "scale": 3.0, "unused_kwarg": 1},
    )
    assert set(rope_filtered) == {"position_ids", "scale"}
    cos, _ = transformer.rope(**rope_filtered)
    assert torch.equal(cos, structural["position_ids"].float() * 3.0)
    assert len(rope_timer) == 2
    assert transformer.rope.recorded_calls[-1][1] == 3.0

    vae = _DummyVAE()
    expected_decode_sig = inspect.signature(vae.decode)
    decode_timer = _FakeTimer()
    gpu_infer_cp.instrument(vae, decode_timer, method="decode")
    assert inspect.signature(vae.decode) == expected_decode_sig
    z = torch.ones(1, 4, 2, 2)
    assert torch.equal(vae.decode(z, return_dict=False), z * 2.0)
    assert len(decode_timer) == 1


def test_gb10_apply_and_remove_cache_preserve_signature(monkeypatch, tmp_path):
    _install_diffusers_stubs(monkeypatch)
    cache_line = _load_gb10_module(monkeypatch, tmp_path, "cache_line.py", "minimax_h3_gb10_cache_line_test")

    transformer = _DummyTransformer()
    expected_sig = inspect.signature(transformer.forward)

    cache_line.apply_cache(transformer, threshold=0.08)
    assert transformer.is_cache_enabled is True
    assert inspect.signature(transformer.forward) == expected_sig
    assert transformer.forward.__name__ == "forward"

    hidden_states = torch.zeros(1, 12, 4)
    structural = _structural_inputs(seq_len=12)
    filtered = _filter_kwargs_like_diffusers(transformer.forward, structural)
    assert set(filtered) == set(STRUCTURAL_KWARGS)

    transformer(hidden_states, **filtered)
    assert transformer.recorded_calls[-1]["cache_contexts"] == ("denoise",)
    for name, expected in structural.items():
        assert torch.equal(transformer.recorded_calls[-1][name], expected)

    # Re-applying cache keeps the existing wrapper and its signature intact.
    cache_line.apply_cache(transformer, threshold=0.12)
    assert inspect.signature(transformer.forward) == expected_sig

    cache_line.remove_cache(transformer)
    assert transformer.is_cache_enabled is False
    assert transformer._h3_cache_context_wrapped is False
    assert inspect.signature(transformer.forward) == expected_sig

    transformer(hidden_states, **_filter_kwargs_like_diffusers(transformer.forward, structural))
    assert transformer.recorded_calls[-1]["cache_contexts"] == ()


def test_gb200_bind_cache_context_preserves_signature(monkeypatch):
    cache_line = _load_module(
        monkeypatch,
        MINIMAX_H3_DIR / "GB200" / "cache_line.py",
        "minimax_h3_gb200_cache_line_test",
    )

    transformer = _DummyTransformer()
    expected_sig = inspect.signature(transformer.forward)

    cache_line.bind_cache_context(transformer, name="cond")
    assert inspect.signature(transformer.forward) == expected_sig
    assert transformer.forward.__name__ == "forward"

    # Second call is idempotent.
    wrapped_once = transformer.forward
    cache_line.bind_cache_context(transformer, name="other")
    assert transformer.forward is wrapped_once
    assert inspect.signature(transformer.forward) == expected_sig

    hidden_states = torch.zeros(1, 12, 4)
    structural = _structural_inputs(seq_len=12)
    filtered = _filter_kwargs_like_diffusers(transformer.forward, structural)
    assert set(filtered) == set(STRUCTURAL_KWARGS)

    transformer(hidden_states, **filtered)
    assert transformer.recorded_calls[-1]["cache_contexts"] == ("cond",)
    for name, expected in structural.items():
        assert torch.equal(transformer.recorded_calls[-1][name], expected)


@pytest.mark.parametrize(
    "rel_path",
    [
        Path("GB200") / "cp_plan.py",
        Path("Sol-H3") / "h3_runtime" / "cp_plan.py",
    ],
    ids=["GB200", "Sol-H3"],
)
def test_cp_plan_assert_no_attention_mask_preserves_signature_and_guards(monkeypatch, rel_path):
    _install_diffusers_stubs(monkeypatch)
    mod_name = f"minimax_h3_cp_plan_{rel_path.parts[0].lower().replace('-', '_')}"
    cp_plan = _load_module(monkeypatch, MINIMAX_H3_DIR / rel_path, mod_name)

    transformer = _DummyTransformer()
    expected_sig = inspect.signature(transformer.forward)

    cp_plan.assert_no_attention_mask(transformer)
    assert inspect.signature(transformer.forward) == expected_sig
    assert transformer.forward.__name__ == "forward"

    hidden_states = torch.zeros(1, 12, 4)
    structural = _structural_inputs(seq_len=12)
    filtered = _filter_kwargs_like_diffusers(transformer.forward, structural)
    assert set(filtered) == set(STRUCTURAL_KWARGS)

    transformer(hidden_states, **filtered)
    for name, expected in structural.items():
        assert torch.equal(transformer.recorded_calls[-1][name], expected)

    mask = torch.ones(12, 12)
    with pytest.raises(RuntimeError, match="attention_mask"):
        transformer(hidden_states, attention_mask=mask)

    positional_args = [
        hidden_states,
        None,
        None,
        None,
        None,
        structural["token_tags"],
        structural["position_ids"],
        structural["video_indices"],
        structural["audio_indices"],
        structural["text_indices"],
        mask,
    ]
    with pytest.raises(RuntimeError, match="attention_mask"):
        transformer(*positional_args)


def test_gb10_stacked_cache_and_instrument_with_diffusers_kwarg_filter(monkeypatch, tmp_path):
    _install_diffusers_stubs(monkeypatch)
    cache_line = _load_gb10_module(monkeypatch, tmp_path, "cache_line.py", "minimax_h3_gb10_stack_cache")
    gpu_infer = _load_gb10_module(monkeypatch, tmp_path, "gpu_infer.py", "minimax_h3_gb10_stack_infer")

    transformer = _DummyTransformer()
    expected_sig = inspect.signature(transformer.forward)
    denoise_timer = _FakeTimer()

    cache_line.apply_cache(transformer, threshold=0.08)
    gpu_infer.instrument(transformer, denoise_timer)

    assert inspect.signature(transformer.forward) == expected_sig

    hidden_states = torch.zeros(1, 12, 4)
    structural = _structural_inputs(seq_len=12)
    candidate_kwargs = {**structural, "unsupported_future_kwarg": "ignored"}
    filtered = _filter_kwargs_like_diffusers(transformer.forward, candidate_kwargs)

    assert set(filtered) == set(STRUCTURAL_KWARGS)
    assert "unsupported_future_kwarg" not in filtered

    out = transformer(hidden_states, **filtered)
    assert torch.equal(out, hidden_states + 1.0)
    assert len(denoise_timer) == 1
    assert transformer.recorded_calls[-1]["cache_contexts"] == ("denoise",)
    for name, expected in structural.items():
        assert torch.equal(transformer.recorded_calls[-1][name], expected)


@pytest.mark.parametrize(
    "cp_rel_path",
    [
        Path("GB200") / "cp_plan.py",
        Path("Sol-H3") / "h3_runtime" / "cp_plan.py",
    ],
    ids=["GB200", "Sol-H3"],
)
def test_gb200_stacked_cp_cache_and_instrument_with_diffusers_kwarg_filter(monkeypatch, cp_rel_path):
    _install_diffusers_stubs(monkeypatch)
    cp_mod_name = f"minimax_h3_stack_cp_{cp_rel_path.parts[0].lower().replace('-', '_')}"
    cp_plan = _load_module(monkeypatch, MINIMAX_H3_DIR / cp_rel_path, cp_mod_name)
    cache_line = _load_module(
        monkeypatch,
        MINIMAX_H3_DIR / "GB200" / "cache_line.py",
        "minimax_h3_gb200_stack_cache",
    )
    gpu_infer_cp = _load_module(
        monkeypatch,
        MINIMAX_H3_DIR / "GB200" / "gpu_infer_cp.py",
        "minimax_h3_gb200_stack_infer",
    )

    transformer = _DummyTransformer()
    expected_forward_sig = inspect.signature(transformer.forward)
    expected_rope_sig = inspect.signature(transformer.rope.forward)
    denoise_timer = _FakeTimer()
    probe: dict[str, int] = {}

    gpu_infer_cp.probe_sequence_length(transformer, probe)
    cp_plan.assert_no_attention_mask(transformer)
    cache_line.bind_cache_context(transformer, name="cond")
    gpu_infer_cp.instrument(transformer, denoise_timer)

    assert inspect.signature(transformer.forward) == expected_forward_sig
    assert inspect.signature(transformer.rope.forward) == expected_rope_sig

    hidden_states = torch.zeros(1, 14, 4)
    structural = _structural_inputs(seq_len=14)
    candidate_kwargs = {**structural, "unsupported_future_kwarg": "ignored"}
    filtered = _filter_kwargs_like_diffusers(transformer.forward, candidate_kwargs)

    assert set(filtered) == set(STRUCTURAL_KWARGS)
    assert "unsupported_future_kwarg" not in filtered

    out = transformer(hidden_states, **filtered)
    assert torch.equal(out, hidden_states + 1.0)
    assert len(denoise_timer) == 1
    assert probe["packed_sequence_length"] == 14
    assert transformer.recorded_calls[-1]["cache_contexts"] == ("cond",)
    for name, expected in structural.items():
        assert torch.equal(transformer.recorded_calls[-1][name], expected)

    with pytest.raises(RuntimeError, match="attention_mask"):
        transformer(hidden_states, attention_mask=torch.ones(14, 14))
