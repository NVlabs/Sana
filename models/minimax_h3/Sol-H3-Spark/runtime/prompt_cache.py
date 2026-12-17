"""Load the exact offline post-connector AV context cache.

The actual official refiner consumes only video_encoding and audio_encoding.
The Gemma attention mask has already been consumed by process_hidden_states;
it is not a third input to the joint AV denoiser. This module imports no model
framework until explicitly extracting or loading a cache.

Supports both schema_version=1 (single fixed generic prompt) and
schema_version=2 (multi-prompt cache holding per-case normalized user prompts
plus the fixed generic prompt, preserving zero extra resident GPU memory).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


FIXED_PROMPT = "4K, refined, high quality, cinematic detail, clean textures, natural motion."
STAGE2_PROMPT_MODES = ("fixed", "user")
H3_MULTIMODAL_PREFIX = "integrated_multimodal_description:"
RECIPE = {
    "boundary": "post_INT8_connector_video_and_audio_encoding",
    "text_encoder": "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
    "text_encoder_bytes": 15372969374,
    "connector": "ltx-2.5-22b-dev-transformer-comfy-int8-convrot.safetensors",
    "connector_bytes": 21504034224,
    "gemma_int8_linears": 328,
    "connector_int8_linears": 96,
    "weight_scale_dtype": "torch.float32",
    "context_dtype": "torch.bfloat16",
    "joint_audio_video": True,
    "mask_boundary": "consumed_inside_process_hidden_states_not_denoiser_input",
}
MAX_CACHE_BYTES = 64 * 1024**2
MAX_MULTI_CACHE_ENTRIES = 64
MAX_MULTI_CACHE_BYTES = 1024 * 1024**2
CONTEXT_SHAPES = {"video": (1, 1024, 4096), "audio": (1, 1024, 2048)}


def normalize_stage2_prompt(prompt: str) -> str:
    """Normalize a case prompt for Stage2 Gemma conditioning."""
    if not isinstance(prompt, str):
        raise ValueError("Stage2 prompt must be a string")
    text = prompt.strip()
    if text.startswith(H3_MULTIMODAL_PREFIX):
        text = text[len(H3_MULTIMODAL_PREFIX):].strip()
    if not text:
        raise ValueError("Stage2 prompt must be nonempty text")
    return text


def fingerprint(prompt, recipe=RECIPE):
    return hashlib.sha256(json.dumps({"prompt": prompt, "recipe": recipe},
        sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _validate_entry(entry, *, expected_prompt, torch_module):
    torch = torch_module
    if (not isinstance(entry, dict)
            or not isinstance(expected_prompt, str) or not expected_prompt.strip()
            or entry.get("prompt") != expected_prompt
            or entry.get("fingerprint") != fingerprint(expected_prompt)):
        raise ValueError("prompt cache entry prompt/fingerprint mismatch")
    contexts, manifest = entry.get("contexts"), entry.get("tensor_manifest")
    if not isinstance(contexts, dict) or set(contexts) != {"video", "audio"} or not isinstance(manifest, dict):
        raise ValueError("fixed prompt cache requires both post-connector AV contexts")
    for name, tensor in contexts.items():
        if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                or tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != CONTEXT_SHAPES[name]
                or any(size < 1 for size in tensor.shape)
                or tensor.numel() * tensor.element_size() > MAX_CACHE_BYTES
                or not bool(torch.isfinite(tensor).all())
                or manifest.get(name) != {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}):
            raise ValueError(f"invalid cached {name} context shape/dtype/finite manifest")
    stats = entry.get("prompt_stats")
    if (not isinstance(stats, dict) or stats.get("characters") != len(expected_prompt)
            or stats.get("truncated") is not False):
        raise ValueError("fixed prompt cache requires original nontruncated tokenizer stats")
    return entry


def validate_payload(payload, *, prompt=None, torch_module):
    """Bounded cache contract; no model weight scans or external downloads."""
    if not isinstance(payload, dict) or payload.get("recipe") != RECIPE:
        raise ValueError("fixed prompt cache prompt/model recipe mismatch")
    version = payload.get("schema_version")
    if version == 1:
        if not isinstance(prompt, str) or not prompt.strip() or payload.get("prompt") != prompt:
            raise ValueError("fixed prompt cache prompt/model recipe mismatch")
        _validate_entry(payload, expected_prompt=prompt, torch_module=torch_module)
        return payload
    if version == 2:
        entries = payload.get("entries")
        if (not isinstance(entries, dict) or not entries
                or len(entries) > MAX_MULTI_CACHE_ENTRIES):
            raise ValueError("multi-prompt cache requires a bounded non-empty entries mapping")
        for key, entry in entries.items():
            if not isinstance(entry, dict) or not isinstance(entry.get("prompt"), str):
                raise ValueError("multi-prompt cache entry missing prompt")
            entry_prompt = entry["prompt"]
            if key != fingerprint(entry_prompt):
                raise ValueError("multi-prompt cache entry key/fingerprint mismatch")
            _validate_entry(entry, expected_prompt=entry_prompt, torch_module=torch_module)
        if prompt is not None and fingerprint(prompt) not in entries:
            raise ValueError("required prompt missing from multi-prompt cache")
        return payload
    raise ValueError("fixed prompt cache prompt/model recipe mismatch")


class FixedPromptCache:
    def __init__(self, payload, *, prompt=FIXED_PROMPT, mode="fixed", torch_module, source_path=None):
        if mode not in STAGE2_PROMPT_MODES:
            raise ValueError(f"Stage2 prompt mode must be one of {STAGE2_PROMPT_MODES}")
        self.mode = mode
        required_prompt = prompt if mode == "fixed" else (
            payload.get("prompt") if isinstance(payload, dict) and payload.get("schema_version") == 1 else None
        )
        self.payload = validate_payload(payload, prompt=required_prompt, torch_module=torch_module)
        self.prompt, self.source_path = prompt, source_path
        self.context_calls = 0
        self.last_prompt = None
        self.last_fingerprint = None
        if self.payload["schema_version"] == 1:
            self._entries = {self.payload["fingerprint"]: self.payload}
        else:
            self._entries = self.payload["entries"]

    def _resolve_entry(self, prompt):
        if self.mode == "fixed":
            if prompt != self.prompt:
                raise ValueError("case prompt cannot be used with fixed Stage2 conditioning")
            return self._entries[fingerprint(self.prompt)]
        normalized = normalize_stage2_prompt(prompt)
        entry = self._entries.get(fingerprint(normalized))
        if entry is None:
            raise ValueError(
                "user Stage2 prompt is not present in the precomputed prompt cache; "
                "build a multi-prompt cache with runtime.cache_builder --prompts"
            )
        return entry

    def require_prompt(self, prompt):
        self._resolve_entry(prompt)

    def stats(self, prompt):
        entry = self._resolve_entry(prompt)
        source = "offline_fixed_prompt_cache" if self.mode == "fixed" else "offline_user_prompt_cache"
        return {**entry["prompt_stats"], "source": source}

    def contexts(self, prompt, device):
        entry = self._resolve_entry(prompt)
        # Explicit clone also isolates callers on CPU, where .to() can alias.
        values = tuple(entry["contexts"][name].to(device=device).clone()
                       for name in ("video", "audio"))
        self.context_calls += 1
        self.last_prompt = entry["prompt"]
        self.last_fingerprint = entry["fingerprint"]
        return values

    def receipt(self):
        if self.mode == "fixed":
            entry = self._entries[fingerprint(self.prompt)]
            return {"prompt": self.prompt, "fingerprint": entry["fingerprint"],
                "source_path": self.source_path, "recipe": dict(RECIPE),
                "tensor_manifest": entry["tensor_manifest"],
                "stage2_gemma_loaded": False, "stage2_connector_loaded": False,
                "gemma_encode_calls": 0, "connector_process_calls": 0,
                "context_copy_calls": self.context_calls}
        active_fp = self.last_fingerprint or next(iter(self._entries))
        active = self._entries[active_fp]
        return {"mode": "user", "entry_count": len(self._entries),
            "prompt": active["prompt"], "fingerprint": active["fingerprint"],
            "source_path": self.source_path, "recipe": dict(RECIPE),
            "tensor_manifest": active["tensor_manifest"],
            "stage2_gemma_loaded": False, "stage2_connector_loaded": False,
            "gemma_encode_calls": 0, "connector_process_calls": 0,
            "context_copy_calls": self.context_calls}


def load_cache(path, *, prompt=FIXED_PROMPT, mode="fixed", torch_module):
    path = Path(path).resolve(strict=True)
    max_bytes = MAX_CACHE_BYTES if mode == "fixed" else MAX_MULTI_CACHE_BYTES
    if not path.is_file() or not 0 < path.stat().st_size <= max_bytes:
        raise ValueError("fixed prompt cache exceeds bounded feature-only file contract")
    payload = torch_module.load(path, map_location="cpu", weights_only=True)
    if payload.get("schema_version") == 1 and path.stat().st_size > MAX_CACHE_BYTES:
        raise ValueError("fixed prompt cache exceeds bounded feature-only file contract")
    return FixedPromptCache(payload, prompt=prompt, mode=mode, torch_module=torch_module, source_path=str(path))
