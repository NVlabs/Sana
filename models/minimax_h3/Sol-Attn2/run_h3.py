"""MiniMax-H3 end-to-end video generation & comparison runner for Sol-Attn2.

Compares Dense BF16 SDPA against 4-bit Sol-Attn2 (SM100a B200, SM103a B300 & SM120a RTX PRO 6000 / 5090),
including 0%-sparsity 4-bit dense attention and SM100a/SM103a online K64_bar / hierarchical K256->K64
reordering, with FP32 VAE decoding, LPIPS / PSNR / SSIM / temporal consistency, and MP4 export.

Examples:
  # 5s (124f) 50-step comparison on B300 (SM103a)
  python3 models/minimax_h3/Sol-Attn2/run_h3.py \
      --arms dense raster k64bar_hier \
      --num-frames 124 --steps 50 --density 0.10 --schedule u10 \
      --out-dir outputs/h3_5s

  # 10s (243f) 4-bit dense + 80%-sparse comparison on RTX PRO 6000 / RTX 5090 (SM120a)
  python3 models/minimax_h3/Sol-Attn2/run_h3.py \
      --arms dense dense_4bit raster \
      --num-frames 243 --steps 50 --density 0.20 --schedule front \
      --out-dir outputs/h3_10s
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from attention_hook import SolAttn2H3Operator, clip_geometry, install_h3_hooks
from metrics import compare_videos, encode_mp4, stability_stats

DEFAULT_REPO = "MiniMaxAI/MiniMax-H3"
DEFAULT_REV = "bfc8ed0353f5a9733be73e6b2c98ec0948195b86"

PROMPT_PRESETS = {
    "tram": (
        "integrated_multimodal_description: [Shot 1] "
        "Street level at blue hour in a rainy city. A yellow tram glides from left to right across wet "
        "cobblestones. The camera pans to follow its long wavering reflection. "
        "Rails humming, rain, a bell. One continuous shot, no people or captions."
    ),
}


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def download_model(repo: str, revision: str, local_dir: Path, patterns: list[str]) -> Path:
    from huggingface_hub import snapshot_download

    snapshot_download(repo, revision=revision, local_dir=str(local_dir), allow_patterns=patterns, max_workers=6)
    return local_dir


def encode_prompt(model_dir: Path, prompt: str, device: torch.device):
    from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

    processor = Qwen3VLProcessor.from_pretrained(model_dir, subfolder="processor", local_files_only=True)
    encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        model_dir, subfolder="text_encoder", dtype=torch.bfloat16, local_files_only=True
    ).eval().to(device)
    ids = processor.tokenizer(prompt, add_special_tokens=False)["input_ids"]
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    typ = torch.tensor(processor.create_mm_token_type_ids([ids]), dtype=torch.long, device=device)
    with torch.no_grad():
        res = encoder.model(
            input_ids=inp,
            attention_mask=torch.ones_like(inp),
            mm_token_type_ids=typ,
            use_cache=False,
            output_hidden_states=True,
        )
    emb = res.hidden_states[50][0].cpu().reshape(1, -1, 5120).contiguous().to(torch.bfloat16)
    tags = torch.ones(len(ids), dtype=torch.long)
    del res, encoder, processor
    gc.collect()
    torch.cuda.empty_cache()
    return emb, tags


def normalize_frames(vid, num_frames: int, height: int, width: int) -> torch.Tensor:
    if isinstance(vid, list):
        vid = vid[0]
    v = torch.from_numpy(vid).float() if isinstance(vid, np.ndarray) else vid.detach().cpu().float()
    if v.ndim == 5:
        v = v[0]
    if v.shape[0] == 3:
        v = v.permute(1, 0, 2, 3)
    elif v.shape[-1] == 3:
        v = v.permute(0, 3, 1, 2)
    assert tuple(v.shape) == (num_frames, 3, height, width), f"unexpected frame shape {tuple(v.shape)}"
    if v.min() < -0.1:
        v.add_(1.0).mul_(0.5)
    elif v.max() > 1.5:
        v.div_(255.0)
    return v.clamp_(0.0, 1.0).contiguous()


def decode_latents(
    model_dir: Path,
    vid_lat: torch.Tensor,
    aud_lat: torch.Tensor,
    args,
    device: torch.device,
    *,
    num_latent_frames: int | None = None,
    num_audio_latents: int | None = None,
):
    from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio
    from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import MiniMaxH3DecodeStep
    from diffusers.video_processor import VideoProcessor

    exp_lf, exp_af = clip_geometry(args.num_frames)
    lf = int(num_latent_frames) if num_latent_frames is not None else exp_lf
    af = int(num_audio_latents) if num_audio_latents is not None else exp_af

    dpipe = MiniMaxH3DecodeStep().init_pipeline(str(model_dir))
    vae = AutoencoderKLMiniMaxH3.from_pretrained(
        model_dir / "vae", torch_dtype=torch.float32, local_files_only=True
    ).to(device).eval()
    vae.enable_tiling()
    avae = AutoencoderKLMiniMaxH3Audio.from_pretrained(
        model_dir / "audio_vae", torch_dtype=torch.float32, local_files_only=True
    ).to(device).eval()
    dpipe.update_components(
        vae=vae, audio_vae=avae, video_processor=VideoProcessor(vae_scale_factor=16, do_normalize=False)
    )
    with torch.no_grad():
        res = dpipe(
            latents=vid_lat.to(device),
            audio_latents=aud_lat.to(device),
            num_latent_frames=lf,
            latent_height=args.height // 16,
            latent_width=args.width // 16,
            num_audio_latents=af,
            output_type="pt",
            output=["videos", "audio"],
        )
    frames = normalize_frames(res["videos"], args.num_frames, args.height, args.width)
    wav = res["audio"][0] if isinstance(res["audio"], (list, tuple)) else res["audio"]
    wav = wav.detach().cpu().float()
    del dpipe, vae, avae, res
    gc.collect()
    torch.cuda.empty_cache()
    return frames, wav


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--arms",
        nargs="+",
        default=["dense", "raster", "k64bar_hier"],
        choices=["dense", "dense_4bit", "raster", "cube444", "k64bar_flat", "k64bar_hier"],
    )
    p.add_argument("--preset", choices=sorted(PROMPT_PRESETS), default="tram")
    p.add_argument("--prompt", help="Custom prompt text (overrides --preset)")
    p.add_argument("--model-dir", help="Local MiniMax-H3 directory (downloads from HF if omitted)")
    p.add_argument("--repo", default=DEFAULT_REPO)
    p.add_argument("--revision", default=DEFAULT_REV)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--dense-calls", type=int, default=10)
    p.add_argument("--dense-layers", type=int, default=2)
    p.add_argument("--density", type=float, default=0.20, help="Target Exact density (negative -> use --fixed-beta)")
    p.add_argument("--fixed-beta", type=float, default=1.35)
    p.add_argument("--calibration", choices=["feedback", "bisect", "fixed"], default="feedback")
    p.add_argument(
        "--prefix-bf16",
        action="store_true",
        help="Force BF16 SDPA prefix backfill on SM100a/SM103a (default: exact 4-bit prefix in-core)",
    )
    p.add_argument(
        "--no-fuse-qknorm-rope",
        action="store_true",
        help="Disable SM100a/SM103a fused QK-RMSNorm + Partial/Full RoPE inside Prep kernels",
    )
    p.add_argument("--schedule", choices=["front", "u10", "flat"], default="front")
    p.add_argument("--refresh-mode", choices=["ev4", "online", "first", "every"], default="ev4")
    p.add_argument("--alpha-q", type=float, default=0.25)
    p.add_argument("--fine-topk", type=int, default=1, choices=[1, 2])
    p.add_argument("--init-passes", type=int, default=1, help="Initial passes on first sparse call (2-3 for few-step)")
    p.add_argument("--height", type=int, default=768)
    p.add_argument("--width", type=int, default=1344)
    p.add_argument("--num-frames", type=int, default=124, help="124 (~5s), 243 (~10s), or 345 (~14.4s)")
    p.add_argument("--seed", type=int, default=2302)
    p.add_argument("--out-dir", default="outputs/h3_sol_attn2")
    args = p.parse_args()

    # Validate geometry upfront before loading large weights.
    exp_lf, exp_af = clip_geometry(args.num_frames)
    if args.height % 32 != 0 or args.width % 32 != 0:
        raise ValueError(f"height and width must be multiples of 32, got {args.height}x{args.width}")
    grid_hw = (args.height // 32, args.width // 32)

    device = torch.device("cuda", 0)
    torch.set_grad_enabled(False)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt = args.prompt or PROMPT_PRESETS[args.preset]

    if args.model_dir:
        model_dir = Path(args.model_dir)
    else:
        model_dir = out_dir / "_hf_minimax_h3"
        download_model(
            args.repo,
            args.revision,
            model_dir,
            [
                "model_index.json",
                "modular_model_index.json",
                "processor/*",
                "text_encoder/*",
                "transformer/*",
                "vae/*",
                "audio_vae/*",
                "scheduler/*",
                "audio_scheduler/*",
            ],
        )

    emb, tags = encode_prompt(model_dir, prompt, device)

    from diffusers import MiniMaxH3Scheduler
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
    from diffusers.modular_pipelines.minimax_h3 import modular_blocks_minimax_h3 as mb

    blocks = mb.MiniMaxH3Blocks()
    for rm in ("text_encoder", "vae_encoder", "decode"):
        blocks.sub_blocks.pop(rm, None)
    pipe = blocks.init_pipeline(str(model_dir))
    tr = MiniMaxH3Transformer3DModel.from_pretrained(
        model_dir / "transformer", torch_dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True
    )
    pipe.update_components(
        transformer=tr,
        scheduler=MiniMaxH3Scheduler.from_pretrained(str(model_dir), subfolder="scheduler", local_files_only=True),
        audio_scheduler=MiniMaxH3Scheduler.from_pretrained(
            str(model_dir), subfolder="audio_scheduler", local_files_only=True
        ),
    )
    pipe.transformer.requires_grad_(False).eval().to(device)
    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=True)

    target_density = None if args.density < 0 else args.density
    total_calls = max(1, args.steps - 1)
    latents, arm_meta = {}, {}

    for arm in args.arms:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        op = None if arm == "dense" else SolAttn2H3Operator(
            arm,
            dense_calls=args.dense_calls,
            total_calls=total_calls,
            target_density=target_density,
            fixed_beta=args.fixed_beta,
            calibration=args.calibration,
            prefix_bf16=True if args.prefix_bf16 else None,
            fuse_qknorm_rope=False if args.no_fuse_qknorm_rope else None,
            schedule=args.schedule,
            refresh_mode=args.refresh_mode,
            alpha_q=args.alpha_q,
            fine_topk=args.fine_topk,
            init_passes=args.init_passes,
            grid_hw=grid_hw,
        )
        _, restore = install_h3_hooks(
            pipe, op, dense_calls=args.dense_calls, dense_layers=args.dense_layers, label=arm
        )
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                out = pipe(
                    prompt_embeds=emb.to(device),
                    text_token_tags=tags,
                    height=args.height,
                    width=args.width,
                    num_frames=args.num_frames,
                    num_inference_steps=args.steps,
                    generator=torch.Generator().manual_seed(args.seed),
                    output=["latents", "audio_latents"],
                )
            torch.cuda.synchronize()
            secs = time.perf_counter() - t0
        finally:
            restore()
        vlat = out["latents"].detach().cpu().float()
        alat = out["audio_latents"].detach().cpu().float()
        latents[arm] = (vlat, alat)
        arm_meta[arm] = dict(
            seconds=round(secs, 2),
            lat_sha=sha_bytes(vlat.numpy().tobytes())[:16],
            **(op.summary() if op is not None else {}),
        )
        print(f"  [DONE] {arm:14s} | {json.dumps(arm_meta[arm])}", flush=True)
        del op
        gc.collect()
        torch.cuda.empty_cache()

    del pipe, tr
    gc.collect()
    torch.cuda.empty_cache()

    import lpips

    lp_net = lpips.LPIPS(net="alex").eval().to(device)

    # Always decode "dense" first as the ground-truth reference regardless of --arms order.
    decode_order = (
        ["dense"] + [a for a in args.arms if a != "dense"] if "dense" in args.arms else list(args.arms)
    )
    ref_arm = decode_order[0] if decode_order else None
    ref_sample, results = None, {}
    for arm in decode_order:
        vlat, alat = latents[arm]
        frames, wav = decode_latents(
            model_dir, vlat, alat, args, device, num_latent_frames=exp_lf, num_audio_latents=exp_af
        )
        sample = dict(frames=frames, wav=wav, vid_lat=vlat, aud_lat=alat)
        st = stability_stats(sample)
        if ref_sample is None:
            ref_sample = sample
            cmp = {}
        else:
            cmp = compare_videos(sample, ref_sample, lp_net)
        encode_mp4(out_dir / f"{args.preset}-{arm}.mp4", frames)
        results[arm] = dict(meta=arm_meta[arm], reference_arm=ref_arm, metrics=cmp, stability=st)
        print(f"  [EVAL] {arm:14s} (ref={ref_arm}) | metrics={cmp} | stability={st}", flush=True)
        if sample is not ref_sample:
            del sample, frames, wav
            gc.collect()

    (out_dir / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"SAVED {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
