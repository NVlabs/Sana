"""Video quality, temporal consistency, luminance stability & MP4 export utilities."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def psnr_val(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = (a.float() - b.float()).pow(2).mean().item()
    return 99.0 if mse < 1e-12 else 10.0 * math.log10(1.0 / mse)


def ssim_val(a: torch.Tensor, b: torch.Tensor) -> float:
    x, y = a.float(), b.float()
    c1, c2 = 0.01**2, 0.03**2
    mx = F.avg_pool2d(x, 11, 1, 5)
    my = F.avg_pool2d(y, 11, 1, 5)
    sx = F.avg_pool2d(x * x, 11, 1, 5) - mx * mx
    sy = F.avg_pool2d(y * y, 11, 1, 5) - my * my
    sxy = F.avg_pool2d(x * y, 11, 1, 5) - mx * my
    return (((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sx + sy + c2))).mean().item()


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float((af - bf).norm().item() / max(bf.norm().item(), 1e-12))


def stability_stats(sample: dict) -> dict:
    """Compute per-frame luminance flicker & saturation drift diagnostics."""
    f = sample["frames"].float()
    lum = 0.299 * f[:, 0] + 0.587 * f[:, 1] + 0.114 * f[:, 2]
    ml = lum.mean(dim=(1, 2))
    dl = (ml[1:] - ml[:-1]).abs()
    return dict(
        luma_mean=round(ml.mean().item(), 4),
        luma_max_step=round(dl.max().item(), 4),
        luma_p95_step=round(torch.quantile(dl, 0.95).item(), 4),
        sat_high_pct=round((f > 0.995).float().mean().item() * 100.0, 3),
        sat_low_pct=round((f < 0.005).float().mean().item() * 100.0, 3),
    )


def compare_videos(cand: dict, ref: dict, lpips_net) -> dict:
    """Compute LPIPS, PSNR, SSIM, temporal consistency, and latent/audio L2 vs dense reference."""
    cf, rf = cand["frames"], ref["frames"]
    n = cf.shape[0]
    lp = []
    dev = next(lpips_net.parameters()).device
    with torch.no_grad():
        for i in range(0, n, 16):
            a = cf[i : i + 16].to(dev) * 2.0 - 1.0
            b = rf[i : i + 16].to(dev) * 2.0 - 1.0
            lp.append(lpips_net(a, b).flatten().cpu())
    lp_all = torch.cat(lp)
    out = dict(
        lpips=round(lp_all.mean().item(), 5),
        lpips_p95=round(torch.quantile(lp_all, 0.95).item(), 5),
        psnr=round(psnr_val(cf, rf), 3),
        ssim=round(ssim_val(cf, rf), 5),
        temp_diff_l1=round(((cf[1:] - cf[:-1]) - (rf[1:] - rf[:-1])).abs().mean().item(), 5),
    )
    if "vid_lat" in cand and "vid_lat" in ref:
        out["vid_lat_rel_l2"] = round(rel_l2(cand["vid_lat"], ref["vid_lat"]), 5)
    if "aud_lat" in cand and "aud_lat" in ref:
        out["aud_lat_rel_l2"] = round(rel_l2(cand["aud_lat"], ref["aud_lat"]), 5)
    if "wav" in cand and "wav" in ref:
        out["wav_rel_l2"] = round(rel_l2(cand["wav"], ref["wav"]), 5)
    return out


def encode_mp4(path: Path, frames: torch.Tensor, fps: int = 24):
    """Write ``[F, 3, H, W]`` float32 ``[0, 1]`` tensor to H.264 MP4."""
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    arr = (frames.clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy() * 255.0 + 0.5).astype(np.uint8)
    with imageio.get_writer(
        str(path), fps=fps, codec="libx264", quality=8, macro_block_size=1, ffmpeg_params=["-pix_fmt", "yuv420p"]
    ) as w:
        for fr in arr:
            w.append_data(fr)
