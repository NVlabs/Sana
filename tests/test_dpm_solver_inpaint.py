import torch

from diffusion.scheduler.dpm_solver import DPMS


def test_sample_mask_keeps_the_unmasked_region():
    torch.manual_seed(0)
    model = lambda x, t, y, **_kwargs: torch.ones_like(x)  # noqa: E731
    cond = torch.zeros(1, 1, 4)
    scheduler = DPMS(model, cond, cond, cfg_scale=1.0, model_type="flow", schedule="FLOW")
    x = torch.randn(1, 4, 8, 8)
    img_latent = torch.randn(1, 4, 8, 8)
    latent_mask = torch.zeros(1, 4, 8, 8)
    latent_mask[..., :4] = 1  # inpaint the left half

    sample = scheduler.sample_mask(
        x=x,
        img_latent=img_latent,
        latent_mask=latent_mask,
        steps=4,
        order=2,
        skip_type="time_uniform_flow",
        method="multistep",
        flow_shift=3.0,
    )

    torch.testing.assert_close(sample[..., 4:], img_latent[..., 4:])
    assert not torch.allclose(sample[..., :4], img_latent[..., :4])
