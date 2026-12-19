import pytest
import torch

from diffusion.scheduler.flow_euler_sampler import LTXFlowEuler


@pytest.mark.parametrize("cfg_scale", [1.0, 3.0])
def test_repeated_sampling_keeps_conditioned_frames(cfg_scale):
    def velocity(latents, timesteps, prompt_embeds, data_info):
        assert "condition_frame_info" not in data_info
        assert data_info["fps"] == 24
        return torch.ones_like(latents)

    condition = torch.ones(1, 1, 1, 1)
    model_kwargs = {"data_info": {"condition_frame_info": {0: 0.0}, "fps": 24}}
    sampler = LTXFlowEuler(velocity, condition, condition, cfg_scale, model_kwargs=model_kwargs)
    latents = torch.zeros(1, 2, 3, 2, 2)

    first = sampler.sample(latents.clone(), steps=3)
    second = sampler.sample(latents.clone(), steps=3)

    torch.testing.assert_close(first[:, :, 0], latents[:, :, 0])
    assert torch.count_nonzero(first[:, :, 1:]) > 0
    torch.testing.assert_close(second, first)
    assert model_kwargs["data_info"]["condition_frame_info"] == {0: 0.0}
