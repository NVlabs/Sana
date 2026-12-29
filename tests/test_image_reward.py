# SPDX-License-Identifier: Apache-2.0
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools/metrics/image_reward/compute_image_reward.py"


@pytest.mark.parametrize("limit, expected", [(1, 1.5), (2, 2.5), (5, 3.5)])
def test_image_reward_scores_only_the_requested_prompts(monkeypatch, tmp_path, limit, expected):
    prompts = {"z": {"prompt": "last"}, "a": {"prompt": "first"}, "b": {"prompt": "second"}}
    path = tmp_path / "prompts.json"
    path.write_text(json.dumps(prompts))
    model = Mock()
    model.score.side_effect = range(1, 7)
    monkeypatch.setitem(sys.modules, "ImageReward", SimpleNamespace(load=lambda name: model))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            f"--json_path={path}",
            f"--img_path={tmp_path}",
            f"--sample_nums={limit}",
            "--sample_per_prompt=2",
        ],
    )

    runpy.run_path(str(SCRIPT), run_name="__main__")

    assert [call.args for call in model.score.call_args_list] == [
        (prompts[key]["prompt"], str(tmp_path / "Sana" / f"{key}_{i}.jpg"))
        for key in ["z", "a", "b"][:limit]
        for i in range(2)
    ]
    result = tmp_path / f"Sana_sample{limit}_image_reward.txt"
    assert float(result.read_text()) == expected


@pytest.mark.parametrize("option", ["--sample_nums", "--sample_per_prompt"])
def test_image_reward_rejects_zero_counts_before_loading_model(monkeypatch, option):
    load = Mock()
    monkeypatch.setitem(sys.modules, "ImageReward", SimpleNamespace(load=load))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), option, "0"])

    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(SCRIPT), run_name="__main__")

    assert error.value.code == 2
    load.assert_not_called()
