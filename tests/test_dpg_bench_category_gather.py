import ast
import multiprocessing
import os
import os.path as osp
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch.distributed as dist

DPG_BENCH = Path(__file__).resolve().parents[1] / "tools" / "metrics" / "dpg_bench" / "compute_dpg_bench.py"
WORLD_SIZE = 2
# Every image scores 1 in the categories of its broad class and 0 in the others.
CATEGORIES = {
    "entity - whole": 1,
    "entity - part": 1,
    "attribute - color": 0,
    "attribute - shape": 0,
    "relation - spatial": 0,
    "relation - non-spatial": 0,
    "global - ": 0,
    "other - count": 0,
}


def _gather_object(items):
    gathered = [None] * WORLD_SIZE
    dist.all_gather_object(gathered, items)
    return [item for rank_items in gathered for item in rank_items]


def _run_main(rank, tmp_dir):
    dist.init_process_group("gloo", init_method=f"file://{tmp_dir}/store", rank=rank, world_size=WORLD_SIZE)

    def compute_one_sample(**_kwargs):
        qid2tuple = {qid: f"{category} (x)" for qid, category in enumerate(CATEGORIES)}
        return 0.25, qid2tuple, dict(enumerate(CATEGORIES.values()))

    # Importing the script needs accelerate, pandas and modelscope, so load only what is tested.
    tree = ast.parse(DPG_BENCH.read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"]
    namespace = {
        "Accelerator": lambda: SimpleNamespace(
            device="cpu",
            num_processes=WORLD_SIZE,
            process_index=rank,
            is_main_process=rank == 0,
            prepare=lambda model: model,
            wait_for_everyone=dist.barrier,
        ),
        "MPLUG": lambda **_kwargs: None,
        "args": SimpleNamespace(
            image_root_path=tmp_dir,
            exp_name="images",
            txt_path=tmp_dir,
            sample_nums=4,
            vqa_model="mplug",
            resolution=64,
        ),
        "compute_dpg_one_sample": compute_one_sample,
        "defaultdict": defaultdict,
        "gather_object": _gather_object,
        "np": np,
        "os": os,
        "osp": osp,
        "prepare_dpg_data": lambda _args: {},
        "time": time,
        "tqdm": lambda iterable: iterable,
    }
    exec(compile(tree, str(DPG_BENCH), "exec"), namespace)
    namespace["main"]()
    dist.destroy_process_group()


def test_category_scores_with_two_processes(tmp_path, monkeypatch):
    (tmp_path / "images").mkdir()
    for index in range(4):
        (tmp_path / "images" / f"{index}.png").touch()

    context = multiprocessing.get_context("spawn")
    processes = []
    for rank in range(WORLD_SIZE):
        # String hashing, and so set iteration order, differs between the processes of a real run.
        monkeypatch.setenv("PYTHONHASHSEED", str(rank + 1))
        processes.append(context.Process(target=_run_main, args=(rank, str(tmp_path))))
        processes[-1].start()
    for process in processes:
        process.join(timeout=120)
        assert process.exitcode == 0

    report = (tmp_path / "images_sample4_dpg_results.txt").read_text()
    for category, score in CATEGORIES.items():
        assert f"\t{category.strip()}: {score * 100.0}\n" in report
    for l1_category, score in {"entity": 100.0, "attribute": 0.0, "relation": 0.0, "global": 0.0, "other": 0.0}.items():
        assert f"\t{l1_category}: {score}\n" in report
