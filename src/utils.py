"""Shared utilities: seeds, logging, wandb, GPU picker."""
from __future__ import annotations
import os
import random
import subprocess
from contextlib import contextmanager
from typing import Optional

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_gpu(reserve: int = 1, prefer: Optional[int] = None) -> int:
    """Return CUDA device index. Follows claude.md GPU sharing rule:
    - Reserve `reserve` GPUs idle for other users
    - If total GPUs <= 2, allow using 1 (the README documents this as the exception)
    - Otherwise pick the freest GPU after excluding `reserve` worth from the free list
    """
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"]
    ).decode()
    rows = [r.strip().split(", ") for r in out.strip().splitlines()]
    idx_free = sorted([(int(i), int(f)) for i, f in rows], key=lambda x: -x[1])
    n = len(idx_free)
    if prefer is not None and prefer < n:
        return prefer
    if n <= 2:
        # Single/dual GPU machine: only use 1 (the freest).
        return idx_free[0][0]
    # Skip the top `reserve` free GPUs (leave them for others); pick the next.
    return idx_free[reserve][0]


def setup_wandb(project: str, run_name: str, config: dict, group: Optional[str] = None,
                tags: Optional[list] = None, resume: str = "allow"):
    """Init wandb following claude.md rules. EXEC_TAG -> stable WANDB_RUN_ID per launcher call.
    Multi-stage pipelines must share `id` via the WANDB_RUN_ID env var.
    """
    import wandb
    os.environ.setdefault("WANDB_PROJECT", project)
    run_id = os.environ.get("WANDB_RUN_ID", f"{run_name}_{os.environ.get('EXEC_TAG', 'no_tag')}")
    os.environ["WANDB_RUN_ID"] = run_id
    return wandb.init(project=project, name=run_name, id=run_id, resume=resume,
                      group=group, tags=tags or [], config=config)


@contextmanager
def time_block(name: str):
    import time
    t0 = time.time()
    yield
    print(f"[time] {name}: {time.time()-t0:.2f}s")
