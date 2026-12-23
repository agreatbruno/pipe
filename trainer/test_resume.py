#!/usr/bin/env python3
"""Verifica que checkpoint/restore reproduz exatamente o próximo update CPU."""
from __future__ import annotations
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train import PipeNet, atomic_checkpoint  # noqa: E402


def one_step(model, optimizer, indices, sides, targets, order, offset, batch_size):
    batch_ids = order[offset:offset + batch_size]
    optimizer.zero_grad(set_to_none=True)
    prediction = model(indices[batch_ids], sides[batch_ids])
    loss = F.smooth_l1_loss(prediction, targets[batch_ids], beta=100.0)
    loss.backward()
    optimizer.step()
    return offset + len(batch_ids)


def main() -> int:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    random.seed(3107)
    np.random.seed(3107)
    torch.manual_seed(3107)
    generator = torch.Generator(device="cpu").manual_seed(3107)

    # Dados determinísticos de teste; não são exemplos de treino de xadrez.
    indices = torch.full((8, 2, 32), -1, dtype=torch.int64)
    for row in range(8):
        indices[row, 0, :4] = torch.tensor([5, 73 + row, 410, 700])
        indices[row, 1, :4] = torch.tensor([389, 457 + row, 26, 650])
    sides = torch.tensor([0, 1, 0, 1, 1, 0, 1, 0], dtype=torch.int64)
    targets = torch.linspace(-250, 250, 8, dtype=torch.float64)

    model_a = PipeNet()
    optim_a = torch.optim.AdamW(model_a.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler_a = torch.optim.lr_scheduler.CosineAnnealingLR(optim_a, T_max=2, eta_min=0.0001)
    order = torch.randperm(len(indices), generator=generator)
    offset = one_step(model_a, optim_a, indices, sides, targets, order, 0, 4)
    checkpoint = {
        "model": model_a.state_dict(), "optimizer": optim_a.state_dict(),
        "scheduler": scheduler_a.state_dict(),
        "epoch": 0, "order": order, "offset": offset, "global_step": 1,
        "running_loss": 123.0, "running_samples": 4,
        "generator_state": generator.get_state(), "torch_rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(), "numpy_rng_state": np.random.get_state(),
        "dataset_hash": "synthetic-test-only", "config_hash": "synthetic-test-only",
    }

    with tempfile.TemporaryDirectory(prefix="pipe-resume-test-") as tmp:
        checkpoint_path = Path(tmp) / "resume.pt"
        atomic_checkpoint(checkpoint_path, checkpoint)
        # Continua sem interrupção.
        offset_a = one_step(model_a, optim_a, indices, sides, targets, order, offset, 4)
        scheduler_a.step()
        expected = {name: value.detach().clone() for name, value in model_a.state_dict().items()}

        # Recria processo/estado e continua a partir do checkpoint.
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model_b = PipeNet()
        optim_b = torch.optim.AdamW(model_b.parameters(), lr=0.001, weight_decay=1e-5)
        scheduler_b = torch.optim.lr_scheduler.CosineAnnealingLR(optim_b, T_max=2, eta_min=0.0001)
        model_b.load_state_dict(state["model"])
        optim_b.load_state_dict(state["optimizer"])
        scheduler_b.load_state_dict(state["scheduler"])
        generator_b = torch.Generator(device="cpu")
        generator_b.set_state(state["generator_state"])
        torch.set_rng_state(state["torch_rng_state"])
        random.setstate(state["python_rng_state"])
        np.random.set_state(state["numpy_rng_state"])
        offset_b = one_step(model_b, optim_b, indices, sides, targets,
                            state["order"], state["offset"], 4)
        scheduler_b.step()
        for name, tensor in model_b.state_dict().items():
            if not torch.equal(tensor, expected[name]):
                raise AssertionError(f"retomada divergiu no parâmetro {name}")
        if offset_a != offset_b:
            raise AssertionError("offset de retomada divergente")
        if scheduler_a.state_dict() != scheduler_b.state_dict():
            raise AssertionError("estado do scheduler divergiu após retomada")
        if optim_a.param_groups[0]["lr"] != optim_b.param_groups[0]["lr"]:
            raise AssertionError("learning rate divergiu após retomada")

    print("test_resume=PASS: update, optimizer, scheduler e learning rate idênticos após checkpoint")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
