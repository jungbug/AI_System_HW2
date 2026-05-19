"""
fedavg.py — FedAvg training loop.

Key design choices (differ from a step-decay implementation):
  • Learning rate follows cosine annealing: lr_max → lr_min over num_rounds.
  • Local optimizer uses Nesterov momentum (weight_decay=5e-4).
  • Aggregation is weighted by each client's dataset size (standard FedAvg).
  • A fresh global model is created inside run_experiment(), so calling
    the function multiple times is fully independent.
"""

import copy
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from config import FedConfig
from model import CIFARResNet18


# ── Learning-rate schedule ─────────────────────────────────────────────────

def _cosine_lr(rnd: int, cfg: FedConfig) -> float:
    """Cosine annealing: cfg.lr at rnd=0, cfg.lr_min at rnd=num_rounds-1."""
    t = rnd / max(cfg.num_rounds - 1, 1)
    return cfg.lr_min + 0.5 * (cfg.lr - cfg.lr_min) * (1.0 + np.cos(np.pi * t))


# ── Local training ─────────────────────────────────────────────────────────

def _local_update(model: nn.Module, subset: Subset,
                  lr: float, cfg: FedConfig) -> dict:
    num_workers = 2 if cfg.device != "cpu" else 0
    loader = DataLoader(
        subset, batch_size=cfg.batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=(cfg.device != "cpu"),
    )
    model.train()
    optimizer = optim.SGD(
        model.parameters(), lr=lr,
        momentum=cfg.momentum, weight_decay=cfg.weight_decay,
        nesterov=True,
    )
    criterion = nn.CrossEntropyLoss()
    for _ in range(cfg.local_epochs):
        for x, y in loader:
            x, y = x.to(cfg.device), y.to(cfg.device)
            optimizer.zero_grad()
            criterion(model(x), y).backward()
            optimizer.step()
    return model.state_dict()


# ── Aggregation ────────────────────────────────────────────────────────────

def _fedavg_aggregate(global_model: nn.Module,
                      client_states: list, client_sizes: list) -> nn.Module:
    """Weighted-average FedAvg aggregation."""
    total = sum(client_sizes)
    agg: dict = {}
    for key in client_states[0]:
        agg[key] = torch.zeros_like(client_states[0][key], dtype=torch.float32)
        for state, n in zip(client_states, client_sizes):
            agg[key] += state[key].float() * (n / total)
    global_model.load_state_dict(agg)
    return global_model


# ── Evaluation ─────────────────────────────────────────────────────────────

def _test_accuracy(model: nn.Module, loader: DataLoader, device: str) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += model(x).argmax(1).eq(y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total


# ── Main loop ──────────────────────────────────────────────────────────────

def run_experiment(
    cfg: FedConfig,
    train_dataset,
    test_dataset,
    client_indices: list,
    label: str = "",
) -> list:
    """
    Run one complete FedAvg experiment from scratch.

    Args:
        cfg:             Hyperparameter configuration.
        train_dataset:   Full CIFAR-10 training set.
        test_dataset:    Full CIFAR-10 test set.
        client_indices:  Per-client index lists (from partition.py).
        label:           Name printed in log output.

    Returns:
        List of per-round test accuracy floats (length == cfg.num_rounds).
    """
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    num_clients = len(client_indices)
    k = max(1, round(num_clients * cfg.participation_rate))
    client_subsets = [Subset(train_dataset, idx) for idx in client_indices]
    num_workers = 2 if cfg.device != "cpu" else 0
    test_loader = DataLoader(
        test_dataset, batch_size=256, shuffle=False,
        num_workers=num_workers, pin_memory=(cfg.device != "cpu"),
    )

    global_model = CIFARResNet18().to(cfg.device)
    history: list = []

    tag = f" [{label}]" if label else ""
    bar = "─" * 60
    print(f"\n{bar}")
    print(f"FedAvg{tag}")
    print(f"  rounds={cfg.num_rounds}  E={cfg.local_epochs}  B={cfg.batch_size}"
          f"  lr={cfg.lr}→{cfg.lr_min}(cosine)"
          f"  participation={cfg.participation_rate:.0%}"
          f"  device={cfg.device}")
    print(bar)

    for rnd in range(cfg.num_rounds):
        lr = _cosine_lr(rnd, cfg)
        selected = random.sample(range(num_clients), k)

        states, sizes = [], []
        for cid in selected:
            local_model = copy.deepcopy(global_model)
            w = _local_update(local_model, client_subsets[cid], lr, cfg)
            states.append(w)
            sizes.append(len(client_indices[cid]))

        global_model = _fedavg_aggregate(global_model, states, sizes)
        acc = _test_accuracy(global_model, test_loader, cfg.device)
        history.append(acc)

        print(f"  round {rnd + 1:2d}/{cfg.num_rounds}"
              f" | lr={lr:.5f} | k={k}/{num_clients} | acc={acc:.2f}%",
              flush=True)

    return history
