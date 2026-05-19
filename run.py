"""
run.py — Execute all three homework problems and save plots + JSON results.

Usage:
    cd User2
    python run.py

Output files:
    results/problem1.json            — P1 accuracy data
    results/problem2.json            — P2 accuracy data
    results/problem3a_epochs.json    — P3a accuracy data
    results/problem3b_batch.json     — P3b accuracy data
    plots/problem1_iid_vs_noniid.png
    plots/problem2_participation.png
    plots/problem3a_local_epochs.png
    plots/problem3b_batch_size.png
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torchvision
import torchvision.transforms as T

from config import FedConfig, DEVICE
from partition import partition_iid, partition_noniid
from fedavg import run_experiment

# ── Directories ────────────────────────────────────────────────────────────
os.makedirs("results", exist_ok=True)
os.makedirs("plots",   exist_ok=True)


# ── CIFAR-10 loader ────────────────────────────────────────────────────────

def load_cifar10(data_dir: str = "./data"):
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2023, 0.1994, 0.2010)
    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    train = torchvision.datasets.CIFAR10(data_dir, train=True,  download=True, transform=train_tf)
    test  = torchvision.datasets.CIFAR10(data_dir, train=False, download=True, transform=test_tf)
    return train, test


# ── Base config & data ─────────────────────────────────────────────────────
print(f"Device: {DEVICE}\n")

# Use neighbouring User1/data if local ./data not yet downloaded
_local_data = "./data"
_fallback    = "../User1/data"
_data_dir    = _local_data if os.path.isdir(os.path.join(_local_data, "cifar-10-batches-py")) \
               else _fallback
BASE = FedConfig(data_dir=_data_dir)

print("Loading CIFAR-10 …")
train_ds, test_ds = load_cifar10(BASE.data_dir)

print("Partitioning data …")
idx_iid     = partition_iid(train_ds,    num_clients=BASE.num_clients, seed=BASE.seed)
idx_mild    = partition_noniid(train_ds, num_clients=BASE.num_clients,
                               classes_per_client=5, seed=BASE.seed)
idx_extreme = partition_noniid(train_ds, num_clients=BASE.num_clients,
                               classes_per_client=2, seed=BASE.seed)

for name, idx in [("IID", idx_iid), ("Mild", idx_mild), ("Extreme", idx_extreme)]:
    sizes = [len(i) for i in idx]
    print(f"  {name:>8}: min={min(sizes)}  max={max(sizes)}  mean={np.mean(sizes):.0f}")

ROUNDS = list(range(1, BASE.num_rounds + 1))


# ── Helpers ────────────────────────────────────────────────────────────────

def save_json(data: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  JSON  → {path}")


COLORS  = ["steelblue", "seagreen", "tomato", "mediumpurple", "darkorange"]
MARKERS = ["o", "s", "^", "D", "v"]


def plot_curves(curves: dict, title: str, path: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    for (lbl, accs), color, marker in zip(curves.items(), COLORS, MARKERS):
        ax.plot(ROUNDS, accs, "-", color=color, linewidth=1.8,
                marker=marker, markersize=4, markevery=3, label=lbl)
        ax.annotate(f"{accs[-1]:.1f}%",
                    xy=(ROUNDS[-1], accs[-1]),
                    xytext=(4, 0), textcoords="offset points",
                    fontsize=9, color=color, va="center")
    ax.set_xlabel("Communication Round", fontsize=12)
    ax.set_ylabel("Test Accuracy (%)", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Plot  → {path}")


def print_summary(curves: dict) -> None:
    print("  Final accuracy (round 30):")
    for lbl, hist in curves.items():
        print(f"    {lbl:<40} {hist[-1]:.2f}%")


# ── Problem 1: IID vs Non-IID ──────────────────────────────────────────────
print("\n" + "═" * 58)
print("Problem 1  –  IID vs Non-IID")
print("═" * 58)

p1 = {
    "IID":
        run_experiment(BASE, train_ds, test_ds, idx_iid,
                       label="IID"),
    "Non-IID Mild (5 classes)":
        run_experiment(BASE, train_ds, test_ds, idx_mild,
                       label="Non-IID Mild"),
    "Non-IID Extreme (2 classes)":
        run_experiment(BASE, train_ds, test_ds, idx_extreme,
                       label="Non-IID Extreme"),
}

save_json(p1, "results/problem1.json")
plot_curves(
    p1,
    "Problem 1 – FedAvg: IID vs Non-IID  (CIFAR-10 / ResNet-18)",
    "plots/problem1_iid_vs_noniid.png",
)
print_summary(p1)


# ── Problem 2: Client Participation Rate ───────────────────────────────────
print("\n" + "═" * 58)
print("Problem 2  –  Client Participation Rate  (Non-IID Extreme)")
print("═" * 58)

p2 = {
    "100%  (10 clients)":
        p1["Non-IID Extreme (2 classes)"],          # reuse P1(c)
    "50%   (5 clients)":
        run_experiment(BASE.replace(participation_rate=0.5),
                       train_ds, test_ds, idx_extreme,
                       label="50% participation"),
    "30%   (3 clients)":
        run_experiment(BASE.replace(participation_rate=0.3),
                       train_ds, test_ds, idx_extreme,
                       label="30% participation"),
}

save_json(p2, "results/problem2.json")
plot_curves(
    p2,
    "Problem 2 – FedAvg: Client Participation Rate  (Non-IID Extreme)",
    "plots/problem2_participation.png",
)
print_summary(p2)


# ── Problem 3a: Local Epochs ───────────────────────────────────────────────
print("\n" + "═" * 58)
print("Problem 3a  –  Local Epochs  (Non-IID Extreme, BS=64)")
print("═" * 58)

epoch_values = [1, 5, 10, 20]
p3a: dict = {}
for E in epoch_values:
    key = f"E={E}" + (" (baseline)" if E == BASE.local_epochs else "")
    p3a[key] = (
        p1["Non-IID Extreme (2 classes)"]
        if E == BASE.local_epochs
        else run_experiment(BASE.replace(local_epochs=E),
                            train_ds, test_ds, idx_extreme, label=f"E={E}")
    )

save_json(p3a, "results/problem3a_epochs.json")
plot_curves(
    p3a,
    "Problem 3a – FedAvg: Effect of Local Epochs  (Non-IID Extreme, BS=64)",
    "plots/problem3a_local_epochs.png",
)
print_summary(p3a)


# ── Problem 3b: Batch Size ─────────────────────────────────────────────────
print("\n" + "═" * 58)
print("Problem 3b  –  Batch Size  (Non-IID Extreme, E=5)")
print("═" * 58)

batch_values = [32, 64, 128]
p3b: dict = {}
for B in batch_values:
    key = f"BS={B}" + (" (baseline)" if B == BASE.batch_size else "")
    p3b[key] = (
        p1["Non-IID Extreme (2 classes)"]
        if B == BASE.batch_size
        else run_experiment(BASE.replace(batch_size=B),
                            train_ds, test_ds, idx_extreme, label=f"BS={B}")
    )

save_json(p3b, "results/problem3b_batch.json")
plot_curves(
    p3b,
    "Problem 3b – FedAvg: Effect of Batch Size  (Non-IID Extreme, E=5)",
    "plots/problem3b_batch_size.png",
)
print_summary(p3b)


# ── Done ───────────────────────────────────────────────────────────────────
print("\n" + "═" * 58)
print("All experiments complete.")
print("  results/  →  JSON accuracy data (per-round)")
print("  plots/    →  PNG convergence curves")
print("═" * 58)
