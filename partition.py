"""
partition.py — IID and class-shard Non-IID data partition for FedAvg.

Non-IID strategy (stride-based, different from sliding-window):
  • classes_per_client=2 (extreme Non-IID): stride = 5
      client i holds classes { i%10, (i+5)%10 }
      → diametrically opposite classes (0↔5, 1↔6, …)
  • classes_per_client=5 (mild Non-IID): stride = 3
      client i holds classes { (i + j·3)%10  for j=0..4 }
      → widely spread, non-consecutive classes

With either stride, every class appears in exactly
  (num_clients × classes_per_client) / num_classes  clients,
so all clients receive an identical number of training samples.
"""

import numpy as np
from collections import defaultdict


def partition_iid(dataset, num_clients: int = 10, seed: int = 0) -> list:
    """Random equal split — every client sees all 10 classes."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(dataset)).tolist()
    size = len(dataset) // num_clients
    return [idx[i * size:(i + 1) * size] for i in range(num_clients)]


def partition_noniid(dataset, num_clients: int = 10,
                     classes_per_client: int = 2, seed: int = 0) -> list:
    """
    Balanced stride-based Non-IID partition.

    Args:
        dataset:             CIFAR-10 training split (has .targets attribute)
        num_clients:         number of federated clients
        classes_per_client:  2 → extreme Non-IID | 5 → mild Non-IID
        seed:                RNG seed for reproducibility

    Returns:
        List of per-client index lists; all lists have equal length.
    """
    assert classes_per_client in (2, 5), "classes_per_client must be 2 (extreme) or 5 (mild)."
    num_classes = 10
    rng = np.random.default_rng(seed)

    # Collect per-class indices and shuffle within each class
    labels = np.array(dataset.targets)
    class_idx: dict = defaultdict(list)
    for i, lbl in enumerate(labels):
        class_idx[int(lbl)].append(i)
    for c in range(num_classes):
        arr = np.array(class_idx[c])
        rng.shuffle(arr)
        class_idx[c] = arr.tolist()

    # Stride choice: 5 (antipodal) for extreme, 3 (spread) for mild
    stride = 5 if classes_per_client == 2 else 3

    # client → list of assigned class ids
    client_classes: dict = {
        i: [(i + j * stride) % num_classes for j in range(classes_per_client)]
        for i in range(num_clients)
    }

    # Invert: class → list of clients that hold it
    class_to_clients: dict = defaultdict(list)
    for cid, classes in client_classes.items():
        for c in classes:
            class_to_clients[c].append(cid)

    # Distribute each class's data equally among its holder clients
    client_indices: list = [[] for _ in range(num_clients)]
    for c in range(num_classes):
        holders = class_to_clients[c]
        data = class_idx[c]
        chunk = len(data) // len(holders)
        for j, cid in enumerate(holders):
            client_indices[cid].extend(data[j * chunk:(j + 1) * chunk])

    return client_indices


def describe_partition(client_indices: list, dataset) -> None:
    """Print per-client sample counts and class membership."""
    labels = np.array(dataset.targets)
    sizes = [len(idx) for idx in client_indices]
    print(f"  clients={len(sizes)}  "
          f"min={min(sizes)}  max={max(sizes)}  mean={np.mean(sizes):.0f}")
    for i, idx in enumerate(client_indices):
        classes = sorted(set(labels[idx].tolist()))
        print(f"    client {i:2d}: {len(idx):5d} samples  classes={classes}")
