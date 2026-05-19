import copy
import torch
from dataclasses import dataclass


DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class FedConfig:
    """All hyperparameters for one FedAvg run."""
    num_clients: int = 10
    num_rounds: int = 30
    local_epochs: int = 5
    batch_size: int = 64
    lr: float = 0.1
    lr_min: float = 1e-3       # cosine annealing lower bound
    momentum: float = 0.9
    weight_decay: float = 5e-4
    participation_rate: float = 1.0
    seed: int = 0
    data_dir: str = "./data"
    device: str = DEVICE

    def replace(self, **kwargs) -> "FedConfig":
        """Return a shallow copy with specified fields overridden."""
        cfg = copy.copy(self)
        for k, v in kwargs.items():
            setattr(cfg, k, v)
        return cfg
