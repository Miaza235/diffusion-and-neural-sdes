"""
One training run as a standalone function, so parameter sweeps can be
run in parallel with joblib.

The notebook's run_experiment cannot be used for this: worker processes
are spawned fresh on macOS and never see the notebook namespace, so
everything here has to come from the modules.
"""

import math
import time
from dataclasses import dataclass

import torch

from diffusion import (set_seed, ForwardSDE, train_score_network,
                       reverse_process, tweedie_denoise,
                       make_two_moons_dataset, make_gaussian_mixture_dataset)
from networks import make_score_network
from metrics import quality_report


@dataclass
class SweepConfig:
    """ mirrors ExperimentConfiguration in the notebook """
    sigma_min: float = 0.01
    sigma_max: float = 10.0
    hidden_dim: int = 50
    depth: int = 3
    learning_rate: float = 1e-3
    epochs: int = 90
    batch_size: int = 128
    ema_decay: float = 0.999
    data_shape: tuple | None = None
    score_model: str = "mlp"
    T: float = 1.0
    eps: float = 1e-5
    num_samples: int = 5000
    num_sampling_steps: int = 1000
    seed: int = 42


def run_config(dataset_kind: str = "two_moons",
               dataset_kwargs: dict | None = None,
               n_threads: int = 1,
               tqdm_on: bool = False,
               **config_kwargs):
    """
    Train one model and return a row for the results table.

    n_threads=1 matters: torch defaults to 4 threads, so parallel workers
    would otherwise oversubscribe the cores and run slower than serial.
    """
    torch.set_num_threads(n_threads)

    config = SweepConfig(**config_kwargs)
    set_seed(config.seed)

    dataset_kwargs = dataset_kwargs or {}
    if dataset_kind == "two_moons":
        dataset = make_two_moons_dataset(config, **dataset_kwargs)
    elif dataset_kind == "gaussian_mixture":
        dataset = make_gaussian_mixture_dataset(config, **dataset_kwargs)
    else:
        raise ValueError(f"unknown dataset_kind: {dataset_kind}")

    real = dataset.tensors[0]
    data_dim = real.shape[1]
    data_shape = tuple(config.data_shape) if config.data_shape else (data_dim,)

    forward_sde = ForwardSDE(T=config.T,
                             sigma_min=config.sigma_min,
                             sigma_max=config.sigma_max)

    score_network = make_score_network(config=config,
                                       forward_sde=forward_sde,
                                       data_shape=data_shape)
    n_params = sum(p.numel() for p in score_network.parameters()
                   if p.requires_grad)

    start = time.perf_counter()
    score_network, ema_network, loss_history = train_score_network(
        score_network=score_network,
        sde=forward_sde,
        data=dataset,
        config=config,
        device="cpu",
        tqdm_on=tqdm_on,
    )
    train_time = time.perf_counter() - start

    trajectory = reverse_process(
        forward_sde=forward_sde,
        score_network=ema_network,
        num_samples=config.num_samples,
        data_dim=data_dim,
        num_steps=config.num_sampling_steps,
        eps=config.eps,
        device="cpu",
    )
    samples = tweedie_denoise(trajectory[-1], forward_sde,
                              ema_network, config.eps)

    report = quality_report(real, samples)

    return {
        "model": config.score_model,
        "hidden_dim": config.hidden_dim,
        "depth": config.depth,
        "epochs": config.epochs,
        "seed": config.seed,
        "params": n_params,
        "score": report["score"],
        "swd": report["swd"],
        "final_loss": loss_history[-1],
        "time_s": train_time,
    }
