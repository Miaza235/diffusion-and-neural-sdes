"""
Trains MNIST models for the report and saves each one.

Restartable: a run whose .pt already exists is skipped, so if this is
interrupted (closing the laptop lid) just start it again.

    caffeinate -is python3 train_mnist_runs.py
"""

import logging
import os
import shutil
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime

import pandas as pd
import torch

from diffusion import (set_seed, ForwardSDE, make_mnist_dataset,
                       train_score_network, reverse_process,
                       tweedie_denoise, save_run)
from networks import make_score_network, parameter_counter


RUN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
EPOCHS = 50
LOG_FILE = os.path.join(RUN_DIR, "train.log")


def setup_logging():
    """Configure logging to both file and stdout"""
    os.makedirs(RUN_DIR, exist_ok=True)

    # Create logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # File handler
    fh = logging.FileHandler(LOG_FILE, mode='a')
    fh.setLevel(logging.INFO)

    # Stream handler (stdout)
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)

    # Formatter
    fmt = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    fh.setFormatter(fmt)
    sh.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(sh)


def check_disk_space(min_gb=2):
    """Verify at least min_gb GB free before starting"""
    stat = shutil.disk_usage(RUN_DIR)
    free_gb = stat.free / (1024**3)
    if free_gb < min_gb:
        raise RuntimeError(
            f"Insufficient disk space: {free_gb:.1f} GB free, need ≥{min_gb} GB"
        )
    logging.info(f"Disk space: {free_gb:.1f} GB free ✓")


def validate_samples(samples, name):
    """Check that generated samples are valid (no NaNs, right shape)"""
    if samples.isnan().any():
        raise RuntimeError(f"{name}: Generated samples contain NaN!")
    if samples.isinf().any():
        raise RuntimeError(f"{name}: Generated samples contain Inf!")
    logging.info(f"{name}: Samples valid (shape {samples.shape}) ✓")


@dataclass
class ExperimentConfiguration:
    """ mirrors the dataclass in the notebook """
    sigma_min: float = 0.01
    sigma_max: float = 30.0
    hidden_dim: int = 16
    depth: int = 3
    learning_rate: float = 1e-3
    epochs: int = EPOCHS
    batch_size: int = 128
    ema_decay: float = 0.999
    data_shape: tuple | None = (1, 28, 28)
    score_model: str = "unet"
    T: float = 1.0
    eps: float = 1e-5
    num_samples: int = 2000
    num_sampling_steps: int = 1000
    seed: int = 42


def run_one(name, config, dataset, device, tqdm_on: bool = True):
    """ train, sample, save; return metadata dict """
    path = os.path.join(RUN_DIR, f"{name}.pt")
    if os.path.exists(path):
        logging.info(f"[skip] {name}: already exists")
        return None

    start_wall = datetime.now()
    logging.info(f"[start] {name} at {start_wall.strftime('%H:%M:%S')}")
    set_seed(config.seed)

    data_dim = dataset[0][0].numel()
    data_shape = tuple(config.data_shape) if config.data_shape else (data_dim,)

    forward_sde = ForwardSDE(T=config.T,
                             sigma_min=config.sigma_min,
                             sigma_max=config.sigma_max)

    score_network = make_score_network(config=config,
                                       forward_sde=forward_sde,
                                       data_shape=data_shape)
    n_params = parameter_counter(score_network)

    start_train = time.perf_counter()
    score_network, ema_network, loss_history = train_score_network(
        score_network=score_network,
        sde=forward_sde,
        data=dataset,
        config=config,
        device=device,
        tqdm_on=tqdm_on,
    )
    train_time = time.perf_counter() - start_train

    trajectory = reverse_process(
        forward_sde=forward_sde,
        score_network=ema_network,
        num_samples=config.num_samples,
        data_dim=data_dim,
        num_steps=config.num_sampling_steps,
        eps=config.eps,
        device=device,
    )
    samples = tweedie_denoise(trajectory[-1], forward_sde,
                              ema_network, config.eps)

    validate_samples(samples, name)

    save_run(path, config, data_shape, score_network, ema_network)
    torch.save({"samples": samples.cpu(),
                "loss_history": loss_history,
                "train_time": train_time},
               os.path.join(RUN_DIR, f"{name}_samples.pt"))

    end_wall = datetime.now()
    logging.info(f"[done] {name}: {train_time/60:.1f} min, "
                 f"loss {loss_history[0]:.1f} → {loss_history[-1]:.1f}, "
                 f"finished at {end_wall.strftime('%H:%M:%S')}")

    return {
        "name": name,
        "model": config.score_model,
        "hidden_dim": config.hidden_dim,
        "base_channels": config.hidden_dim if config.score_model == "unet" else None,
        "batch_size": config.batch_size,
        "sigma_max": config.sigma_max,
        "epochs": config.epochs,
        "params": n_params,
        "train_time_s": train_time,
        "train_time_min": train_time / 60,
    }


def main():
    setup_logging()
    logging.info("="*60)
    logging.info(f"Starting MNIST training runs at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logging.info("="*60)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    logging.info(f"device: {device}, epochs: {EPOCHS}")

    # Check disk space before starting
    try:
        check_disk_space(min_gb=2)
    except RuntimeError as e:
        logging.error(str(e))
        raise

    # Validate dataset loads
    logging.info("Loading MNIST dataset...")
    try:
        dataset = make_mnist_dataset(
            root=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
        logging.info(f"✓ MNIST loaded: {len(dataset)} samples")
    except Exception as e:
        logging.error(f"Failed to load MNIST: {e}")
        raise

    base = ExperimentConfiguration(epochs=EPOCHS)

    runs = [
        # Original three (baseline + architecture + sigma_max ablation)
        ("unet_s30", base),
        ("mlp_s30", replace(base, score_model="mlp", data_shape=None,
                            hidden_dim=600, depth=4)),
        ("unet_s10", replace(base, sigma_max=10.0)),

        # Capacity test: bigger U-Net (c=32 has ~4x params of c=16)
        ("unet_s30_c32", replace(base, hidden_dim=32)),

        # Batch size sweep on the baseline U-Net (c=16, s=30)
        ("unet_s30_bs32", replace(base, batch_size=32)),
        ("unet_s30_bs64", replace(base, batch_size=64)),
        ("unet_s30_bs256", replace(base, batch_size=256)),
    ]

    logging.info(f"Launching {len(runs)} runs\n")

    results = []
    failed = []
    for name, config in runs:
        try:
            result = run_one(name, config, dataset, device)
            if result is not None:
                results.append(result)
        except Exception as e:
            logging.error(f"❌ FAILED: {name} ({config.score_model})")
            logging.error(f"   Error: {type(e).__name__}: {e}\n")
            failed.append((name, config.score_model, str(e)))
            continue

    logging.info("="*60)
    logging.info(f"Finished at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logging.info("="*60)

    if results:
        df = pd.DataFrame(results)
        summary_path = os.path.join(RUN_DIR, "summary.csv")
        df.to_csv(summary_path, index=False)
        logging.info(f"Summary saved to {summary_path}")
        logging.info("\n" + df.to_string(index=False))

    if failed:
        logging.warning(f"\n⚠️  {len(failed)} run(s) failed:")
        for name, model, _ in failed:
            logging.warning(f"   - {name} ({model})")

    logging.info(f"\nResult: {len(results)} completed, {len(failed)} failed")
    logging.info(f"Log saved to {LOG_FILE}")


if __name__ == "__main__":
    main()
