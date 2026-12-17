"""
Module for;

1) seed setting
2) SDE classes
3) dataset generation

"""
import math
import random
from copy import deepcopy
from dataclasses import asdict, is_dataclass
import numpy as np
import pandas as pd

# Pytorch
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, Subset

# training progress bar
from tqdm.auto import tqdm

# datasets
from sklearn.mixture import GaussianMixture
from sklearn.datasets import make_moons
from torchvision import datasets, transforms


# seed
def set_seed(seed):
    """
    For reproducibility
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)




### Stochastic Differential Equations
class ForwardSDE:
    """
    Forward Stochastic Differential Equation
    to be solved on the interval [ 0, T ]

    use sigma following [1]
    """
    def __init__(self,T: float, sigma_min: float, sigma_max: float):
        self.T = T
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.log_ratio = math.log(sigma_max / sigma_min)

    def drift(self, x, _t):
        """ drift coefficient, currently ignored """
        return torch.zeros_like(x)

    def noise_scale(self,t):
        """ recurrent value
        in the report it's called sigma
          """
        sigma_t = self.sigma_min * torch.exp(self.log_ratio * t / self.T)
        return sigma_t

    def diffusion(self,_x,t):
        """
        g(t) diffusion coefficient independent of x (eq 5 in paper)
        """
        g_t = self.noise_scale(t) * math.sqrt(
            2.0 * self.log_ratio / self.T
        )
        return g_t

    def conditional_std(self, t):
        r"""
        Std of p(X_t | X_0) = \sqrt{sigma(t)^2 - \sigma_min^2}

        sigma_min is the lower endpoint
        # X_0 = clean
        """
        #std = torch.sqrt(self.noise_scale(t).square() - self.sigma_min**2)
        variance = self.noise_scale(t).square() - self.sigma_min**2
        #std = self.noise_scale(t) ## lecture notes
        #return std
        return variance.clamp_min(0.0).sqrt()




class ReverseSDE:
    """
    Reverse time SDE takes Forward SDE as input and score network
    """
    def __init__(self, forward_sde: ForwardSDE, score_network: nn.Module):
        self.forward_sde = forward_sde
        self.score_network = score_network

    def drift(self,x,t):
        """
        The drift coeff for the reverse SDE
        """
        forward_drift = self.forward_sde.drift(x,t)
        diffusion = self.forward_sde.diffusion(x,t)
        score = self.score_network(x,t)
        f_xt = forward_drift - diffusion.square() * score
        return f_xt

    def diffusion(self,x,t):
        """
        The diffusion coefficient is the same as forwardSDE
        """
        g = self.forward_sde.diffusion(x,t)
        return g


def gaussian_prior(num_samples:int,
                  data_dim: int,
                  sigma_max: float,
                  device = None):
    """
    Gaussian probability distribution mathcal{N}(0, sigma^2_{max})
    mean = 0, variance = sigma_{max}^{2}
    """
    p_prior = torch.randn(num_samples,data_dim,device=device) * sigma_max
    return p_prior



def perturb_data(x0, std):
    """
    Perturbs data samples using Gaussian kernel
    Sample from Gaussian perturbation kernel
    p(x_t, t | x_0) = N(x_0, sigma(t)^2 I )
    """
    noise = torch.randn_like(x0)
    xt = x0 + std * noise
    return xt, noise


def score_matching_loss(score_network: nn.Module, sde , x0, eps: float):
    """
    Denoising score-matching loss for VE-SDE
    Our loss function trains the NN to produce the score
    to predict the noise, they are related by
    predicted_noise = -std * score
    """
    # Expectation over uniform,  eps for stability
    t = eps + (sde.T - eps) * torch.rand(
        x0.shape[0],   # batch size
        1,
        device=x0.device,
        dtype=x0.dtype,)

    # std = tilde{\sigma(t)} - standard dev of
    # Gaussian perturbation kernel
    std = sde.conditional_std(t)

    # Sample z from N(0, I)
    xt, noise = perturb_data(x0, std)

    # approx of marginal score  \grad log p_t (x,t)
    score = score_network(xt, t)

    # return loss_per_sample.mean()
    residual = std * score + noise
    loss = 0.5 * residual.square().sum(dim=-1).mean()
    return loss


def train_score_network(score_network: nn.Module,
                        sde,
                        data,
                        config,
                        device= "cpu",
                        tqdm_on: bool = True):
    """
    Implements the training of the scoring neural network
    """
    score_network = score_network.to(device)

    data_loader = DataLoader(
        data,
        batch_size = config.batch_size,
        shuffle=True,
        drop_last=False,
    )

    optimizer = torch.optim.Adam(
        score_network.parameters(),
        lr = config.learning_rate,
    )

    #----------------
    ## EMA  - not trained! just for sampling
    ema_network = deepcopy(score_network)
    ema_network.requires_grad_(False)
    ema_network.eval()
    #-----------------

    loss_history = []

    # tqdm
    progress_bar = tqdm(range(config.epochs),
                        desc = f"Training {type(score_network).__name__}",
                        disable=not tqdm_on,
                        )

    for epoch in progress_bar:
        score_network.train()
        epoch_loss = 0.0
        num_samples = 0

        for batch in data_loader:
            x0 = batch[0] if isinstance(batch, (tuple, list)) else batch
            x0 = x0.to(device)

            # reset optimizer
            optimizer.zero_grad()

            loss = score_matching_loss(
                score_network=score_network,
                sde=sde,
                x0=x0,
                eps=config.eps,
            )

            loss.backward()
            optimizer.step()

            # EMA
            update_ema(
                ema_network=ema_network,
                score_network=score_network,
                beta=config.ema_decay,)

            epoch_loss  += loss.item() * x0.shape[0]
            num_samples += x0.shape[0]

        mean_epoch_loss = epoch_loss / num_samples
        loss_history.append(mean_epoch_loss)

        progress_bar.set_postfix(loss = f"{mean_epoch_loss:.4f}")

    return score_network,ema_network, loss_history



@torch.no_grad()
def update_ema(ema_network, score_network, beta):
    """
    Exponential Moving Average
    """
    for ema_parameter, parameter in zip(ema_network.parameters(),
                                        score_network.parameters(),):
        ema_parameter.mul_(beta).add_(
            parameter,
            alpha=1.0 - beta,
        )

@torch.no_grad()
def euler_maruyama(sde: ForwardSDE | ReverseSDE, x0, time_grid,
                   snapshot_every: int | None = None):
    """
    Simulate a Stochastic Differential Equation using Euler-Maruyama scheme
    designed for:
      increasing (forward process)
    & decreasing (reverse time sampling)
        ordered time grids

    snapshot_every controls how much of the path is kept in memory:
      None -> only the final state, returned with a leading axis of 1
      k    -> every k-th state (plus the first and the last)

    Returns trajectory  shape = (num_stored_times, batch_size, data_dim)
    """
    # initial state (x0 or xT  depending on forwrd/reverse)
    x = x0.clone()
    store_path = snapshot_every is not None
    trajectory = [x.clone()] if store_path else []  # list

    num_steps = len(time_grid) - 1
    #  for ti , t_plusone in zip(time_grid[:-1], time_grid[1:]):
    for step, (ti, t_plusone) in enumerate(zip(time_grid[:-1], time_grid[1:])):
        dt = t_plusone - ti

        t = torch.full(
            (x.shape[0],1),
            float(ti),
            device=x.device,
            dtype=x.dtype,
        )

        # SDE components
        drift = sde.drift(x,t) # pull drift
        diffusion = sde.diffusion(x,t)   # initially doesn't depend on x

        # Gaussian
        noise = torch.randn_like(x)

        # Euler Mayurama update step

        # X_{t+1} = X_t + f dt + g |dt|^{1/2}  Z_n
         # abs is used so this function works for reverse time also
        x = (
            x
            + drift * dt
            + diffusion * torch.sqrt(torch.abs(dt)) * noise
            )

        # store the state only if we were asked to keep the path
        if store_path and ((step + 1) % snapshot_every == 0
                           or step == num_steps - 1):
            trajectory.append(x.clone())

    if not store_path:
        trajectory = [x]

    # shape :=  ( num_stored_times, batch_size, data_dim )
    return torch.stack(trajectory)



def forward_process(forward_sde: ForwardSDE, x0, num_steps: int,
                    snapshot_every: int | None = None):
    """
    Add Gaussian noise to data until we arrive at Gaussian prior

    Pass snapshot_every to keep intermediate states for the
    data -> noise filmstrip figure.
    """
    time_grid = torch.linspace(
        0.0,   # start from 0
        forward_sde.T,
        num_steps+1,
        device=x0.device,
        dtype=x0.dtype,
    )

    trajectory = euler_maruyama(
        sde=forward_sde,
        x0=x0,
        time_grid=time_grid,
        snapshot_every=snapshot_every,
    )
    return trajectory


def reverse_process(forward_sde: ForwardSDE,
                    score_network: nn.Module,
                    num_samples: int,
                    data_dim: int,
                    num_steps: int,
                    eps: float =1e-5,
                    device="cpu",
                    snapshot_every: int | None = None,):
    """
    Start from Gaussian noise and use the trained score function
    to denoise it into new samples of our original data dist

    By default only the final state is kept (see euler_maruyama); pass
    snapshot_every to keep intermediate states for the denoising filmstrip.
    """
    score_network.eval()  # not training don't update grads

    xT = gaussian_prior(
        num_samples=num_samples,
        data_dim=data_dim,
        sigma_max=forward_sde.sigma_max,
        device=device,
    )

    # Reverse SDE
    reverse_sde = ReverseSDE(
        forward_sde=forward_sde,
        score_network=score_network,
    )

    # NOTE: reverse time grid
    rev_time_grid = torch.linspace(
            forward_sde.T,
            eps,
            num_steps+1,
            device=device,
            dtype=xT.dtype,
        )

    # calculate updated trajectory using Euler-Maryuama
    trajectory = euler_maruyama(
        sde=reverse_sde,
        x0 = xT,   # NOTE backwards
        time_grid=rev_time_grid,
        snapshot_every=snapshot_every,
    )

    return trajectory



@torch.no_grad()
def tweedie_denoise(
    x_eps,
    forward_sde,
    score_network,
    eps,
):
    """
    In [1] they say in Appendix G they apply a denoising step (Tweedie)
    """
    score_network.eval()

    t_eps = torch.full(
        (x_eps.shape[0], 1),
        eps,
        device=x_eps.device,
        dtype=x_eps.dtype,
    )

    std_eps = forward_sde.conditional_std(t_eps)
    score_eps = score_network(x_eps, t_eps)

    return x_eps + std_eps.square() * score_eps








# -----------------
## Save / load
#-------------------

def save_run(path, config, data_shape, score_network, ema_network):
    """
    Save a trained run so it does not have to be retrained.
    """
    torch.save(
        {
            "config": asdict(config) if is_dataclass(config) else dict(config),
            "data_shape": tuple(data_shape),
            "score_state_dict": score_network.state_dict(),
            "ema_state_dict": ema_network.state_dict(),
            "torch_version": str(torch.__version__),
        },
        path,)


def load_run(path, config_cls, device="cpu"):
    """
    Rebuild a run saved by save_run

    config_cls is the ExperimentConfiguration dataclass from the notebook
    Returns (config, forward_sde, score_network, ema_network)
    """
    ## need to import here for loading
    from networks import make_score_network

    checkpoint = torch.load(path, map_location=device)
    config = config_cls(**checkpoint["config"])
    data_shape = tuple(checkpoint["data_shape"])

    forward_sde = ForwardSDE(
        T=config.T,
        sigma_min=config.sigma_min,
        sigma_max=config.sigma_max,
    )

    networks = []
    for key in ("score_state_dict", "ema_state_dict"):
        network = make_score_network(
            config=config,
            forward_sde=forward_sde,
            data_shape=data_shape,
        )
        network.load_state_dict(checkpoint[key])
        networks.append(network.to(device).eval())

    return config, forward_sde, networks[0], networks[1]


@torch.no_grad()
def max_pairwise_distance(dataset, n_probe: int = 2000, seed: int = 0):
    """
    from Ref[2] sigma_max should be roughly the largest
    pairwise distance in the dataset. Estimated on a random subset.
    """
    generator = torch.Generator().manual_seed(seed)
    n = min(n_probe, len(dataset))
    idx = torch.randperm(len(dataset), generator=generator)[:n]

    x = torch.stack([dataset[int(i)][0].flatten() for i in idx])
    return torch.cdist(x, x).max().item()


# ----------------------------------------
## Dataset functions
#------------------------------------
def make_two_moons_dataset(config,
        num_train_samples: int = 10_000,
        noise: float = 0.05, ):
    """
    NOTE: each sample makes one point for make moons
    """
    x, _ = make_moons(n_samples=num_train_samples,
                      noise=noise,
                      random_state=config.seed
                      )
    x = torch.tensor(x,dtype=torch.float32)
    x = (x- x.mean(dim=0)) / x.std(dim=0)
    return TensorDataset(x)


def make_gaussian_mixture_dataset(
        config,
        num_train_samples,
        means,
        covariances,
        weights, ):
    """
    Gaussian mixture model  with known parameters
    """
    torch.manual_seed(config.seed)
    samples = []
    for mu, sig, w in zip(means, covariances, weights):
        n_k = int(round(w * num_train_samples))
        gaussian = torch.distributions.MultivariateNormal(mu, sig)
        samples.append(gaussian.sample((n_k,)))

    x = torch.cat(samples).float()

    return TensorDataset(x)


def gmm_score(x, t, means, covariances, weights, forward_sde):
    """
    Exact score of the perturbed mixture, at a single time t

    A mixture stays a mixture under the VE perturbation
        p_t = sum_k w_k N(mu_k, Sig_k + sigma(t)^2 I)
    so grad log p_t is a responsibility weighted average of the
    component scores. This is the ground truth s_theta is trying to learn.
    """
    variance = forward_sde.conditional_std(
        torch.tensor([[float(t)]])).square().item()
    eye = torch.eye(x.shape[1])

    log_weighted = []
    component_scores = []

    for mu, sig, w in zip(means, covariances, weights):
        cov_t = sig + variance * eye
        gaussian = torch.distributions.MultivariateNormal(mu, cov_t)

        log_weighted.append(math.log(w) + gaussian.log_prob(x))
        component_scores.append(-(x - mu) @ torch.linalg.inv(cov_t))

    # softmax just for normalisation to get p-dist
    gamma = torch.stack(log_weighted, dim=1).softmax(dim=1)
    component_scores = torch.stack(component_scores, dim=1)

    return (gamma.unsqueeze(-1) * component_scores).sum(dim=1)


def recover_gmm(x, n_components: int = 2, seed: int = 0):
    """
    Fit a Gaussian mixture to samples and return its parameters (recovery experiment)
    """
    mixture = GaussianMixture(n_components=n_components, random_state=seed)
    mixture.fit(np.asarray(x))

    order = np.argsort(mixture.means_[:, 0])
    return (mixture.means_[order],
            mixture.covariances_[order],
            mixture.weights_[order])


def compare_gmm(x, true_means, true_covariances, true_weights, seed: int = 42):
    """
    Fit a mixture to x and compare it to the parameters x should have
    """
    means, covariances, weights = recover_gmm(
        x, n_components=len(true_weights), seed=seed)

    rows = []
    for k in range(len(true_weights)):
        true_mu = np.asarray(true_means[k], dtype=float)
        true_sigma = np.asarray(true_covariances[k], dtype=float)

        rows.append({
            "component": k,
            "weight": float(weights[k]),
            "weight_error": float(abs(weights[k] - true_weights[k])),
            "mean_error": float(np.linalg.norm(means[k] - true_mu)),
            "cov_error": float(np.linalg.norm(covariances[k] - true_sigma)),
        })

    return pd.DataFrame(rows).round(4)


def make_mnist_dataset(root: str = "./data", train: bool = True):
    """
    makes MNIST dataset, train=False gives the held out test split
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: 2.0 * x - 1.0),
        transforms.Lambda(lambda x: x.flatten()),
    ])
    return datasets.MNIST(
        root=root,
        train=train,
        download=True,
        transform=transform,
    )



#---------------------------------------------------------------
