"""
Module for measuring how good the generated samples are

1) sliced Wasserstein distance, with a floor and a ceiling so the number means something
2) precision / recall by nearest neighbour
3) classifier based measures for MNIST
"""

import math

import torch
import torch.nn.functional as F


# -----------------
## Sliced Wasserstein
#-------------------

def _subsample(x, n, generator):
    """ seeded random subsample, not the first n """
    if len(x) <= n:
        return x
    idx = torch.randperm(len(x), generator=generator)[:n]
    return x[idx]


@torch.no_grad()
def compute_swd(real, generated, n_projections: int = 1024, seed: int = 0):
    """
    Sliced Wasserstein-1 distance between real and generated data
    Projections and the subsampling are both drawn from `seed`
    """
    real = real.detach().flatten(start_dim=1).float().cpu()
    generated = generated.detach().flatten(start_dim=1).float().cpu()

    assert real.shape[1] == generated.shape[1], (
        f"dim mismatch: real {real.shape[1]} vs generated {generated.shape[1]}")

    generator = torch.Generator().manual_seed(seed)

    n = min(len(real), len(generated))
    real = _subsample(real, n, generator)
    generated = _subsample(generated, n, generator)

    directions = F.normalize(
        torch.randn(n_projections, real.shape[1], generator=generator), dim=1
    )

    real_1d = (real @ directions.T).sort(dim=0).values
    gen_1d = (generated @ directions.T).sort(dim=0).values
    return (real_1d - gen_1d).abs().mean().item()


@torch.no_grad()
def swd_floor(real, n: int, n_projections: int = 1024, n_repeats: int = 3,
              seed: int = 0):
    """
    What a perfect generator scores: SWD between two disjoint halves of the
    real data. This is finite sample noise and nothing else.
    """
    real = real.detach().flatten(start_dim=1).float().cpu()
    assert len(real) >= 2 * n, (
        f"need {2*n} real samples to form two disjoint halves of {n}, "
        f"only have {len(real)}")

    values = []
    for repeat in range(n_repeats):
        generator = torch.Generator().manual_seed(seed + repeat)
        idx = torch.randperm(len(real), generator=generator)
        first, second = real[idx[:n]], real[idx[n:2 * n]]
        values.append(compute_swd(first, second, n_projections, seed))

    return sum(values) / len(values)


@torch.no_grad()
def swd_ceiling(real, n: int, n_projections: int = 1024, n_repeats: int = 3,
                seed: int = 0):
    """
    What a generator that learns the mean and covariance but no shape scores:
    SWD between the real data and a single fitted Gaussian.
    """
    real = real.detach().flatten(start_dim=1).float().cpu()

    mean = real.mean(dim=0)
    # covariance, with a small ridge so the Cholesky never fails
    centred = real - mean
    covariance = centred.T @ centred / (len(real) - 1)
    covariance += 1e-6 * torch.eye(covariance.shape[0])
    # pylint: disable-next=not-callable  # false positive on torch.linalg
    chol = torch.linalg.cholesky(covariance)

    values = []
    for repeat in range(n_repeats):
        generator = torch.Generator().manual_seed(seed + repeat)
        z = torch.randn(n, real.shape[1], generator=generator)
        fake = mean + z @ chol.T
        values.append(compute_swd(real, fake, n_projections, seed))

    return sum(values) / len(values)


# -----------------
## Precision / recall
#-------------------

@torch.no_grad()
def _nn_distance(query, reference, exclude_self: bool = False,
                 block: int = 1024):
    """
    Distance from each row of query to its nearest row of reference.
    exclude_self drops the zero distance when query is reference.
    """
    out = []
    for start in range(0, len(query), block):
        chunk = query[start:start + block]
        distances = torch.cdist(chunk, reference)
        if exclude_self:
            for i in range(len(chunk)):
                distances[i, start + i] = float("inf")
        out.append(distances.min(dim=1).values)
    return torch.cat(out)


@torch.no_grad()
def novelty(real, generated, seed: int = 0):
    """
    Are we generating or memorising?

    Compares the distance from each generated sample to its nearest training
    point against the training set's own nearest neighbour distances. If the
    two are comparable we are generating; much smaller means copying.
    """
    real = real.detach().flatten(start_dim=1).float().cpu()
    generated = generated.detach().flatten(start_dim=1).float().cpu()

    generator = torch.Generator().manual_seed(seed)
    n = min(len(real), len(generated))
    real = _subsample(real, n, generator)
    generated = _subsample(generated, n, generator)

    to_train = _nn_distance(generated, real)
    within_train = _nn_distance(real, real, exclude_self=True)

    return {
        "nn_generated_to_train": to_train.median().item(),
        "nn_train_to_train": within_train.median().item(),
        "novelty_ratio": (to_train.median() / within_train.median()).item(),
    }


# -----------------
## Classifier based, for MNIST
#-------------------

@torch.no_grad()
def classifier_statistics(classifier, samples, device="cpu", batch: int = 512):
    """
    Mode coverage and fidelity for image samples

    entropy    of the predicted class histogram, in nats. log(10) = 2.303 is
               perfect coverage of the ten digits, 0 is total collapse
    confidence mean max softmax, a proxy for how digit-like the samples are

    Both are only meaningful against the same numbers computed on real data.
    """
    classifier = classifier.to(device)
    classifier.eval()

    probabilities = []
    for start in range(0, len(samples), batch):
        chunk = samples[start:start + batch].to(device).float()
        probabilities.append(classifier(chunk).softmax(dim=1).cpu())
    probabilities = torch.cat(probabilities)

    predicted = probabilities.argmax(dim=1)
    counts = torch.bincount(predicted, minlength=10).float()
    histogram = counts / counts.sum()

    nonzero = histogram[histogram > 0]
    entropy = -(nonzero * nonzero.log()).sum().item()

    return {
        "class_entropy": entropy,
        "max_entropy": math.log(10),
        "mean_confidence": probabilities.max(dim=1).values.mean().item(),
        "class_histogram": histogram.tolist(),
        "n_classes_used": int((counts > 0).sum().item()),
    }


# -----------------
## The one function the experiments call
#-------------------

@torch.no_grad()
def quality_report(real, generated, n_projections: int = 1024, seed: int = 0,
                   classifier=None, device="cpu"):
    """
    Gens results table

    The headline is `score`:
        0  indistinguishable from real data at this sample size
        1  no better than a single Gaussian with the right mean and covariance
       >1  worse than that

    score is dimensionless, so a two-moons number and an MNIST number can sit
    in the same table. Raw swd and both anchors are returned alongside it.

    Pass a trained DigitClassifier to add the MNIST measures.
    """
    real = real.detach().flatten(start_dim=1).float().cpu()
    generated = generated.detach().flatten(start_dim=1).float().cpu()

    n = min(len(real) // 2, len(generated))

    swd = compute_swd(real, generated, n_projections, seed)
    floor = swd_floor(real, n, n_projections, seed=seed)
    ceiling = swd_ceiling(real, n, n_projections, seed=seed)

    report = {
        "swd": swd,
        "swd_floor": floor,
        "swd_ceiling": ceiling,
        "score": (swd - floor) / (ceiling - floor),
        "n": n,
    }

    if classifier is not None:
        report.update(classifier_statistics(classifier, generated, device))

    return report
