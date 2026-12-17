# Score-based diffusion with SDEs

We implement score-based generative modelling using stochastic differential equations, following
Song et al., [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456) (ICLR 2021).
We use the variance-exploding SDE, train a score network with denoising score matching, and generate new samples
by solving the reverse-time SDE with Euler-Maruyama followed by a Tweedie denoising step.
Everything is in PyTorch.

We test it on three datasets: a Gaussian mixture model, Two Moons and MNIST.
The Gaussian mixture works as a control, since we know the exact score and the parameters of the training data.

This was a project for the course Topics in Stochastic Processes and Machine Learning at FU Berlin (2026).
The report is [here](documents/Topics_in_Stochastics_Report.pdf).

![GMM](generated_images/GMM_asym.png)

Gaussian mixture: training curve, real data and generated sample.

![MNIST](generated_images/architectureComparison.png)

MNIST digits generated after 50 epochs with σ_max = 30. Top row U-Net with 16 base channels, middle row MLP (width 600, depth 4), bottom row U-Net with 32 base channels.

## Results

- **GMM:** we fitted a GMM to the generated sample and recovered the weights (0.896 and 0.104 vs 0.9 and 0.1) and the means.
  The dominant component is recovered to within 1%; the variance of the small component is overestimated (0.34-0.36 vs 0.3).
  The nearest neighbour novelty ratio is 0.974, so the samples are new and not just copies of the training data.
  The score network agrees with the exact score to within a few percent at intermediate noise levels.
- **Two Moons:** an MLP and a residual MLP with the same parameter count (~33.7k) both reach the finite sample floor by 50 epochs.
  The network needs a depth of at least 3; width matters much less.
- **MNIST:** architecture makes the biggest difference. Even very large MLPs (7M parameters) only produce noise, whereas a U-Net generates digits.
  A digit classifier trained on MNIST gives a mean confidence of 0.90 on samples from the U-Net with 32 base channels, compared with 0.99 on real MNIST.

## Code

- `diffusion.py`: forward SDE, training with EMA, reverse-time sampling, datasets, exact GMM score
- `networks.py`: MLP, residual MLP, U-Net and the digit classifier
- `metrics.py`: normalised sliced Wasserstein distance, GMM recovery, novelty ratio, classifier confidence
- `sweeps.py`: network size sweeps
- `ScoreBasedDiffusion.ipynb`: the GMM and Two Moons experiments and the figures for the report
- `train_mnist_runs.py`: first round of MNIST runs (U-Net vs MLP, σ_max, batch size)
- `train_mnist_second_run.py`: second round, much larger MLPs, to see if size can make up for architecture (it can't)
- `train_mnist_third_run.py`: third round, U-Net trained for longer (100 epochs) and a very wide U-Net (64 base channels)
- `train_mnist_*.sh`: SLURM scripts for running the second and third rounds on a GPU cluster
- `runs/*.csv`: summaries of the runs

## How to run

We use [uv](https://docs.astral.sh/uv/) for the dependencies:

```bash
uv sync
uv run python train_mnist_runs.py
```

The notebook runs with the `.venv` kernel that `uv sync` creates. On a SLURM cluster use `sbatch train_mnist_second_run.sh`
(you will need to change the partition and account).
The trained models (`.pt` files) are not in the repo; the training scripts produce them, and MNIST is downloaded into `data/` the first time.

## Next steps

Compare score-based diffusion with a neural SDE generator, which has a learned drift and diffusion coefficient and can be trained
like a GAN ([Kidger et al. 2021](https://arxiv.org/abs/2102.03657)).
Score-based diffusion is claimed to be more stable to train than GANs, so we would like to compare the two on sample quality and training stability.

## Licence

MIT, see [LICENSE](LICENSE).
