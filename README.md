# romjax

**Differentiable, GPU-ready JAX surrogates of time-domain gravitational-waveform models.**

**Author:** Saulo Albuquerque

romjax turns a time-domain waveform model into a jitted, vmapped and differentiable JAX surrogate, and that surrogate
into a likelihood for parameter estimation. It needs only the model's public interface, `theta -> {h_lm(t)}`, and
never its internals. The same pipeline, with the same defaults, has been applied to effective-one-body (SEOBNRv5HM,
TEOBResumS), phenomenological (IMRPhenomTHM) and numerical-relativity (NRHybSur3dq8) models.

> **Status:** pre-release (version 0.0.1). The accompanying paper is in preparation; the API may still change.

## What it gives you

Held-out accuracy of the four surrogates built with the default pipeline (24,000 training waveforms, aligned spins,
all higher modes each model provides; median flat-noise h₊ mismatch over M f ∈ [0.0081, 0.2]):

| source model | median mismatch |
|---|---|
| SEOBNRv5HM (7 modes) | 1.7 × 10⁻⁷ |
| IMRPhenomTHM | 3.5 × 10⁻⁸ |
| TEOBResumS | 8.9 × 10⁻⁶ |
| NRHybSur3dq8 (control case) | 5.4 × 10⁻¹⁰ |

On one A100, a seven-mode SEOBNRv5HM waveform costs 11–18 µs and a full network likelihood about 17 µs per
evaluation in a batch. Everything is differentiable with `jax.grad`, so gradient-based samplers can use it.

## Installation

```bash
git clone https://github.com/saulo-albuquerque-phys/romjax.git
cd romjax
pip install -e ".[pe]"          # core + parameter estimation (blackjax, bilby_cython)
```

Optional extras:

| extra | installs | needed for |
|---|---|---|
| `seobnr`, `teob`, `lal`, `nrsur` | pySEOBNR, TEOBResumS, lalsuite, gwsurrogate | generating training data from that model (not for using a built surrogate) |
| `ml` | optax | the neural-network regressor |
| `pe` | blackjax, bilby_cython | sampling, and loading events |
| `dev` | pytest | the tests |

For float64 accuracy, enable it before anything else: `jax.config.update("jax_enable_x64", True)`.
On an Intel Mac, PyPI has no recent `jaxlib`: use `environment.yml` (`micromamba create -f environment.yml`).
On a GPU, install the CUDA build of JAX (`pip install -U "jax[cuda12]"`).

## Quick start

```python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from romjax.surrogate import Surrogate
from romjax import likelihood as L
from romjax.likelihood_onefft import log_likelihood_fixed_phase

sur = Surrogate.load("models/SEOBNRv5HM/model_0_default_ladder_24k/surrogate.npz")

# the modes, {(l, m): h_lm(t / M)}, with the peak of |h_22| at t = 0
modes = sur.modes_td(2.5, 0.4, -0.2)            # q, chi1, chi2

# a likelihood on an analysis segment (strain, PSDs, detectors), here the bundled SEOBNRv5HM injection
net, truth, meta = L.load_injection("data/pe/seobnrv5hm_injection.npz")
phis = jnp.linspace(0.0, 2 * jnp.pi, 64, endpoint=False)
lnl = jax.jit(jax.vmap(lambda phi: log_likelihood_fixed_phase(sur, net, truth, phi)))(phis)
print(lnl.max())                                  # ~ SNR^2 / 2 at the injected parameters

# and its gradient with respect to every parameter
grad = jax.grad(lambda p: log_likelihood_fixed_phase(sur, net, p, phis[lnl.argmax()]))(truth)
```

The parameters are the detector-frame total mass `mtot` (in M☉), `q ≥ 1`, the aligned spins `chi1` and `chi2`, `d_l`
(Mpc), `cos_iota`, `psi`, `ra`, `dec`, the geocentric arrival time `t_c` of the peak of |h₂₂| and the phase `phi_c`.

## From a model to a posterior

The surrogate is built stage by stage, and every stage can be swapped:

    source -> training design -> dataset -> time grid -> representation
           -> reduction -> regression -> surrogate -> likelihood

| stage | default | alternatives |
|---|---|---|
| time grid | uniform, 0.2 M | downsampled (non-uniform) |
| representation | A₂₂, Φ₂₂ − Φ₀PN, co-orbital c_lm | — |
| reduction | greedy Gram–Schmidt | PCA |
| regression | thin-plate-spline RBF | Gaussian process, MLP |

Each default was chosen by a measured comparison. End to end:

```bash
# 1. a dataset of the model's own waveforms (resumable; --rows A:B for shards)
python scripts/generate_dataset.py --model SEOBNRv5HM --n 25000 --seed 2026 --q-density edge \
    --workers 8 --out data/datasets/SEOBNRv5HM_25k.h5

# 2. the surrogate (dataset paths default to models/datasets.json)
PYTHONPATH=src python scripts/build_model.py SEOBNRv5HM model_0_default \
    --n-train 24000 --test-from-row 24000 --tag ladder_24k

# 3. parameter estimation on one analysis segment (nested slice sampling in blackjax)
PYTHONPATH=src python scripts/run_pe.py --data data/pe/seobnrv5hm_injection.npz \
    --surrogate models/SEOBNRv5HM/model_0_default_ladder_24k/surrogate.npz --out pe.npz
```

Only step 1 needs the source model's own code (pySEOBNR, lalsuite, TEOBResumS or gwsurrogate). Building the
SEOBNRv5HM surrogate takes about 19 minutes on an A100.

**Parameter estimation.** `run_pe.py` samples eleven parameters, including `phi_c`, with a likelihood that sums the
modes in the time domain and takes one FFT per call (`romjax.likelihood_onefft`). `--marginalise-phase` restores the
earlier ten-parameter setting with `phi_c` marginalised on a grid. `romjax.sampling` also has NUTS, ChEES, RMH and SMC
drivers.

**With jim.** `romjax.jim.RomjaxWaveform` wraps a surrogate as a jim (`jimgw`) frequency-domain waveform, so it can be
used with jim's likelihoods and samplers.

## Pre-built surrogates

The four surrogates above are about 240 MB each and are not stored in this repository. They will be published with
the paper. Until then, build them with the commands above.

## Repository layout

| path | contents |
|---|---|
| `src/romjax/` | the package: sources, design, dataset, grid, representation, reduction, regression, surrogate, likelihood, sampling, jim adapter |
| `scripts/` | command-line tools: datasets, builds, validation, PE, PP tests, figures and tables |
| `models/` | build configurations, reports and timing results (surrogate files themselves are not tracked) |
| `data/` | the analysis segments and posteriors used for validation (SEOBNRv5HM injection, GW150914) |
| `results/` | outputs of the validation scripts (mismatch against detector noise, reweighting, timings, ...) |
| `notebooks/` | Colab notebooks that ran the GPU builds, timings and PE runs |
| `tests/` | unit tests (`pytest tests`) |

Each notebook reproduces one set of results of the paper and clones `main` of this repository; the surrogates and
outputs are read from and written to Google Drive (paths at the top of each notebook).

## Citing

If you use romjax, please cite the accompanying paper (reference to follow).

## Acknowledgements

This code was written with the assistance of Claude Opus 5.5 (Anthropic), an AI assistant, working from the
authors' prompts. All code was reviewed by the authors, who take full responsibility for it.

## License

MIT; see [LICENSE](LICENSE).
