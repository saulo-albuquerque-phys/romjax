"""Regression: fit coordinates (N, d) -> basis coefficients (N, K).

A regressor is a pair (fit, predict). `fit` runs once in numpy at build time
and returns a params pytree; `predict(params, x)` is pure JAX on ONE
standardised input x (d,) and returns the (K,) standardised outputs, so the
surrogate is jit-, vmap- and grad-able whatever regressor built it.

Inputs and outputs are standardised by the surrogate, not here: every
regressor sees zero-mean, unit-variance data.

  TPSRBF (default): thin-plate spline r^2 log r + a polynomial of `degree`,
      exact interpolation (smoothing = 0) or regularised regression
      (smoothing > 0). One dense solve fits every output at once (shared
      kernel matrix), and prediction is one kernel row times a weight matrix.
  GPR: Gaussian-process regression with ONE Matern-5/2 kernel (ARD length
      scales) shared by every output. Hyperparameters maximise the marginal
      likelihood summed over outputs with weights `out_weight` (on a random
      subset); the final solve uses every point. Unweighted, the many
      noise-like high-order coefficients dominate the evidence and it learns
      a large noise. Prediction has the TPS's cost: one kernel row times weights.
  MLP: a fully connected network trained with Adam. Its loss weights each
      output by its variance (per target, normalised), so it is the
      waveform's L2 error rather than an average over standardised
      coefficients, most of which carry almost no signal.

`fit` also receives `out_weight` (K,): the share of the waveform's L2 norm
each standardised output carries. Interpolants ignore it.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Protocol

import jax.numpy as jnp
import numpy as np


class Regressor(Protocol):
    name: str

    def fit(self, X: np.ndarray, Y: np.ndarray, log=print, out_weight=None, offsets=None) -> dict: ...

    @staticmethod
    def predict(params: dict, x): ...


# --------------------------------------------------------------------------
# thin-plate-spline RBF
# --------------------------------------------------------------------------

def _tps(r):
    """phi(r) = r^2 log r, with phi(0) = 0 and a finite gradient at r = 0."""
    safe = jnp.where(r > 0, r, 1.0)
    return jnp.where(r > 0, r * r * jnp.log(safe), 0.0)


def monomial_powers(degree, dim):
    """Exponent tuples of all monomials of total degree <= `degree`."""
    return np.array([p for p in itertools.product(range(degree + 1), repeat=dim) if sum(p) <= degree])


def poly_features(x, powers):
    """(..., dim) -> (..., n_monomials), works for numpy and jnp inputs."""
    xp = jnp if isinstance(x, jnp.ndarray) else np
    return xp.prod(xp.expand_dims(x, -2) ** powers, axis=-1)


@dataclass(frozen=True)
class TPSRBF:
    degree: int = 3                 # best of {1, 3, 5} on held-out mismatch
    smoothing: float = 0.0
    length_scales: tuple | None = None   # divide each input by these first (anisotropic TPS);
                                         # e.g. the ARD length scales a GPR learned
    name: str = "tps"

    def fit(self, X, Y, log=print, out_weight=None, offsets=None):
        if self.length_scales is not None:
            X = X / np.asarray(self.length_scales, float)
        n, dim = X.shape
        powers = monomial_powers(self.degree, dim)
        # distances accumulated one coordinate at a time: the same sums, in the same
        # order, as ((X_i - X_j)**2).sum(-1), without the (n, n, dim) temporary
        # (3.3 GB at n = 11700 on its own)
        r = (X[:, None, 0] - X[None, :, 0]) ** 2
        for d in range(1, dim):
            r += (X[:, None, d] - X[None, :, d]) ** 2
        np.sqrt(r, out=r)
        P = poly_features(X, powers)
        m = P.shape[1]
        A = np.zeros((n + m, n + m))
        A[:n, :n] = np.where(r > 0, r * r * np.log(np.where(r > 0, r, 1.0)), 0.0)
        del r
        if self.smoothing:
            A[np.arange(n), np.arange(n)] += self.smoothing
        A[:n, n:], A[n:, :n] = P, P.T
        rhs = np.vstack([Y, np.zeros((m, Y.shape[1]))])
        sol = np.linalg.solve(A, rhs)
        if log:
            resid = np.abs(A[:n, :n] @ sol[:n] + P @ sol[n:] - Y).max()
            log(f"RBF fit: {n} centres, degree-{self.degree} polynomial, {Y.shape[1]} outputs, "
                f"max training residual {resid:.1e} (standardised)"
                + (f", smoothing {self.smoothing:g}" if self.smoothing else "")
                + (f", length scales {list(self.length_scales)}" if self.length_scales is not None else ""))
        params = {"centers": jnp.asarray(X), "weights": jnp.asarray(sol[:n]), "poly": jnp.asarray(sol[n:]),
                  "powers": jnp.asarray(powers)}
        if self.length_scales is not None:
            params["ell"] = jnp.asarray(np.asarray(self.length_scales, float))
        return params

    @staticmethod
    def predict(params, x):
        if "ell" in params:
            x = x / params["ell"]
        r = jnp.sqrt(jnp.sum((params["centers"] - x[None, :]) ** 2, axis=1))
        return _tps(r) @ params["weights"] + poly_features(x, params["powers"]) @ params["poly"]


# --------------------------------------------------------------------------
# Gaussian-process regression
# --------------------------------------------------------------------------

def _matern52(r2):
    """Matern-5/2 of the squared scaled distance; smooth (finite grad) at r2 = 0."""
    r = jnp.sqrt(jnp.where(r2 > 0, r2, 1.0)) * jnp.sqrt(5.0)
    r = jnp.where(r2 > 0, r, 0.0)
    return (1.0 + r + r * r / 3.0) * jnp.exp(-r)


def _sqdist(A, B, ell):
    a, b = A / ell, B / ell
    return jnp.maximum(jnp.sum(a * a, 1)[:, None] + jnp.sum(b * b, 1)[None, :] - 2 * a @ b.T, 0.0)


@dataclass(frozen=True)
class GPR:
    noise: float | None = None      # observation-noise std (standardised units); None = learned
    n_hyper: int = 2000             # subset size for the hyperparameter optimisation
    n_starts: int = 4               # optimiser starts; the evidence has a degenerate all-noise basin
    seed: int = 0
    name: str = "gpr"

    def fit(self, X, Y, log=print, out_weight=None, offsets=None):
        import jax
        from scipy.optimize import minimize
        n, dim = X.shape
        rng = np.random.default_rng(self.seed)
        sub = rng.choice(n, min(self.n_hyper, n), replace=False)
        Xs, Ys = jnp.asarray(X[sub]), jnp.asarray(Y[sub])
        ns, K_out = Ys.shape
        wo = jnp.ones(K_out) / K_out if out_weight is None else jnp.asarray(out_weight) / np.sum(out_weight)

        def unpack(p):
            ell, sig = jnp.exp(p[:dim]), jnp.exp(p[dim])
            nz = jnp.exp(p[dim + 1]) if self.noise is None else self.noise
            return ell, sig, nz

        def nlml(p):                 # weighted sum over outputs, per point
            ell, sig, nz = unpack(p)
            K = sig ** 2 * _matern52(_sqdist(Xs, Xs, ell)) + (nz ** 2 + 1e-10) * jnp.eye(ns)
            L = jnp.linalg.cholesky(K)
            a = jax.scipy.linalg.cho_solve((L, True), Ys)
            return (0.5 * jnp.sum(wo * jnp.sum(Ys * a, axis=0)) + jnp.sum(jnp.log(jnp.diag(L)))) / ns

        f = jax.jit(jax.value_and_grad(nlml))
        p0 = np.r_[np.zeros(dim), 0.0] if self.noise is not None else np.r_[np.zeros(dim), 0.0, np.log(1e-2)]
        # inputs and outputs are standardised: keep the kernel in a range where
        # the Gram matrix stays well conditioned (the unbounded optimum drifts to
        # huge length scales and signal variances that cancel in floating point)
        bounds = [(np.log(1e-2), np.log(1e2))] * dim + [(np.log(1e-2), np.log(1e2))]
        if self.noise is None:
            bounds.append((np.log(1e-7), 0.0))
        # the first start is the fixed p0; the others draw length scales and
        # noise at random, since L-BFGS from p0 can fall into the all-noise
        # optimum (every length scale and the signal at the lower bound, noise
        # at 1) when the coefficients are rough (TEOBResumS)
        starts = [p0]
        for _ in range(self.n_starts - 1):
            q = np.r_[rng.uniform(np.log(0.3), np.log(3.0), dim), 0.0]
            starts.append(q if self.noise is not None else np.r_[q, rng.uniform(np.log(1e-4), np.log(1e-1))])
        res = min((minimize(lambda p: tuple(np.asarray(v, float) for v in f(jnp.asarray(p))), q,
                            jac=True, method="L-BFGS-B", bounds=bounds) for q in starts),
                  key=lambda r: r.fun)
        ell, sig, nz = (np.asarray(v, float) for v in unpack(jnp.asarray(res.x)))
        K = sig ** 2 * np.asarray(_matern52(_sqdist(jnp.asarray(X), jnp.asarray(X), jnp.asarray(ell))))
        K[np.diag_indices(n)] += nz ** 2 + 1e-10
        from scipy.linalg import cho_factor, cho_solve
        alpha = cho_solve(cho_factor(K, lower=True, overwrite_a=True), Y)
        del K
        if log:
            log(f"GPR fit: {n} points, Matern-5/2, ell {np.round(ell, 3).tolist()}, signal {float(sig):.3f}, "
                f"noise {float(nz):.1e} ({'learned' if self.noise is None else 'fixed'}; "
                f"hyperparameters on {ns} points, nlml {res.fun:.3f})")
        return {"centers": jnp.asarray(X), "weights": jnp.asarray(sig ** 2 * alpha),
                "ell": jnp.asarray(ell), "noise": jnp.asarray(nz)}

    @staticmethod
    def predict(params, x):
        k = _matern52(_sqdist(x[None, :], params["centers"], params["ell"]))[0]
        return k @ params["weights"]


# --------------------------------------------------------------------------
# multilayer perceptron
# --------------------------------------------------------------------------

ACTIVATIONS = {"tanh": jnp.tanh, "gelu": lambda z: jax_nn().gelu(z), "silu": lambda z: jax_nn().silu(z)}


def jax_nn():
    import jax
    return jax.nn


@dataclass(frozen=True)
class MLP:
    """Fully connected network(s), smooth activations only (the sampler needs
    gradients without kinks, so no ReLU).

    split=False: one network predicts every coefficient. split=True: one
    network per target function (A22, P22, Re_21, ...), each predicting its own
    slice -- closer to MLGW, which fits each PCA component separately.
    Training: AdamW with linear warm-up and cosine decay, minibatches drawn on
    device inside `lax.scan` chunks, the parameters with the best weighted
    validation loss kept."""
    width: int = 256
    depth: int = 4                  # hidden layers
    activation: str = "tanh"
    split: bool = False
    steps: int = 30000
    batch: int = 512
    lr: float = 1e-3
    weight_decay: float = 0.0
    warmup: int = 1000
    val_frac: float = 0.1           # held back from the training set to pick the checkpoint
    seed: int = 0
    precision: str = "float64"      # training dtype; "float32" is ~30x faster on consumer GPUs.
                                    # The surrogate evaluates in float64 either way.

    @property
    def name(self):
        return "mlp" if self.activation == "tanh" else f"mlp:{self.activation}"

    def _init(self, key, dim, groups):
        import jax
        params = {}
        for g, (a0, b0) in enumerate(groups):
            sizes = [dim] + [self.width] * self.depth + [b0 - a0]
            for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
                key, sk = jax.random.split(key)
                params[f"n{g}_W{i}"] = (jax.random.normal(sk, (a, b)) * np.sqrt(2.0 / (a + b))).astype(self.precision)
                params[f"n{g}_b{i}"] = jnp.zeros(b, self.precision)
        return params

    def fit(self, X, Y, log=print, out_weight=None, offsets=None):
        import jax
        import optax
        n, dim = X.shape
        K_out = Y.shape[1]
        w = (jnp.ones(K_out) / K_out if out_weight is None else jnp.asarray(out_weight)).astype(self.precision)
        groups = list(offsets) if (self.split and offsets is not None) else [(0, K_out)]
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(n)
        n_val = int(self.val_frac * n)
        iv, it = perm[:n_val], perm[n_val:]
        Xt, Yt, Xv, Yv = (jnp.asarray(a, self.precision) for a in (X[it], Y[it], X[iv], Y[iv]))
        params = self._init(jax.random.PRNGKey(self.seed), dim, groups)

        predict = MLP.predictor(self.activation)
        net = jax.vmap(predict, in_axes=(None, 0))
        loss = lambda p, x, y: jnp.mean(jnp.sum(w * (net(p, x) - y) ** 2, axis=1))
        sched = optax.warmup_cosine_decay_schedule(0.0, self.lr, min(self.warmup, self.steps // 10),
                                                   self.steps)
        opt = optax.adamw(sched, weight_decay=self.weight_decay)
        state = opt.init(params)
        n_chunks = 50
        chunk = max(self.steps // n_chunks, 1)

        @jax.jit
        def run_chunk(p, s, key):
            def one(carry, k):
                p, s = carry
                idx = jax.random.randint(k, (self.batch,), 0, Xt.shape[0])
                l, g = jax.value_and_grad(loss)(p, Xt[idx], Yt[idx])
                u, s = opt.update(g, s, p)
                return (optax.apply_updates(p, u), s), l
            (p, s), ls = jax.lax.scan(one, (p, s), jax.random.split(key, chunk))
            return p, s, ls[-1]

        val = jax.jit(loss)
        key = jax.random.PRNGKey(self.seed + 1)
        best, best_p, history = np.inf, params, []
        for c in range(n_chunks):
            key, sk = jax.random.split(key)
            params, state, l = run_chunk(params, state, sk)
            v = float(val(params, Xv, Yv)) if n_val else float(l)
            history.append(v)
            if v < best:
                best, best_p = v, params
            if log and (c + 1) % 10 == 0:
                log(f"    MLP step {(c + 1) * chunk:7d}: train {float(l):.2e}  val {v:.2e}")
        if log:
            log(f"MLP fit: {len(groups)} x [{dim}-{'-'.join([str(self.width)] * self.depth)}-...] "
                f"{self.activation}, {n_chunks * chunk} AdamW steps (lr {self.lr:g}, wd {self.weight_decay:g}, "
                f"batch {self.batch}), best weighted val loss {best:.2e} ({n_val} validation points)")
        object.__setattr__(self, "_last_val", best)
        object.__setattr__(self, "_last_history", history)
        return best_p

    @staticmethod
    def predictor(activation="tanh"):
        act = ACTIVATIONS[activation]

        def predict(params, x):
            if "W0" in params:      # files from before split networks: keys W0, b0, ...
                params = {f"n0_{k}": v for k, v in params.items()}
            outs = []
            for g in sorted({int(k[1:k.index("_")]) for k in params}):
                n_layers = sum(1 for k in params if k.startswith(f"n{g}_W"))
                h = x
                for i in range(n_layers - 1):
                    h = act(h @ params[f"n{g}_W{i}"] + params[f"n{g}_b{i}"])
                outs.append(h @ params[f"n{g}_W{n_layers - 1}"] + params[f"n{g}_b{n_layers - 1}"])
            return outs[0] if len(outs) == 1 else jnp.concatenate(outs)
        return predict

    predict = staticmethod(lambda params, x: MLP.predictor("tanh")(params, x))


REGRESSORS = {"tps": TPSRBF, "gpr": GPR, "mlp": MLP}


def predict_fn(name):
    """The pure-JAX predict of the regressor registered under `name`
    ("mlp:<activation>" for a network with a non-default activation)."""
    base, _, option = name.partition(":")
    if base == "mlp":
        return MLP.predictor(option or "tanh")
    return REGRESSORS[base].predict
