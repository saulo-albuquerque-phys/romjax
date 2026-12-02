"""Fast tests on synthetic data: no waveform model, no dataset."""

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from romjax.grid import TimeGrid
from romjax.reduction import GreedyGS, PCA
from romjax.regression import GPR, MLP, TPSRBF
from romjax.surrogate import Surrogate


def _rows(n=200, nt=400, seed=0):
    """A smooth 2-parameter family: damped chirps."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, nt)
    a, b = rng.uniform(1, 2, n), rng.uniform(5, 8, n)
    return np.exp(-a[:, None] * t) * np.sin(b[:, None] * t ** 1.5)


@pytest.mark.parametrize("reducer", [GreedyGS(tol=1e-10), PCA(tol=1e-10), PCA(n=12)])
def test_basis_orthonormal_and_accurate(reducer):
    X = _rows()
    E = reducer.fit(X, log=None)
    assert np.allclose(E @ E.T, np.eye(len(E)), atol=1e-10)
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    worst = (1.0 - np.sum((Xn @ E.T) ** 2, axis=1)).max()
    if reducer.tol is not None and getattr(reducer, "n", None) is None:
        assert worst < 1e-10


def test_pca_is_l2_optimal_at_matched_size():
    """At the same size, PCA's MEAN training residual is <= greedy's (Eckart-Young)."""
    X = _rows()
    Eg = GreedyGS(tol=1e-8).fit(X, log=None)
    Ep = PCA(n=len(Eg)).fit(X, log=None)
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    mean_resid = lambda E: np.mean(1.0 - np.sum((Xn @ E.T) ** 2, axis=1))
    assert mean_resid(Ep) <= mean_resid(Eg) + 1e-14


def test_tps_interpolates_and_differentiates():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(150, 3)); Y = np.stack([np.sin(X[:, 0]) * X[:, 1], X[:, 2] ** 2], 1)
    p = TPSRBF().fit(X, Y, log=None)
    pred = jax.vmap(lambda x: TPSRBF.predict(p, x))(jnp.asarray(X))
    assert np.abs(pred - Y).max() < 1e-8
    g = jax.grad(lambda x: TPSRBF.predict(p, x)[0])(jnp.zeros(3))
    assert np.all(np.isfinite(g))


def _toy_surrogate():
    grid = TimeGrid(dt=1.0, t_start=-200.0, t_end=20.0, taper_len=50.0, nfft=1 << 9)
    rng = np.random.default_rng(2)
    X = rng.normal(size=(40, 3)); names = ("A22", "P22")
    bases = {n: jnp.asarray(np.linalg.qr(rng.normal(size=(grid.n, 3)))[0].T) for n in names}
    p = TPSRBF(degree=1).fit(X, rng.normal(size=(40, 6)), log=None)
    return Surrogate(grid=grid, modes=((2, 2),), names=names, bases=bases, offsets=((0, 3), (3, 6)),
                     x_mean=jnp.zeros(3), x_std=jnp.ones(3), y_mean=jnp.zeros(6), y_std=jnp.ones(6),
                     regressor="tps", params=p, config={"note": "toy"})


def test_surrogate_roundtrip_and_grad(tmp_path):
    s = _toy_surrogate()
    s.save(tmp_path / "s.npz")
    r = Surrogate.load(tmp_path / "s.npz")
    a, b = s.modes_td(3.0, 0.2, -0.1)[(2, 2)], r.modes_td(3.0, 0.2, -0.1)[(2, 2)]
    assert np.array_equal(np.asarray(a), np.asarray(b)) and r.config == {"note": "toy"}
    g = jax.grad(lambda q: jnp.sum(jnp.abs(s.modes_td(q, 0.2, -0.1)[(2, 2)]) ** 2))(3.0)
    assert np.isfinite(g)


def test_representation_options_round_trip():
    """Every representation option is an exact, invertible trend."""
    from romjax.representation import CoorbitalAmpPhase
    grid = TimeGrid(dt=0.5, t_start=-800.0, t_end=60.0, taper_len=100.0, nfft=1 << 12)
    t, eta = grid.t, 0.2
    phi = 0.3 * np.clip(-t, 0, None) ** 0.6 - 0.2 * np.clip(t, 0, None)     # decreasing in time
    amp = 0.4 / (1.0 + (t / 30.0) ** 2) ** 0.25
    h = np.stack([amp * np.exp(1j * phi), 0.1 * amp * np.exp(1.5j * phi)])
    modes = [(2, 2), (3, 3)]
    for rep in (CoorbitalAmpPhase(), CoorbitalAmpPhase(pn_phase_order=2.0, amp_pn=True)):
        T = {k: jnp.asarray(v) for k, v in rep.targets(h, modes, grid, eta).items()}
        m = rep.modes_from_slow(*rep.slow_parts(T, modes, eta, jnp.asarray(t)))
        for j, lm in enumerate(modes):
            assert np.abs(np.asarray(m[lm]) - h[j] * grid.taper).max() < 1e-10


def test_downsample_nodes_and_expansion():
    from romjax.grid import Downsample, expand_to_grid
    grid = TimeGrid()
    D = Downsample()
    idx, w = D.nodes(grid)
    assert idx[0] == 0 and idx[-1] == grid.n - 1 and len(idx) < grid.n / 10
    assert abs(w.sum() - (grid.n - 1)) < 1e-6                       # trapezoid over the window (arange rounding)
    assert np.argmin(np.abs(grid.t + 1.0)) in idx                    # the PN-trend kink is a node
    f = np.abs(np.clip(-grid.t, 1.0, None)) ** 0.625                 # kinked at t = -1, like the trends
    fe = expand_to_grid(f[idx][None], grid.t[idx], grid.t, D.breaks)[0]
    assert np.abs(fe - f).max() < 1e-6


@pytest.mark.parametrize("reg", [GPR(n_hyper=150), GPR(noise=1e-3, n_hyper=150), MLP(width=32, depth=2, steps=1500, batch=64)])
def test_ml_regressors_fit_and_differentiate(reg):
    rng = np.random.default_rng(3)
    X = rng.uniform(-1.5, 1.5, size=(300, 3)); Y = np.stack([np.sin(X[:, 0]) * X[:, 1], X[:, 2] ** 2], 1)
    Y = (Y - Y.mean(0)) / Y.std(0)
    p = reg.fit(X, Y, log=None)
    Xt = jnp.asarray(rng.uniform(-1, 1, size=(100, 3)))
    Yt = np.stack([np.sin(Xt[:, 0]) * Xt[:, 1], Xt[:, 2] ** 2], 1)
    pred = np.asarray(jax.vmap(lambda x: type(reg).predict(p, x))(Xt)) * np.asarray(
        np.stack([np.sin(X[:, 0]) * X[:, 1], X[:, 2] ** 2], 1)).std(0) + np.stack(
        [np.sin(X[:, 0]) * X[:, 1], X[:, 2] ** 2], 1).mean(0)
    assert np.abs(pred - Yt).max() < (0.05 if reg.name == "gpr" else 0.3)
    g = jax.grad(lambda x: type(reg).predict(p, x)[0])(jnp.zeros(3))
    assert np.all(np.isfinite(g))


@pytest.mark.parametrize("reg", [MLP(width=32, depth=2, steps=1500, batch=64, activation="gelu"),
                                 MLP(width=16, depth=2, steps=1500, batch=64, activation="silu", split=True)])
def test_mlp_options(reg):
    """Activation and per-target networks: fit, predict through predict_fn(name), differentiate."""
    from romjax.regression import predict_fn
    rng = np.random.default_rng(4)
    X = rng.uniform(-1.5, 1.5, size=(300, 3))
    Y = np.stack([np.sin(X[:, 0]) * X[:, 1], X[:, 2] ** 2, X[:, 0] * X[:, 2]], 1)
    Y = (Y - Y.mean(0)) / Y.std(0)
    p = reg.fit(X, Y, log=None, offsets=((0, 2), (2, 3)))
    assert len({k.split("_")[0] for k in p}) == (2 if reg.split else 1)
    f = predict_fn(reg.name)
    pred = np.asarray(jax.vmap(lambda x: f(p, x))(jnp.asarray(X)))
    assert pred.shape == Y.shape and np.sqrt(np.mean((pred - Y) ** 2)) < 0.2
    assert np.all(np.isfinite(jax.grad(lambda x: f(p, x)[0])(jnp.zeros(3))))


def test_mlp_reads_unsplit_params():
    """Networks saved before split networks existed (keys W0, b0, ...) still evaluate."""
    p = MLP(width=8, depth=1)._init(jax.random.PRNGKey(0), 3, [(0, 2)])
    legacy = {k[3:]: v for k, v in p.items()}
    x = jnp.ones(3)
    assert np.allclose(MLP.predict(p, x), MLP.predict(legacy, x))


def test_tps_length_scales_equal_prescaled_inputs():
    """TPS(length_scales=l) on X is the TPS on X / l, and predicts through the saved scales."""
    rng = np.random.default_rng(5)
    X = rng.normal(size=(120, 3)); Y = np.stack([np.sin(X[:, 0]), X[:, 1] * X[:, 2]], 1)
    ell = (0.5, 2.0, 3.0)
    p1 = TPSRBF(length_scales=ell).fit(X, Y, log=None)
    p2 = TPSRBF().fit(X / np.array(ell), Y, log=None)
    x = jnp.asarray(rng.normal(size=3))
    assert np.allclose(TPSRBF.predict(p1, x), TPSRBF.predict(p2, x / jnp.asarray(ell)), atol=1e-10)
    p3 = TPSRBF(smoothing=1e-3).fit(X, Y, log=None)
    assert np.abs(jax.vmap(lambda z: TPSRBF.predict(p3, z))(jnp.asarray(X)) - Y).max() > 1e-8   # no longer interpolates


def test_split_default_and_ladder():
    from romjax.build import BuildConfig, split
    keep = np.array([0, 1, 2, 4, 5, 6, 8, 9])                 # rows 3 and 7 excluded by a filter
    tr, te = split(keep, BuildConfig(n_test=2))
    assert tr.tolist() == [0, 1, 2, 4, 5, 6] and te.tolist() == [8, 9]
    # ladder: the test set is fixed by ROW, the training set is a prefix
    tr, te = split(keep, BuildConfig(test_from_row=6, n_train=3))
    assert tr.tolist() == [0, 1, 2] and te.tolist() == [6, 8, 9]
    # n_train counts ROWS before the filter (as for TEOBResumS: 6000 rows -> 5712 kept systems)
    tr, _ = split(keep, BuildConfig(test_from_row=6, n_train=5))
    assert tr.tolist() == [0, 1, 2, 4]
    import pytest
    with pytest.raises(ValueError):
        split(keep, BuildConfig(test_from_row=6, n_train=7))      # rows 0-6 reach the test set
