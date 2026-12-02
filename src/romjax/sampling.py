"""Prior, unconstrained coordinates and nested slice sampling.

Sampled parameters (eleven: phi_c is sampled, with the one-FFT likelihood of
romjax.likelihood_onefft; Prior.default(sample_phase=False) restores the
earlier ten-parameter setting with phi_c marginalised over per-mode FFTs):

    mtot      detector-frame total mass [Msun]        uniform
    q         mass ratio >= 1                          uniform
    chi1,chi2 aligned spins                            uniform
    d_l       luminosity distance [Mpc]                p ~ d_l^2 (uniform in volume)
    cos_iota                                           uniform
    psi       polarisation, [0, pi) with higher modes  uniform
    ra        [0, 2 pi)                                uniform
    dec       via sin(dec) uniform in [-1, 1]          isotropic
    t_c       geocentric peak time, s from segment start   uniform in a window
    phi_c     coalescence phase, [0, 2 pi)                uniform

Every bounded parameter is mapped to the real line with a logit and the
log-Jacobian added to the log-density.

Two optional reparametrisations (Prior.default flags), for events near face-on/off
where only phi_c +- psi is measured:

    phase_psi_combos  sample theta_p = phi_c + psi and theta_m = phi_c - psi, each
                      uniform on [0, 4 pi): an exact 4-fold cover of
                      [0, 2 pi) x [0, pi) with constant Jacobian, so the prior on
                      (phi_c, psi) stays uniform and ln Z is unchanged; the
                      degenerate ridge becomes a coordinate axis.
    time_at="H1"      sample t_H1 = t_c + (H1 delay from the geocentre) instead of
                      t_c: unit Jacobian, decouples t_c from the sky. The window
                      moves with the sky by <= 21 ms; the posterior sits far from it.

`standard_samples` maps samples back to the standard names.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from romjax import detectors as det
from romjax.likelihood import DEFAULT_N_PHI, log_likelihood
from romjax.likelihood_onefft import log_likelihood_fixed_phase

PARAM_NAMES = ("mtot", "q", "chi1", "chi2", "d_l", "cos_iota", "psi", "ra", "sin_dec", "t_c")


@dataclass(frozen=True)
class Prior:
    lo: dict = field(default_factory=dict)
    hi: dict = field(default_factory=dict)
    names: tuple = PARAM_NAMES

    @classmethod
    def default(cls, *, mtot=(85.0, 200.0), q=(1.0, 8.0), chi=(-0.8, 0.8), d_l=(100.0, 3000.0),
                t_c=(0.0, 1.0), psi=(0.0, np.pi), sample_phase=True, phase_psi_combos=False,
                time_at=None):
        """`psi` over [0, pi): with higher modes the e^{-i m phi_c} phases cannot absorb
        psi -> psi + pi/2, so the (2,2)-only cut at pi/2 would sample half the space.
        `phase_psi_combos`, `time_at`: see the module docstring."""
        lo = dict(mtot=mtot[0], q=q[0], chi1=chi[0], chi2=chi[0], d_l=d_l[0], cos_iota=-1.0,
                  psi=psi[0], ra=0.0, sin_dec=-1.0, t_c=t_c[0])
        hi = dict(mtot=mtot[1], q=q[1], chi1=chi[1], chi2=chi[1], d_l=d_l[1], cos_iota=1.0,
                  psi=psi[1], ra=2 * np.pi, sin_dec=1.0, t_c=t_c[1])
        names = list(PARAM_NAMES)
        if sample_phase:
            lo["phi_c"], hi["phi_c"] = 0.0, 2 * np.pi
            names.append("phi_c")
        if phase_psi_combos:
            if not sample_phase or tuple(psi) != (0.0, np.pi):
                raise ValueError("phase_psi_combos needs phi_c sampled and psi on [0, pi)")
            for k in ("psi", "phi_c"):
                lo.pop(k), hi.pop(k), names.remove(k)
            for k in ("theta_p", "theta_m"):
                lo[k], hi[k] = 0.0, 4 * np.pi
                names.append(k)
        if time_at:
            k = f"t_{time_at}"
            lo[k], hi[k] = lo.pop("t_c"), hi.pop("t_c")
            names[names.index("t_c")] = k
        return cls(lo, hi, tuple(names))

    def bounds(self):
        return (jnp.array([self.lo[k] for k in self.names]), jnp.array([self.hi[k] for k in self.names]))

    def sample(self, rng, n):
        lo, hi = (np.array([self.lo[k] for k in self.names]), np.array([self.hi[k] for k in self.names]))
        x = rng.uniform(lo, hi, size=(n, len(self.names)))
        i = self.names.index("d_l")                       # d_l ~ d_l^2 by inverse CDF
        x[:, i] = (lo[i] ** 3 + rng.uniform(size=n) * (hi[i] ** 3 - lo[i] ** 3)) ** (1.0 / 3.0)
        return x


def to_physical(x, names=PARAM_NAMES, net=None):
    """Sample vector -> the dict `likelihood.log_likelihood` takes (plus phi_c if sampled).
    `net` (its detector names, vertices and gmst) is needed only when a detector time is sampled."""
    p = {k: x[i] for i, k in enumerate(names)}
    p["dec"] = jnp.arcsin(p.pop("sin_dec"))
    if "theta_p" in p:
        tp, tm = p.pop("theta_p"), p.pop("theta_m")
        p["phi_c"] = jnp.mod(0.5 * (tp + tm), 2 * jnp.pi)
        p["psi"] = jnp.mod(0.5 * (tp - tm), jnp.pi)
    tdet = [k for k in p if k.startswith("t_") and k != "t_c"]
    if tdet:
        k = tdet[0]
        i = list(net.names).index(k[2:])
        delay = det.time_delay_from_geocenter(net.vertex, p["ra"], p["dec"], net.gmst)[i]
        p["t_c"] = p.pop(k) - delay
    return p


def standard_samples(xs, names, net=None):
    """(N, d) samples in the sampled coordinates -> (N, d) in the standard names
    (PARAM_NAMES, plus phi_c when it is sampled), and those names."""
    p = to_physical(jnp.asarray(xs).T, tuple(names), net)
    p["sin_dec"] = jnp.sin(p.pop("dec"))
    std = list(PARAM_NAMES) + (["phi_c"] if "phi_c" in p else [])
    return np.stack([np.asarray(p[k]) for k in std], axis=1), std


def log_prior(x, names=PARAM_NAMES):
    """Log prior density in the sampled coordinates (uniform except d_l^2)."""
    return 2.0 * jnp.log(x[names.index("d_l")])


def constrain(u, lo, hi):
    s = jax.nn.sigmoid(u)
    log_jac = jnp.sum(jnp.log(hi - lo) + jax.nn.log_sigmoid(u) + jax.nn.log_sigmoid(-u))
    return lo + (hi - lo) * s, log_jac


def unconstrain(x, lo, hi):
    s = (x - lo) / (hi - lo)
    return jnp.log(s) - jnp.log1p(-s)


def make_logprior_loglike(sur, net, prior: Prior, n_phi=DEFAULT_N_PHI):
    """(log prior + Jacobian, log likelihood) on the unconstrained coordinates.
    `n_phi` must resolve the phi_c peak at the event's SNR: `likelihood.n_phi_for`."""
    lo, hi = prior.bounds()

    names = prior.names

    def logprior_fn(u):
        x, log_jac = constrain(u, lo, hi)
        return log_prior(x, names) + log_jac

    if "phi_c" in names or "theta_p" in names:
        def loglike_fn(u):
            x, _ = constrain(u, lo, hi)
            p = to_physical(x, names, net)
            return log_likelihood_fixed_phase(sur, net, p, p.pop("phi_c"))
    else:
        def loglike_fn(u):
            x, _ = constrain(u, lo, hi)
            return log_likelihood(sur, net, to_physical(x, names), n_phi=n_phi)

    return logprior_fn, loglike_fn


def sample_prior_unconstrained(prior: Prior, n, rng):
    """n prior draws in the unconstrained coordinates: the only correct start for nested sampling."""
    lo, hi = prior.bounds()
    return jnp.stack([unconstrain(jnp.asarray(xi), lo, hi) for xi in prior.sample(rng, n)])


def run_nested(logprior_fn, loglike_fn, prior: Prior, n_live, key, *, num_delete=None,
               num_inner_steps=None, dlogz=0.1, max_iter=5000, log=print):
    """blackjax nested slice sampling from the prior. Returns (u samples, log weights, info).

    The live points MUST start from the prior: the shrinkage X_i ~ (n/(n+1))^i is a
    statement about prior volume (a start in the wrong coordinates costs 19.5 nats
    of ln Z with no other symptom). `num_delete` live points are replaced per step,
    turning sequential iterations into parallel work; `num_inner_steps` >= 2 dim
    (blackjax: fewer biases ln Z upward above 10 dimensions).
    """
    import blackjax.ns as ns

    dim = len(prior.names)
    num_delete = num_delete or max(1, n_live // 20)
    num_inner_steps = num_inner_steps or max(10, 4 * dim)
    algo = ns.nss.as_top_level_api(logprior_fn, loglike_fn, num_inner_steps=num_inner_steps,
                                   num_delete=num_delete)
    key, sub = jax.random.split(key)
    pos = sample_prior_unconstrained(prior, n_live, np.random.default_rng(int(jax.random.randint(sub, (), 0, 2 ** 31 - 1))))
    state = algo.init(pos)
    step = jax.jit(algo.step)
    import time
    dead, logX, t_iter, t0 = [], [0.0], [], time.time()
    for it in range(max_iter):
        key, sub = jax.random.split(key)
        state, info = step(sub, state)
        dead.append(info)
        logX.append(float(state.integrator.logX))
        t_iter.append(time.time() - t0)
        lz, lzl = float(state.integrator.logZ), float(state.integrator.logZ_live)
        if log and it % 50 == 0:
            log(f"    ns step {it:5d}  ln Z {lz:9.2f}  live {lzl - lz:+8.2f}")
        if it > 10 and lzl - lz < np.log(dlogz):
            break
    # each dead point carries the prior volume its shell lost
    u_all, lw_all = [], []
    for j, info in enumerate(dead):
        ll = np.asarray(info.particles.loglikelihood).reshape(-1)
        dX = np.exp(logX[j]) - np.exp(logX[j + 1])
        u_all.append(np.asarray(info.particles.position).reshape(-1, dim))
        lw_all.append(ll + np.log(max(dX, 1e-300) / max(len(ll), 1)))
    n_dead = sum(len(x) for x in lw_all)
    # the surviving live points still hold prior volume X_final, shared equally: dropping them biases
    # ln Z low and removes the highest-likelihood core of the posterior (up to dlogz / (1 + dlogz) of its
    # mass, ~9% at dlogz = 0.1). They are appended last, labelled with the final iteration.
    ll_live = np.asarray(state.particles.loglikelihood).reshape(-1)
    u_all.append(np.asarray(state.particles.position).reshape(-1, dim))
    lw_all.append(ll_live + logX[-1] - np.log(len(ll_live)))
    u, lw = np.concatenate(u_all), np.concatenate(lw_all)
    it_of = np.concatenate([np.full(len(x), min(j, len(dead) - 1)) for j, x in enumerate(lw_all)])
    lz_dead, lz_live = float(state.integrator.logZ), float(state.integrator.logZ_live)
    return u, lw, dict(log_z=float(np.logaddexp(lz_dead, lz_live)), log_z_dead=lz_dead, log_z_live=lz_live,
                       ess=ess_weighted(lw), n_iter=len(dead), n_dead=n_dead, n_live_final=len(ll_live),
                       # lower bound on likelihood calls: each inner slice step costs >= 1 per particle
                       n_calls_min=len(dead) * num_delete * num_inner_steps,
                       num_delete=num_delete, num_inner_steps=num_inner_steps,
                       t_iter=np.array(t_iter), iteration=it_of)


def ess_weighted(log_w):
    w = np.exp(np.asarray(log_w) - np.max(log_w))
    return float(w.sum() ** 2 / np.sum(w ** 2))


def resample(x, log_w, n, rng):
    """n equally weighted draws from weighted samples."""
    w = np.exp(np.asarray(log_w) - np.max(log_w))
    return x[rng.choice(len(x), size=n, p=w / w.sum())]


# --------------------------------------------------------------------------
# MCMC and SMC drivers for the sampler comparison
# --------------------------------------------------------------------------

def make_logdensity(sur, net, prior: Prior, n_phi=DEFAULT_N_PHI):
    """log posterior on the unconstrained coordinates (log likelihood + log prior + Jacobian)."""
    lp, ll = make_logprior_loglike(sur, net, prior, n_phi=n_phi)
    return lambda u: lp(u) + ll(u)


def ess_multichain(chains):
    """Effective sample size per parameter (blackjax's multi-chain estimator), chains (C, N, D)."""
    from blackjax.diagnostics import effective_sample_size
    return np.asarray(effective_sample_size(jnp.asarray(chains), chain_axis=0, sample_axis=1))


def _sample_in_blocks(kernel, states, key, n_samples, block, thin, log, name, pos_fn=lambda s: s.position):
    """Draws from a vmapped kernel in blocks, so progress is printed and wall time per block recorded.
    `states` is the batched carry (leading axis = chains); `pos_fn` reads one chain's position from it."""
    def one(st, k):
        def inner(s, kk):
            s, info = kernel(kk, s)
            return s, info
        st, infos = jax.lax.scan(inner, st, jax.random.split(k, thin))
        return st, (pos_fn(st), jax.tree_util.tree_map(lambda v: v[-1], infos))

    n_chains = jax.tree_util.tree_leaves(pos_fn(states))[0].shape[0]
    block = min(block, n_samples)

    @jax.jit
    def run_block(st, k):
        keys = jax.random.split(k, n_chains)
        return jax.vmap(lambda s, kk: jax.lax.scan(one, s, jax.random.split(kk, block)))(st, keys)

    import time
    pos, infos, t_blocks = [], [], []
    t0 = time.time()
    for b in range(0, n_samples, block):
        key, sub = jax.random.split(key)
        states, (p, info) = run_block(states, sub)
        pos.append(np.asarray(p)); infos.append(info)
        t_blocks.append(time.time() - t0)
        if log:
            log(f"    {name}: {b + block}/{n_samples} draws, {t_blocks[-1] / 60:.1f} min")
    return np.concatenate(pos, axis=1), infos, np.array(t_blocks)


def run_nuts(logdensity, u_init, key, *, n_warmup=500, n_samples=1000, block=100,
             target_acceptance=0.8, log=print):
    """Window-adapted NUTS, one chain per row of `u_init` (each with its own step size and
    diagonal mass matrix, measured best). Returns chains (C, N, D), diagnostics, timings."""
    import time
    import blackjax
    warm = blackjax.window_adaptation(blackjax.nuts, logdensity, target_acceptance_rate=target_acceptance)
    t0 = time.time()
    keys = jax.random.split(key, u_init.shape[0])
    states, params = jax.jit(jax.vmap(lambda k, u: warm.run(k, u, num_steps=n_warmup)[0]))(keys, u_init)
    jax.block_until_ready(states.position)
    t_warm = time.time() - t0
    if log:
        log(f"    NUTS warmup: {t_warm / 60:.1f} min, median step size {float(np.median(params['step_size'])):.3g}")

    def kernel(k, st_prm):
        st, prm = st_prm
        st, info = blackjax.nuts(logdensity, **prm).step(k, st)
        return (st, prm), info

    # each chain carries its own adapted (step size, mass matrix) alongside its state
    pos, infos, t_blocks = _sample_in_blocks(kernel, (states, params), jax.random.fold_in(key, 1),
                                             n_samples, block, 1, log, "NUTS", pos_fn=lambda c: c[0].position)
    acc = np.concatenate([np.asarray(i.acceptance_rate) for i in infos], axis=1)
    steps = np.concatenate([np.asarray(i.num_integration_steps) for i in infos], axis=1)
    div = np.concatenate([np.asarray(i.is_divergent) for i in infos], axis=1)
    return pos, dict(acceptance=float(acc.mean()), mean_steps=float(steps.mean()), divergent=int(div.sum()),
                     t_warmup=t_warm, t_blocks=t_blocks + t_warm)


def run_chees(logdensity, u_init, key, *, n_warmup=500, n_samples=1000, block=100, step_size=0.01,
              learning_rate=0.05, log=print):
    """ChEES-HMC: one trajectory length for the whole ensemble, adapted by gradient descent on the
    ChEES criterion -- the GPU-friendly alternative to NUTS's per-chain trees."""
    import time
    import blackjax
    import optax
    warm = blackjax.chees_adaptation(logdensity, num_chains=u_init.shape[0])
    key, k1, k2 = jax.random.split(key, 3)
    t0 = time.time()
    (last, params), _ = warm.run(k1, u_init, step_size=step_size, optim=optax.adam(learning_rate),
                                 num_steps=n_warmup)
    jax.block_until_ready(last.position)
    t_warm = time.time() - t0
    if log:
        log(f"    ChEES warmup: {t_warm / 60:.1f} min")
    kernel = blackjax.dynamic_hmc(logdensity, **params).step
    pos, infos, t_blocks = _sample_in_blocks(kernel, last, k2, n_samples, block, 1, log, "ChEES")
    acc = np.concatenate([np.asarray(i.acceptance_rate) for i in infos], axis=1)
    steps = np.concatenate([np.asarray(i.num_integration_steps) for i in infos], axis=1)
    return pos, dict(acceptance=float(acc.mean()), mean_steps=float(steps.mean()), t_warmup=t_warm,
                     t_blocks=t_blocks + t_warm)


def run_rmh(logdensity, u_init, key, *, n_rounds=8, round_steps=500, n_samples=2000, thin=10, block=100,
            log=print):
    """Random-walk Metropolis (blackjax normal_random_walk), the gradient-free MCMC baseline.

    Warmup in rounds: each round runs every chain `round_steps` steps, then the proposal is reset to
    (2.38^2 / d) times the covariance pooled over the chains' last positions and rescaled by the
    round's acceptance (towards ~0.23). Draws are thinned by `thin` (one likelihood per step).
    """
    import time
    import blackjax
    n_chains, dim = u_init.shape
    cov = np.eye(dim) * 0.01
    scale = 2.38 ** 2 / dim
    pos = jnp.asarray(u_init)
    t0 = time.time()
    for r in range(n_rounds):
        L = jnp.asarray(np.linalg.cholesky(scale * cov + 1e-12 * np.eye(dim)))
        alg = blackjax.normal_random_walk(logdensity, L)
        states = jax.vmap(alg.init)(pos)

        @jax.jit
        def run(st, k):
            def one(s, kk):
                s, info = alg.step(kk, s)
                return s, info.acceptance_rate
            keys = jax.random.split(k, n_chains)
            return jax.vmap(lambda s, kk: jax.lax.scan(one, s, jax.random.split(kk, round_steps)))(st, keys)
        key, sub = jax.random.split(key)
        states, acc = run(states, sub)
        pos = states.position
        a = float(np.mean(np.asarray(acc)))
        cov = np.cov(np.asarray(pos).T) if n_chains > 2 * dim else cov
        scale *= np.exp(a - 0.234)            # nudge the step towards the optimal acceptance
        if log:
            log(f"    RMH warmup round {r + 1}/{n_rounds}: acceptance {a:.3f}")
    t_warm = time.time() - t0
    L = jnp.asarray(np.linalg.cholesky(scale * cov + 1e-12 * np.eye(dim)))
    alg = blackjax.normal_random_walk(logdensity, L)
    pos_s, infos, t_blocks = _sample_in_blocks(alg.step, jax.vmap(alg.init)(pos), key, n_samples, block,
                                               thin, log, "RMH")
    acc = np.concatenate([np.asarray(i.acceptance_rate) for i in infos], axis=1)
    return pos_s, dict(acceptance=float(acc.mean()), thin=thin, t_warmup=t_warm, t_blocks=t_blocks + t_warm)


def run_smc(logprior_fn, loglike_fn, u_init, key, *, num_mcmc_steps=10, target_ess=0.7, step_size=0.1,
            max_iter=300, log=print):
    """SHARPy: adaptive tempered SMC from the prior with a NUTS mutation kernel and the diagonal mass
    matrix re-estimated from the particles at every tempering step (arXiv:2601.02336).
    Returns (particles, ln Z, number of tempering steps, wall time per step)."""
    import time
    import blackjax
    from blackjax.smc import resampling
    dim = u_init.shape[1]

    def build(imm):
        return blackjax.adaptive_tempered_smc(
            logprior_fn, loglike_fn, mcmc_step_fn=blackjax.nuts.build_kernel(), mcmc_init_fn=blackjax.nuts.init,
            mcmc_parameters=dict(step_size=jnp.array([step_size]), inverse_mass_matrix=imm[None, :]),
            resampling_fn=resampling.systematic, target_ess=target_ess, num_mcmc_steps=num_mcmc_steps)

    @jax.jit
    def step(rng, state, imm):
        return build(imm).step(rng, state)

    state = build(jnp.ones(dim)).init(jnp.asarray(u_init))
    logZ, n, t_steps, t0 = 0.0, 0, [], time.time()
    while float(state.tempering_param) < 1.0 and n < max_iter:
        imm = jnp.var(state.particles, axis=0)
        imm = jnp.where(imm > 0, imm, 1.0)
        key, sub = jax.random.split(key)
        state, info = step(sub, state, imm)
        logZ += float(info.log_likelihood_increment)
        n += 1
        t_steps.append(time.time() - t0)
        if log:
            log(f"    SMC step {n:3d}  beta {float(state.tempering_param):.4f}  ln Z so far {logZ:9.2f}  "
                f"{t_steps[-1] / 60:.1f} min")
    if float(state.tempering_param) < 1.0:
        raise RuntimeError(f"SMC stopped at beta = {float(state.tempering_param):.4f}: the posterior was not reached")
    return np.asarray(state.particles), logZ, n, np.array(t_steps)
