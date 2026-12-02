"""The surrogate: theta -> all modes on the grid, in pure JAX.

    theta -> fit coordinates -> standardise -> regressor.predict
          -> de-standardise -> coefficients -> basis @ coefficients (per target)
          -> representation.slow_parts -> modes

Static configuration plus jnp arrays: jit, vmap and grad go through every
method that takes (q, chi1, chi2).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace

import jax.numpy as jnp
import numpy as np

from romjax.coords import varma_coordinates, symmetric_mass_ratio
from romjax.grid import TimeGrid
from romjax.regression import predict_fn
from romjax.representation import CoorbitalAmpPhase, representation_from_record

FORMAT_VERSION = 1


@dataclass(frozen=True)
class Surrogate:
    grid: TimeGrid
    modes: tuple                 # ((2,2), (2,1), ...) in storage order
    names: tuple                 # target names in the order the regressor outputs them
    bases: dict                  # name -> (n_i, Nt) jnp
    offsets: tuple               # (start, stop) into the regressor output per name
    x_mean: jnp.ndarray
    x_std: jnp.ndarray
    y_mean: jnp.ndarray
    y_std: jnp.ndarray
    regressor: str               # key in regression.REGRESSORS
    params: dict                 # the regressor's params pytree
    representation: object = field(default_factory=CoorbitalAmpPhase)
    ref_angle: float = np.nan    # NaN: the dataset was aligned at generation
    provenance: str = ""
    config: dict = field(default_factory=dict)   # the build configuration, for the record

    # ---- evaluation ------------------------------------------------------

    @property
    def t(self):
        return jnp.asarray(self.grid.t)

    def coefficients(self, q, chi1, chi2):
        x = (varma_coordinates(q, chi1, chi2) - self.x_mean) / self.x_std
        return predict_fn(self.regressor)(self.params, x) * self.y_std + self.y_mean

    def targets(self, q, chi1, chi2):
        """Reconstructed target functions on the grid, {name: (Nt,)}."""
        y = self.coefficients(q, chi1, chi2)
        return {n: y[a:b] @ self.bases[n] for n, (a, b) in zip(self.names, self.offsets)}

    def slow_parts(self, q, chi1, chi2):
        """(A_22, Phi_22, {(l,m): c_lm}) on the grid: what a likelihood resamples."""
        return self.representation.slow_parts(self.targets(q, chi1, chi2), self.modes,
                                              symmetric_mass_ratio(q), self.t)

    def modes_td(self, q, chi1, chi2):
        """Inertial-frame modes {(l,m): (Nt,) complex}, r h / M, peak at t = 0."""
        return self.representation.modes_from_slow(*self.slow_parts(q, chi1, chi2))

    def amp_phase(self, q, chi1, chi2):
        """(A_22(t), Phi_22(t))."""
        a, p, _ = self.slow_parts(q, chi1, chi2)
        return a, p

    def restricted(self, modes):
        """The same surrogate assembling only `modes` (the regression still
        predicts every coefficient)."""
        return replace(self, modes=tuple(tuple(m) for m in modes))

    @property
    def n_coefficients(self):
        return int(self.offsets[-1][1])

    def describe(self):
        centres = self.params["centers"].shape[0] if "centers" in self.params else "-"
        return (f"{len(self.modes)} modes, {self.n_coefficients} coefficients, regressor "
                f"{self.regressor} ({centres} centres) | {self.provenance or 'provenance not recorded'}")

    # ---- persistence -----------------------------------------------------

    def save(self, path):
        flat = {f"basis_{n}": np.asarray(self.bases[n]) for n in self.names}
        flat.update({f"reg_{k}": np.asarray(v) for k, v in self.params.items()})
        np.savez(path, format="romjax", version=FORMAT_VERSION,
                 grid=json.dumps(self.grid.as_dict()), modes=np.array(self.modes, dtype=np.int32),
                 names=np.array(self.names), offsets=np.array(self.offsets, dtype=np.int64),
                 x_mean=np.asarray(self.x_mean), x_std=np.asarray(self.x_std),
                 y_mean=np.asarray(self.y_mean), y_std=np.asarray(self.y_std),
                 regressor=self.regressor, representation=json.dumps(asdict(self.representation)),
                 ref_angle=float(self.ref_angle), provenance=self.provenance,
                 config=json.dumps(self.config), **flat)

    @classmethod
    def load(cls, path):
        def _representation(stored):
            # romjax files before the representation became configurable stored its bare name
            if not stored.startswith("{"):
                return representation_from_record({"name": stored})
            return representation_from_record(json.loads(stored))

        """A romjax file, or a file in the first layout, `HMEmulator` (default grid,
        with the TPS RBF and the co-orbital representation)."""
        d = np.load(path, allow_pickle=False)
        names = tuple(str(n) for n in d["names"])
        legacy = "format" not in d.files
        pfx = "rbf_" if legacy else "reg_"
        if legacy:
            # that layout stores taper = ones: its targets were tapered at build time
            assert np.allclose(d["taper"], 1.0), "HMEmulator file with a non-trivial evaluation taper"
            grid = TimeGrid()
            assert np.array_equal(np.asarray(d["t_grid"]), grid.t), "HMEmulator file on a non-default grid"
        else:
            grid = TimeGrid(**json.loads(str(d["grid"])))
        return cls(grid=grid, modes=tuple(tuple(int(v) for v in m) for m in d["modes"]), names=names,
                   bases={n: jnp.asarray(d[f"basis_{n}"]) for n in names},
                   offsets=tuple(tuple(int(v) for v in o) for o in d["offsets"]),
                   x_mean=jnp.asarray(d["x_mean"]), x_std=jnp.asarray(d["x_std"]),
                   y_mean=jnp.asarray(d["y_mean"]), y_std=jnp.asarray(d["y_std"]),
                   regressor="tps" if legacy else str(d["regressor"]),
                   params={k[len(pfx):]: jnp.asarray(d[k]) for k in d.files if k.startswith(pfx)},
                   representation=CoorbitalAmpPhase() if legacy
                   else _representation(str(d["representation"])),
                   ref_angle=float(d["ref_angle"]) if "ref_angle" in d.files else np.nan,
                   provenance=str(d["provenance"]) if "provenance" in d.files else "",
                   config={} if legacy else json.loads(str(d["config"])))
