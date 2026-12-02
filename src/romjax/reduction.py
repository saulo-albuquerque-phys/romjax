"""Reduction: training rows (N, Nt) -> an orthonormal basis (n, Nt).

Every reducer returns an orthonormal basis in the plain L2 product on the
grid, so projection (`basis @ row`) and everything after it is shared and a
comparison between reducers changes nothing else.

  GreedyGS (default): the greedy reduced basis of Field et al. 2014 --
      repeatedly add the worst-represented training row, Gram-Schmidt it
      against the basis, stop when the worst residual^2 < tol. The basis is
      spanned by actual training waveforms and its tolerance bounds the
      worst-case training error.
  PCA: the leading right singular vectors of the (optionally centred) rows,
      truncated at n components or at the same worst-row tolerance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


class Reducer(Protocol):
    name: str

    def fit(self, rows: np.ndarray, w=None, log=print, tag: str = "") -> np.ndarray:
        """(N, Nt) float rows -> (n, Nt) basis, orthonormal in sum_k a_k b_k w_k
        (w = quadrature weights of the samples; None = ones)."""
        ...


def greedy_basis(rows, tol, w=None):
    """Modified Gram-Schmidt greedy RB in the weighted inner product sum_k a_k b_k w_k.

    Rows are normalised first. Returns the basis E (n, Nt), the indices of the
    selected rows, and the greedy error history (worst residual^2 per step).
    """
    # The arithmetic (operand order, numpy's row-wise pairwise sums) is kept
    # fixed ON PURPOSE (it makes builds reproducible): after normalisation every
    # row has residual^2 = 1, so the first pick -- and with it the whole basis --
    # is decided by the last bit of rounding. einsum/BLAS sums pick different
    # waveforms and give bases of slightly different size from the same rows.
    rows = np.asarray(rows, dtype=float)
    w = np.ones(rows.shape[1]) if w is None else w
    norms = np.sqrt(np.sum(rows * rows * w, axis=1))
    resid = rows / norms[:, None]
    basis, picked, errs = [], [], []
    while True:
        r2 = np.sum(resid * resid * w, axis=1)
        k = int(np.argmax(r2))
        errs.append(float(r2[k]))
        if r2[k] < tol:
            break
        e = resid[k] / np.sqrt(r2[k])
        basis.append(e)
        picked.append(k)
        proj = np.sum(e * resid * w, axis=1)
        resid -= proj[:, None] * e[None, :]
    return np.array(basis), picked, errs


@dataclass(frozen=True)
class GreedyGS:
    tol: float = 1e-12
    name: str = "greedy"

    def fit(self, rows, w=None, log=print, tag=""):
        E, _, errs = greedy_basis(rows, self.tol, w)
        if log:
            log(f"    basis {tag:6s}: {len(E):4d} elements  (final residual^2 {errs[-1]:.1e})")
        return E


@dataclass(frozen=True)
class PCA:
    """Truncated SVD basis. Exactly one of `n` (fixed size) or `tol` (stop when
    every normalised training row is represented to residual^2 < tol, the
    greedy criterion) is used; `n` wins if both are given. `n` may be a dict
    {target name: size}, e.g. the greedy basis sizes for a matched-cost test."""
    n: int | dict | None = None
    tol: float | None = 1e-12
    name: str = "pca"

    def fit(self, rows, w=None, log=print, tag=""):
        # weighted product: an SVD of rows * sqrt(w), basis mapped back by 1/sqrt(w)
        sw = np.ones(rows.shape[1]) if w is None else np.sqrt(w)
        rows = np.asarray(rows, dtype=float) * sw
        X = rows / np.linalg.norm(rows, axis=1, keepdims=True)
        _, s, Vt = np.linalg.svd(X, full_matrices=False)
        n = self.n.get(tag) if isinstance(self.n, dict) else self.n
        if n is not None:
            k = min(n, len(s))
        else:
            # smallest k with max_i ||x_i - P_k x_i||^2 < tol; residual^2 of every
            # row is 1 - sum_{j<k} (x_i . v_j)^2, accumulated column by column
            C = X @ Vt.T
            worst = (1.0 - np.cumsum(C ** 2, axis=1)).max(axis=0)
            ok = np.nonzero(worst < self.tol)[0]
            k = int(ok[0]) + 1 if len(ok) else len(s)
        if log:
            log(f"    basis {tag:6s}: {k:4d} PCs")
        return Vt[:k] / sw
