"""A romjax surrogate as a jim waveform (jimgw 0.6.1 / ripplegw).

jim's likelihoods call a frequency-domain waveform as ``wf(frequencies, params)`` and expect
``{"p": h_plus(f), "c": h_cross(f)}`` for a source whose peak is at t = 0; the detector response then
shifts it to the trigger time plus ``t_c``. `RomjaxWaveform` builds exactly that from a surrogate,
with the same pieces as romjax.likelihood_onefft (and the bilby check, scripts/check_likelihood_bilby.py):
the modes summed in the time domain into the real h_plus, h_cross at phase_c and iota, and one FFT
of h_plus + i h_cross split into the two by conjugate symmetry (likelihood_onefft.polarisations_td,
polarisations_fd), at 1 Mpc, re-referenced to a peak at t = 0, divided by d_L.

Parameters, in jim/ripple's names: M_c (detector-frame chirp mass, Msun), eta, s1_z, s2_z (the
heavier body first), d_L (Mpc), phase_c, iota. The time grid is the data segment's (its duration and
sampling rate), with the template's peak placed at `t_peak` seconds into it, where the signal is.

With higher modes phase_c cannot be marginalised analytically, so in jim it is sampled (as bilby does).
Needs ripplegw (and jimgw to use it); nothing else in romjax imports this module.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from ripplegw.interfaces import FrequencyDomainWaveform

from romjax.likelihood_onefft import polarisations_fd, polarisations_td


class _Segment(NamedTuple):
    """The three attributes of NetworkData that likelihood_onefft.polarisations_td/_fd read."""
    times: jnp.ndarray
    dt: float
    t_ref: float


def component_parameters(M_c, eta):
    """(total mass, q >= 1) from (chirp mass, symmetric mass ratio)."""
    eta = jnp.minimum(eta, 0.25)
    mtot = M_c / eta ** 0.6
    q = (1.0 - 2.0 * eta + jnp.sqrt(jnp.maximum(1.0 - 4.0 * eta, 0.0))) / (2.0 * eta)
    return mtot, q


class RomjaxWaveform(FrequencyDomainWaveform):
    """`sur` as a ripple/jim frequency-domain waveform on a segment of `duration` s at `sampling_frequency` Hz."""

    waveform_metadata = {"domain": "FD", "source": "romjax surrogate"}

    def __init__(self, sur, duration, sampling_frequency, t_peak):
        super().__init__()
        n = int(round(duration * sampling_frequency))
        dt = 1.0 / sampling_frequency
        self.sur, self.df = sur, 1.0 / duration
        self.segment = _Segment(times=jnp.arange(n) * dt, dt=dt, t_ref=float(t_peak))
        self.f_full = jnp.asarray(np.fft.rfftfreq(n, d=dt))

    @property
    def parameter_names(self):
        return ("M_c", "eta", "s1_z", "s2_z", "d_L", "phase_c", "iota")

    def __call__(self, frequency, params):
        mtot, q = component_parameters(params["M_c"], params["eta"])
        hp, hx = polarisations_td(self.sur, self.segment, mtot, q, params["s1_z"], params["s2_z"],
                                  jnp.cos(params["iota"]), params["phase_c"])
        Hp, Hx = polarisations_fd(hp, hx, self.segment)
        # the peak sits t_peak into the segment: move it to t = 0, as jim expects
        shift = jnp.exp(2j * jnp.pi * self.f_full * self.segment.t_ref) / params["d_L"]
        k = jnp.round(frequency / self.df).astype(jnp.int32)
        return {"p": (Hp * shift)[k], "c": (Hx * shift)[k]}
