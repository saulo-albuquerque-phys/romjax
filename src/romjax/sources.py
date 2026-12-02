"""Waveform sources: theta -> {(l, m): r h_lm / M} in geometric units, one call per system.

Each backend wraps one model's own code as a black box, with each model's
conventions (units, phase reference, mode signs) measured and fixed here.
Model settings (integrator tolerances) are an explicit argument, so worker
processes receive them with their job instead of through the environment;
nothing is read from environment variables.

Every waveform is in geometric units: time in M, strain r h / M. Total mass
and distance enter the backends that need physical units (pySEOBNR, LAL) and
are divided back out exactly.
"""

from __future__ import annotations

import functools
from typing import Iterable, Sequence

import numpy as np

# Modes each model provides (m > 0; m < 0 by equatorial symmetry)
MODEL_MODES = {
    "NRHybSur3dq8": [(2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2), (3, 3), (4, 2), (4, 3), (4, 4), (5, 5)],
    # TEOBResumS-GIOTTO indexes modes by k = l(l-1)/2 + m - 2; this is the subset SEOBNRv5HM also has
    "TEOBResumS": [(2, 2), (2, 1), (3, 3), (3, 2), (4, 4), (4, 3), (5, 5)],
    "SEOBNRv5HM": [(2, 2), (2, 1), (3, 3), (3, 2), (4, 4), (4, 3), (5, 5)],
    # five modes: IMRPhenomTHM has no (3,2) and no (4,3)
    "IMRPhenomTHM": [(2, 2), (2, 1), (3, 3), (4, 4), (5, 5)],
}

# The modes a dataset carries by default: everything up to (5,5) the model has,
# in one order shared by the models that have the same set
DEFAULT_MODES = {
    "SEOBNRv5HM": [(2, 2), (2, 1), (3, 3), (3, 2), (4, 4), (4, 3), (5, 5)],
    "NRHybSur3dq8": [(2, 2), (2, 1), (3, 3), (3, 2), (4, 4), (4, 3), (5, 5)],
    "TEOBResumS": [(2, 2), (2, 1), (3, 3), (3, 2), (4, 4), (4, 3), (5, 5)],
    "IMRPhenomTHM": [(2, 2), (2, 1), (3, 3), (4, 4), (5, 5)],
}

# One box for every model: NRHybSur3dq8's training domain. The others are
# valid far beyond it (SEOBNRv5HM to q = 100, IMRPhenomTHM to q = 18), so
# widening is a deliberate choice that needs a bigger training set.
MODEL_DOMAIN = {m: dict(q_max=8.0, chi_max=0.8) for m in MODEL_MODES}

# The most accurate settings of each model's own code, the default for new
# datasets. Only the two ODE-based models have knobs:
#   SEOBNRv5HM: pySEOBNR's integrator at 1e-13 / 1e-14 instead of 1e-11 / 1e-12
#     removes the model's parameter-space jitter (2x lower emulator error, 31%
#     fewer basis elements, no measurable cost);
#   TEOBResumS: ode_abstol / ode_reltol at 1e-14 change the waveform but not its
#     roughness, which is the mode-attachment jumps -- set for consistency.
# IMRPhenomTHM (closed form) and NRHybSur3dq8 (a surrogate) have none.
BEST_SETTINGS = {
    "SEOBNRv5HM": dict(rtol_ode=1e-13, atol_ode=1e-14),
    "TEOBResumS": dict(ode_abstol=1e-14, ode_reltol=1e-14),
    "IMRPhenomTHM": {},
    "NRHybSur3dq8": {},
}

# Where each model pins its orbital phase: angle(h22) at the model's first
# sample is a (near-)constant of theta for all four, so the phase at the peak
# can be read there with no branch ambiguity. (gwsurrogate pins it at the first
# sample of an explicit time array, not at the peak: measured spread 0.000 rad.)
PHASE_REFERENCE = {m: "start" for m in MODEL_MODES}

MSUN_SEC = 4.925490947641267e-6   # G M_sun / c^3 [s]
MSUN_METER = 1476.6250382504726   # G M_sun / c^2 [m]
MPC_METER = 3.085677581491367e22

# reference mass and distance for the backends that work in physical units;
# both scale out exactly, 100 Msun keeps the start frequency where the
# integrators are happy
_REF_M_SUN = 100.0
_REF_D_MPC = 100.0
# padding around the requested window on an explicit time grid
_PEAK_PAD_M = 30.0


class SourceUnavailable(RuntimeError):
    pass


def check_domain(model, q, chi1z, chi2z):
    dom = MODEL_DOMAIN[model]
    if not (1.0 <= q <= dom["q_max"]):
        raise ValueError(f"{model}: q={q:.3f} outside [1, {dom['q_max']}]")
    for name, chi in (("chi1z", chi1z), ("chi2z", chi2z)):
        if abs(chi) > dom["chi_max"]:
            raise ValueError(f"{model}: |{name}|={abs(chi):.3f} > {dom['chi_max']}")


def supported_modes(model, requested: Iterable[Sequence[int]]):
    have = set(MODEL_MODES[model])
    req = [(int(lm[0]), int(lm[1])) for lm in requested]
    missing = [lm for lm in req if lm not in have]
    if missing:
        raise ValueError(f"{model} does not provide modes {missing}. Available: {sorted(have)}")
    return req


def _start_frequency(t_start_M):
    """M f_22 at which the (2,2) starts before t_start_M for every q in the box
    (leading-order chirp: at 5000 M before merger M f_22 is ~0.005 at q = 1)."""
    return float(min(0.0035 * (5000.0 / max(-t_start_M, 1000.0)) ** 0.375, 0.02))


# ---------------------------------------------------------------- gwsurrogate

@functools.lru_cache(maxsize=4)
def _load_gwsurrogate(model):
    try:
        import gwsurrogate
    except ImportError as exc:
        raise SourceUnavailable("gwsurrogate is not installed: pip install gwsurrogate") from exc
    return gwsurrogate.LoadSurrogate(model)


def _gwsurrogate(model, q, chi1z, chi2z, modes, dt_M, t_start_M, t_end_M, settings):
    """NRHybSur3dq8 on an explicit time grid. Never on its native grid: the
    hybrid reaches back to ~-5e8 M, billions of samples per mode."""
    sur = _load_gwsurrogate(model)
    lo, hi = t_start_M - _PEAK_PAD_M, t_end_M + _PEAK_PAD_M
    dom = getattr(getattr(sur, "_sur_dimless", None), "domain", None)
    if dom is not None:
        lo_dom, hi_dom = float(np.min(dom)), float(np.max(dom))
        if t_end_M > hi_dom:
            raise ValueError(f"{model}: t_end_M={t_end_M} is past the surrogate's domain ({hi_dom:.2f} M)")
        lo, hi = max(lo, lo_dom), min(hi, hi_dom)
    times = np.arange(lo, hi + dt_M, dt_M)
    times = times[times <= hi]                 # arange can overshoot; the domain is strict
    t, h, _ = sur(float(q), [0.0, 0.0, float(chi1z)], [0.0, 0.0, float(chi2z)], times=times,
                  f_low=0.0, mode_list=[tuple(m) for m in modes], units="dimensionless", **settings)
    return np.asarray(t, float), {tuple(k): np.asarray(v, complex) for k, v in h.items()}


# ------------------------------------------------------------------- pySEOBNR

def _pyseobnr(model, q, chi1z, chi2z, modes, dt_M, t_start_M, t_end_M, settings):
    """SEOBNRv5HM via pySEOBNR. `settings` go straight into its parameters
    (rtol_ode / atol_ode, postadiabatic, ...)."""
    try:
        from pyseobnr.generate_waveform import GenerateWaveform
    except ImportError as exc:
        raise SourceUnavailable("pySEOBNR is not installed: pip install pyseobnr") from exc
    M = _REF_M_SUN
    m_sec, m_m = M * MSUN_SEC, M * MSUN_METER
    params = dict(
        mass1=M * q / (1.0 + q), mass2=M / (1.0 + q),
        spin1x=0.0, spin1y=0.0, spin1z=float(chi1z), spin2x=0.0, spin2y=0.0, spin2z=float(chi2z),
        deltaT=dt_M * m_sec, f22_start=_start_frequency(t_start_M) / m_sec,
        phi_ref=0.0, distance=_REF_D_MPC, inclination=0.0,
        # pySEOBNR checks membership against a list of TUPLES; [2, 2] != (2, 2)
        approximant=model, ModeArray=[(int(m[0]), int(m[1])) for m in modes],
    )
    params.update(settings)
    t_s, hlm = GenerateWaveform(params).generate_td_modes()
    scale = (_REF_D_MPC * MPC_METER) / m_m      # strain at d -> r h / M
    return (np.asarray(t_s, float) / m_sec,
            {(int(l), int(m)): np.asarray(hlm[(int(l), int(m))], complex) * scale
             for l, m in modes if (int(l), int(m)) in hlm})


# ----------------------------------------------------------------- TEOBResumS

def teob_mode_index(l, m):
    """TEOBResumS indexes multipoles by k = l(l-1)/2 + m - 2."""
    return int(l * (l - 1) / 2 + m - 2)


def _teobresums(model, q, chi1z, chi2z, modes, dt_M, t_start_M, t_end_M, settings):
    """TEOBResumS-GIOTTO via EOBRun_module, in geometric units.

    Conventions measured against teobresums 4.4.1, not read off the docs:
    boolean options are the strings "yes"/"no" (integers segfault); the tidal
    parameters are LambdaAl2/LambdaBl2; in geometric units `initial_frequency`
    IS M f_22; the grid spacing is `dt_interp` (`srate_interp` is ignored and
    the grid silently stays at 0.5 M); multipoles come back as r h_lm / (M nu),
    multiplied back by nu here. h_lm = A e^{-i phi}, as gwsurrogate and LAL.
    """
    try:
        import EOBRun_module
    except ImportError as exc:
        raise SourceUnavailable("TEOBResumS is not installed: pip install teobresums "
                                "(needs GSL headers; on Debian/Colab: apt-get install libgsl-dev)") from exc
    nu = q / (1.0 + q) ** 2
    pars = {
        "M": 100.0, "q": float(q), "chi1": float(chi1z), "chi2": float(chi2z),
        "LambdaAl2": 0.0, "LambdaBl2": 0.0, "distance": 1.0, "inclination": 0.0,
        "domain": 0, "arg_out": "yes",
        "use_mode_lm": [teob_mode_index(l, m) for l, m in modes],
        "dt_interp": float(dt_M), "initial_frequency": _start_frequency(t_start_M),
        "use_geometric_units": "yes", "interp_uniform_grid": "yes", "output_hpc": "no",
    }
    pars.update(settings)
    out = EOBRun_module.EOBRunPy(pars)
    t, hlm = np.asarray(out[0], float), out[3]
    h = {}
    for l, m in modes:
        key = str(teob_mode_index(l, m))
        if key not in hlm:
            raise RuntimeError(f"TEOBResumS returned no multipole for ({l},{m}) [k={key}]")
        amp, phase = np.asarray(hlm[key][0], float), np.asarray(hlm[key][1], float)
        h[(int(l), int(m))] = nu * amp * np.exp(-1j * phase)
    return t, h


# --------------------------------------------------------------- lalsimulation

def _lalsim(model, q, chi1z, chi2z, modes, dt_M, t_start_M, t_end_M, settings):
    """IMRPhenomTHM (or any SimInspiralChooseTDModes approximant).

    Measured against lalsimulation 6.2.1: h_lm = A e^{-i phi}; |r h_22 / M|
    peaks at 0.2864 for q = 3 (NRSur 0.2863), no normalisation; the phase is
    set by phiRef at f_ref = f_min, so angle(h22[0]) is exactly 0 for every
    theta. `settings` are inserted into the LAL dict as REAL8 by name
    (SimInspiralWaveformParamsInsert<name>).
    """
    try:
        import lal
        import lalsimulation as ls
    except ImportError as exc:
        raise SourceUnavailable("lalsimulation is not installed: pip install lalsuite") from exc
    M = _REF_M_SUN
    m_sec, m_m = M * lal.MTSUN_SI, M * lal.MRSUN_SI
    r_m = _REF_D_MPC * 1e6 * lal.PC_SI
    f_min = _start_frequency(t_start_M) / m_sec
    params = lal.CreateDict()
    ma = ls.SimInspiralCreateModeArray()
    for l, m in modes:
        ls.SimInspiralModeArrayActivateMode(ma, int(l), int(m))
        ls.SimInspiralModeArrayActivateMode(ma, int(l), -int(m))
    ls.SimInspiralWaveformParamsInsertModeArray(params, ma)
    for k, v in settings.items():
        getattr(ls, f"SimInspiralWaveformParamsInsert{k}")(params, v)
    hlms = ls.SimInspiralChooseTDModes(
        0.0, dt_M * m_sec, M * q / (1.0 + q) * lal.MSUN_SI, M / (1.0 + q) * lal.MSUN_SI,
        0.0, 0.0, float(chi1z), 0.0, 0.0, float(chi2z), f_min, f_min, r_m, params,
        max(int(l) for l, _ in modes), ls.SimInspiralGetApproximantFromString(model))
    scale = r_m / m_m
    h, t = {}, None
    for l, m in modes:
        series = ls.SphHarmTimeSeriesGetMode(hlms, int(l), int(m))
        if series is None:
            raise RuntimeError(f"{model} returned no ({l},{m}) mode")
        if t is None:
            t = (float(series.epoch) + np.arange(series.data.length) * series.deltaT) / m_sec
        h[(int(l), int(m))] = np.asarray(series.data.data, complex) * scale
    return t, h


BACKENDS = {"gwsurrogate": _gwsurrogate, "pyseobnr": _pyseobnr, "teobresums": _teobresums,
            "lalsim": _lalsim}


def default_backend(model):
    if model.startswith("SEOBNR"):
        return "pyseobnr"
    if model.startswith("TEOBResumS"):
        return "teobresums"
    if model.startswith("IMRPhenom"):
        return "lalsim"
    return "gwsurrogate"


def generate(model, q, chi1z, chi2z, modes, dt_M, t_start_M, t_end_M, settings=None):
    """The model's raw output: (t / M, {(l, m): r h_lm / M}), untrimmed, so the
    first sample is the model's own phase-reference point."""
    check_domain(model, q, chi1z, chi2z)
    modes = supported_modes(model, modes)
    return BACKENDS[default_backend(model)](model, q, chi1z, chi2z, modes, dt_M, t_start_M, t_end_M,
                                            dict(settings or {}))


def parse_settings(raw: str) -> dict:
    """"rtol_ode=1e-13,atol_ode=1e-14" -> dict, values as float / int / bool where they look like one."""
    out: dict = {}
    for item in filter(None, (s.strip() for s in raw.split(","))):
        k, _, v = item.partition("=")
        k, v = k.strip(), v.strip()
        if v.lower() in ("true", "false"):
            out[k] = v.lower() == "true"
        else:
            try:
                out[k] = float(v) if ("." in v or "e" in v.lower()) else int(v)
            except ValueError:
                out[k] = v
    return out


def format_settings(s: dict) -> str:
    return ",".join(f"{k}={v!r}" if isinstance(v, str) else f"{k}={v:g}" if isinstance(v, float)
                    else f"{k}={v}" for k, v in s.items())
