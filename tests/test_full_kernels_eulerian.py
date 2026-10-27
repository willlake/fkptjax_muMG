"""Full (per-triangle) P13 kernels against an independent Eulerian SPT solve.

The reference integrates the Eulerian fluid equations with scale-dependent
mu(k, a) (no screening, no nonlinear Poisson terms), written from scratch:

    delta' - Theta = int alpha(k1, k2) Theta(k1) delta(k2)
    Theta' + (2 + dlnH/dlna) Theta - (3/2) Om(a) mu(k) delta = int beta(k1, k2) Theta(k1) Theta(k2)

with ' = d/dln a and Theta = -div v/(aH). Only fkptjax's background and mu
functions are reused. F3(k, q, -q) is averaged over the two loop-leg splits
(the k-leg split has k23 = 0 and vanishes by mass and momentum conservation).
"""

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.integrate import solve_ivp

from fkptjax import MG_kernels, mg_jax
from fkptjax.calculate_jax import r_loop_kernels
from fkptjax.jax_ode import kernel_constants_jax

OM, Z = 0.31, 0.5
XNOW = np.log(0.02)
XSTOP = np.log(1.0 / (1.0 + Z))
KS = np.array([0.02, 0.1])
RS = np.array([0.3, 1.0, 3.0, 30.0])
NX = 16


def _funcs(P):
    f1 = jax.jit(lambda e: mg_jax.f1(e, P))
    fr = jax.jit(lambda e: mg_jax.friction(e, P))
    mu = jax.jit(lambda e, k: mg_jax.mu(e, k, P))
    return f1, fr, mu


def _linear_f(P, k):
    f1, fr, mu = _funcs(P)

    def rhs(e, y):
        D, dD = np.split(y, 2)
        return np.concatenate([dD, float(f1(e)) * np.asarray(mu(e, k)) * D - float(fr(e)) * dD])

    a0 = np.exp(XNOW)
    sol = solve_ivp(rhs, (XNOW, XSTOP), np.full(2 * k.size, a0), method="DOP853", rtol=1e-11, atol=1e-30)
    D, dD = np.split(sol.y[:, -1], 2)
    return dD / D


def _dot(a, b):
    return np.einsum("...i,...i", a, b)


def _alpha(k1, k2):
    return _dot(k1 + k2, k1) / _dot(k1, k1)


def _beta(k1, k2):
    k12 = k1 + k2
    return _dot(k12, k12) * _dot(k1, k2) / (2.0 * _dot(k1, k1) * _dot(k2, k2))


def _eulerian(P, k, q, x):
    """Theta-normalized F3(k, q, -q) / (Dk Dq^2) and G3(k, q, -q) / (Dk Dq^2)."""
    f1, fr, mu = _funcs(P)
    zero = np.zeros_like(k)
    kv = np.stack([zero, zero, k], -1)
    qv = np.stack([q * np.sqrt(1.0 - x * x), zero, q * x], -1)
    kp, km = np.linalg.norm(kv + qv, axis=-1), np.linalg.norm(kv - qv, axis=-1)
    aP1, aP2, bP = _alpha(kv, qv), _alpha(qv, kv), _beta(kv, qv)
    aM1, aM2, bM = _alpha(kv, -qv), _alpha(-qv, kv), _beta(kv, -qv)
    aA1, aA2, bA = _alpha(qv, kv - qv), _alpha(kv - qv, qv), _beta(qv, kv - qv)
    aB1, aB2, bB = _alpha(-qv, kv + qv), _alpha(kv + qv, -qv), _beta(-qv, kv + qv)

    def rhs(e, y):
        Dk, dDk, Dq, dDq, Fp, Gp, Fm, Gm, F3, G3 = y.reshape(10, -1)
        f, frv = float(f1(e)), float(fr(e))
        muk, muq, mup, mum = (np.asarray(mu(e, kk)) for kk in (k, q, kp, km))
        sF3 = (aA1 * dDq * Fm + aA2 * Gm * Dq + aB1 * dDq * Fp + aB2 * Gp * Dq) / 3.0
        sG3 = 2.0 * (bA * dDq * Gm + bB * dDq * Gp) / 3.0
        return np.concatenate([
            dDk, f * muk * Dk - frv * dDk, dDq, f * muq * Dq - frv * dDq,
            Gp + 0.5 * (aP1 * dDk * Dq + aP2 * dDq * Dk), -frv * Gp + f * mup * Fp + bP * dDk * dDq,
            Gm + 0.5 * (aM1 * dDk * Dq + aM2 * dDq * Dk), -frv * Gm + f * mum * Fm + bM * dDk * dDq,
            G3 + sF3, -frv * G3 + f * muk * F3 + sG3])

    # Start deep in matter domination with zero 2nd/3rd order: the transient is ~ a_e/a.
    xe = np.log(1e-6)
    a0 = np.exp(xe)
    y0 = np.concatenate([np.full(4 * k.size, a0), np.zeros(6 * k.size)])
    sol = solve_ivp(rhs, (xe, XSTOP), y0, method="DOP853", rtol=1e-11, atol=1e-30)
    Dk, dDk, Dq, dDq, Fp, Gp, Fm, Gm, F3, G3 = sol.y[:, -1].reshape(10, -1)
    return F3 / (Dk * Dq * Dq), G3 / (Dk * Dq * Dq)


@pytest.mark.parametrize("model", [
    dict(kind=mg_jax.LCDM),
    dict(kind=mg_jax.HS, fR0_HS=-1e-5, n_HS=1.0),
    dict(kind=mg_jax.HS, fR0_HS=-1e-4, n_HS=1.0),
])
def test_full_p13_kernels_match_eulerian(model):
    P = mg_jax.pack_constants_jnp(OM, 1.0 - OM, **model)
    xg, wg = leggauss(NX)
    K, R, X = np.meshgrid(KS, RS, xg, indexing="ij")
    K, Q, X = K.ravel(), (R * K).ravel(), X.ravel()
    km = np.sqrt(K * K + Q * Q - 2.0 * K * Q * X)
    f0 = _linear_f(P, np.array([1e-4]))[0]
    fk, fq, fkm = (_linear_f(P, a) / f0 for a in (K, Q, km))

    A_fused, Ap_fused, CFD3, CFD3p = (np.asarray(v) for v in MG_kernels.D2_D3_fused_grid(
        X, K, Q, P, float(XNOW), float(XSTOP), f0, solver="adaptive"))
    F3K, G3K = r_loop_kernels(A_fused, Ap_fused / f0, 5.0 / 21.0 * CFD3, 5.0 / 21.0 * CFD3p,
                              fk, fq, fkm, Q / K, X, True)
    FE, GE = _eulerian(P, K, Q, X)

    shape = (KS.size, RS.size, NX)
    angint = lambda v: (np.asarray(v).reshape(shape) * wg).sum(-1)  # noqa: E731
    np.testing.assert_allclose(angint(F3K), angint(FE), rtol=1e-4)
    np.testing.assert_allclose(angint(G3K), angint(GE) / f0, rtol=1e-4)


@pytest.mark.parametrize("z", [0.0, 1.0, 3.0])
def test_eds_kernel_constants_are_one(z):
    """In EdS the large-scale-limit kernel constants are exactly A = CFD3 = CFD3' = 1."""
    P = mg_jax.pack_constants_jnp(1.0, 0.0, kind=mg_jax.LCDM)
    KA, KAp, KR1, KR1p = kernel_constants_jax(1.0, P, float(XNOW), float(np.log(1.0 / (1.0 + z))),
                                              solver="adaptive")
    np.testing.assert_allclose([float(KA), float(KR1), float(KR1p)], 1.0, atol=1e-7)


def test_transverse_source_vanishes_in_large_scale_limit():
    """S3T is zero at x = 0 and for scale-independent growth, so fkPT constants are unchanged."""
    P = mg_jax.pack_constants_jnp(OM, 1.0 - OM, kind=mg_jax.HS, fR0_HS=-1e-5, n_HS=1.0)
    assert float(mg_jax.S3T(-0.5, 0.0, 0.1, 0.3, 0.6, 0.5, 0.6, 0.4, P)) == 0.0
    P_lcdm = mg_jax.pack_constants_jnp(OM, 1.0 - OM, kind=mg_jax.LCDM)
    assert float(mg_jax.S3T(-0.5, 0.4, 0.1, 0.3, 0.6, 0.5, 0.6, 0.5, P_lcdm)) == 0.0
