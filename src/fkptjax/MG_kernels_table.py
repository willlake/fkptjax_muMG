"""
MG_kernels_table.py
-------------------
The second-order kernels A(kf, k1, k2), B(kf, k1, k2) of :mod:`fkptjax.MG_kernels` and their eta-derivatives at any
number of triangles from one small table (2026-12-23), for a model whose mu(k, eta) is smooth in k.

:func:`fkptjax.MG_kernels.A_B_grid` solves one ODE a triangle. A bispectrum with the Alcock-Paczynski distortion has
about 23 000 triangles a call (every angular node of every pair of legs is a triangle of its own, three cyclic terms
each), and those solves are all of what an emulated power spectrum + bispectrum likelihood costs (30 ms a point and a
tracer on an A100, measured on the non-minimal Yukawa model; the power spectrum alone takes under 0.1 ms).

The sources of ``secondOrderAB`` are linear in two geometric factors. With g1 = x k1 / k2, g2 = x k2 / k1 and x the
cosine between the two input legs,

    S2a + S2FL = f1 [mu(kf) + g1 (mu(kf) - mu(k1)) + g2 (mu(kf) - mu(k2))],
    S2b        = f1 [mu(k1) + mu(k2) - mu(kf)],

and both equations have the same operator, d^2/d eta^2 + friction d/d eta - f1 mu(kf), and the same start. So

    D_A = E0 + g1 E1 + g2 E2,        D_B = E0 - E1 - E2,

where E0, E1, E2 solve that operator with the sources f1 mu(kf) D(k1) D(k2), f1 (mu(kf) - mu(k1)) D(k1) D(k2) and
f1 (mu(kf) - mu(k2)) D(k1) D(k2), E0 starting on the EdS growing mode and E1, E2 at zero. E0, E1, E2 know the three legs
through mu alone: the geometry of the triangle is all in g1, g2, which are applied afterwards, exactly. (So the table
is also free of the divergence that an interpolation of A itself meets at leg triples that are no triangle: see
:mod:`fkptjax.ab_ingredients`.)

When mu depends on k through a smooth step, mu = mu_0(eta) + mu_1(eta) k^2 / (k^2 + k_star(eta)^2) say, it is an
analytic function of s = k^2 / (k^2 + k_p^2) on the closed interval [0, 1] for any pivot k_p of the order of k_star
(its only singularity, s = r / (r - 1) with r = (k_star / k_p)^2, is outside). Then E_i / (D(k1) D(k2)) are analytic on
the unit cube in (s_f, s_1, s_2), which holds every leg from 0 to infinity, and Chebyshev interpolation on n nodes an
axis converges geometrically: n^3 solves serve every triangle. Measured on the non-minimal Yukawa model (strengths up
to 10, kappa_0 from 30 to 600, z from 0.3 to 1.3; 70 000 triangles with legs from 0.0014 to 0.74 h/Mpc, the AP
distortion up to 30%), largest error of A, B, A', B' against ``A_B_grid`` with the same RK4: n = 8, 7e-6; n = 10,
9e-7; n = 12, 1e-7 (the pivot at k_star today).

Not for a mu that is a sharp step in k (PHENOM/binning) or that has a pole: the convergence above is that of a
function analytic in s. A caller should check a new model against ``A_B_grid`` before using the table.
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from . import mg_jax as bj
from .MG_kernels import _solve_rk4_generic, _N_STEPS


def _reduced_rhs(eta, y, kf, k1, k2, P):
    """RHS for ``y = [Dk1, Dk1', Dk2, Dk2', E0, E0', E1, E1', E2, E2']`` (module docstring)."""
    f1 = bj.f1(eta, P)
    fr = bj.friction(eta, P)
    mu_1, mu_2, mu_f = bj.mu(eta, k1, P), bj.mu(eta, k2, P), bj.mu(eta, kf, P)
    dd = y[0] * y[2]
    return jnp.stack([
        y[1], f1 * mu_1 * y[0] - fr * y[1],
        y[3], f1 * mu_2 * y[2] - fr * y[3],
        y[5], f1 * mu_f * y[4] - fr * y[5] + f1 * mu_f * dd,
        y[7], f1 * mu_f * y[6] - fr * y[7] + f1 * (mu_f - mu_1) * dd,
        y[9], f1 * mu_f * y[8] - fr * y[9] + f1 * (mu_f - mu_2) * dd,
    ])


def _solve_reduced(kf, k1, k2, P, xnow, xstop, n_steps):
    """``(a0, a1, a2, a0', a1', a2')`` of one triple: E_i over C = (3/7) D(k1) D(k2) and their eta-derivatives, the
    normalization of :func:`fkptjax.MG_kernels.A_B_grid`. Same start as ``_solve_AB``."""
    e0 = jnp.exp(xnow)
    zero = jnp.zeros_like(e0)
    y0 = jnp.stack([e0, e0, e0, e0, 3.0 * e0 * e0 / 7.0, 6.0 * e0 * e0 / 7.0, zero, zero, zero, zero])
    y = _solve_rk4_generic(lambda t, y: _reduced_rhs(t, y, kf, k1, k2, P), y0, xnow, xstop, n_steps)
    C = (3.0 / 7.0) * y[0] * y[2]
    Cp = (3.0 / 7.0) * (y[1] * y[2] + y[0] * y[3])
    E, Ep = y[4::2], y[5::2]
    return jnp.concatenate([E / C, Ep / C - E * Cp / (C * C)])


def _nodes(n):
    """Chebyshev nodes of the first kind on [-1, 1] and the matrix from values at them to coefficients."""
    z = np.cos(np.pi * (2.0 * np.arange(n) + 1.0) / (2.0 * n))
    return z, np.linalg.inv(np.polynomial.chebyshev.chebvander(z, n - 1))


def _basis(z, n):
    """T_0 ... T_{n-1} at ``z``, last axis (the recurrence: no arccos, so the gradient is finite at the ends)."""
    terms = [jnp.ones_like(z), z]
    for _ in range(2, n):
        terms.append(2.0 * z * terms[-1] - terms[-2])
    return jnp.stack(terms[:n], axis=-1)


def _s_of(k, k_pivot):
    k2 = k * k
    return k2 / (k2 + k_pivot * k_pivot)


def A_B_table(P, xnow, xstop, k_pivot, n=10, n_steps=_N_STEPS):
    """Chebyshev coefficients, shape ``(n, n, n, 6)``, of ``(a0, a1, a2, a0', a1', a2')`` in
    ``(2 s_f - 1, 2 s_1 - 1, 2 s_2 - 1)`` with ``s = k^2 / (k^2 + k_pivot^2)``: n^3 solves of the reduced system.

    ``k_pivot``: the scale where mu(k) turns, in the units of the legs (for an EFT-of-DE source, sqrt(D0 / N3) today).
    ``n`` and ``n_steps`` are static; everything else may be traced.
    """
    n = int(n)
    z, to_coeffs = _nodes(n)
    s = 0.5 * (z + 1.0)
    k = k_pivot * jnp.asarray(np.sqrt(s / (1.0 - s)))
    kf, k1, k2 = (a.reshape(-1) for a in jnp.meshgrid(k, k, k, indexing='ij'))
    solve = jax.vmap(lambda kf_, k1_, k2_: _solve_reduced(kf_, k1_, k2_, P, xnow, xstop, n_steps))
    values = solve(kf, k1, k2).reshape(n, n, n, 6)
    to_coeffs = jnp.asarray(to_coeffs)
    return jnp.einsum('ai,bj,cl,ijlf->abcf', to_coeffs, to_coeffs, to_coeffs, values)


def _evaluate(coeffs, k_pivot, kf, k1, k2):
    """``(a0, a1, a2, a0', a1', a2')`` (last axis) at broadcastable legs, without broadcasting them first: the table is
    contracted with the basis of the leg that has the fewest elements, then with the next, then with the largest. In a
    bispectrum one leg of each cyclic term depends on the pair and on one angle only (k1 of the pair times its AP
    factor: 1296 values where the other two legs have 82 944), and the cost is then 600 operations a triangle in place
    of 6000, with no array larger than triangles x 6 n."""
    n = coeffs.shape[0]
    legs = [jnp.asarray(k, dtype=jnp.float64) for k in (kf, k1, k2)]
    shape = jnp.broadcast_shapes(*(k.shape for k in legs))
    ndim = len(shape)
    legs = [k.reshape((1,) * (ndim - k.ndim) + k.shape) for k in legs]
    order = sorted(range(3), key=lambda i: legs[i].size)                    # static: sizes are known when tracing
    bases = [_basis(2.0 * _s_of(legs[i], k_pivot) - 1.0, n) for i in order]
    table = jnp.transpose(coeffs, tuple(order) + (3,))                      # axes: smallest leg, middle, largest, field
    total = int(np.prod(shape)) if ndim else 1
    if legs[order[0]].size * n * 6 <= total * 16:
        # (smallest..., n) x (n, n, n, 6) -> (smallest..., n, n, 6); x (middle..., n) -> (..., n, 6); x (largest..., n)
        out = jnp.einsum('...u,uvwf->...vwf', bases[0], table)
        out = jnp.einsum('...v,...vwf->...wf', bases[1], out)
        return jnp.einsum('...w,...wf->...f', bases[2], out)
    # three legs of the same size: (triangles, n^2) x (n^2, 6 n), then the last axis
    b0, b1, b2 = (jnp.broadcast_to(b, shape + (n,)).reshape(-1, n) for b in bases)
    pair = (b0[:, :, None] * b1[:, None, :]).reshape(-1, n * n)
    out = jnp.einsum('qwf,qw->qf', (pair @ table.reshape(n * n, n * 6)).reshape(-1, n, 6), b2)
    return out.reshape(shape + (6,))


def A_B_from_table(coeffs, k_pivot, kf, k1, k2, chunk=None):
    """``(A, B, Aprime, Bprime)`` at the broadcast ``(kf, k1, k2)``, as :func:`fkptjax.MG_kernels.A_B_grid` returns
    them, from the coefficients of :func:`A_B_table` (same ``k_pivot``).

    ``chunk``: evaluate that many slices of the leading axis at a time (``jax.lax.map``), which bounds the memory of
    a call vmapped over many parameter points; None evaluates all at once.
    """
    legs = [jnp.asarray(k, dtype=jnp.float64) for k in (kf, k1, k2)]
    shape = jnp.broadcast_shapes(*(k.shape for k in legs))
    if chunk and len(shape) and shape[0] > int(chunk):
        chunk, nlead = int(chunk), shape[0]
        nchunks = -(-nlead // chunk)

        def lead(k):       # (leading, ...) with the leading axis in full, padded with its last slice to whole chunks
            k = k.reshape((1,) * (len(shape) - k.ndim) + k.shape)
            k = jnp.broadcast_to(k, (nlead,) + k.shape[1:])
            k = jnp.concatenate([k, jnp.repeat(k[-1:], nchunks * chunk - nlead, axis=0)], axis=0) if nchunks * chunk > nlead else k
            return k.reshape((nchunks, chunk) + k.shape[1:])

        a = jax.lax.map(lambda ks: _evaluate(coeffs, k_pivot, *ks), tuple(lead(k) for k in legs))
        a = a.reshape((nchunks * chunk,) + a.shape[2:])[:nlead]
        a = jnp.broadcast_to(a, shape + (6,))
    else:
        a = jnp.broadcast_to(_evaluate(coeffs, k_pivot, *legs), shape + (6,))
    kf_b, k1_b, k2_b = legs
    x = (kf_b * kf_b - k1_b * k1_b - k2_b * k2_b) / (2.0 * k1_b * k2_b)
    g1, g2 = x * k1_b / k2_b, x * k2_b / k1_b
    A = a[..., 0] + g1 * a[..., 1] + g2 * a[..., 2]
    B = a[..., 0] - a[..., 1] - a[..., 2]
    Ap = a[..., 3] + g1 * a[..., 4] + g2 * a[..., 5]
    Bp = a[..., 3] - a[..., 4] - a[..., 5]
    return tuple(jnp.broadcast_to(v, shape) for v in (A, B, Ap, Bp))


def A_B_grid_table(kf, k1, k2, P, xnow, xstop, k_pivot, n=10, n_steps=_N_STEPS, chunk=None):
    """:func:`fkptjax.MG_kernels.A_B_grid` through the table: ``(A, B, Aprime, Bprime)`` of the broadcast shape."""
    return A_B_from_table(A_B_table(P, xnow, xstop, k_pivot, n=n, n_steps=n_steps), k_pivot, kf, k1, k2, chunk=chunk)
