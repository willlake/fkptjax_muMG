"""fkptjax.MG_kernels_table (2026-12-23): the second-order kernels A, B and their eta-derivatives from one Chebyshev
table of the reduced system, against one ODE a triangle (MG_kernels.A_B_grid, the same RK4), for a Yukawa-like
EFT-of-DE source: mu = h1 [1 + alpha(eta) k^2 / (k^2 + k_star(eta)^2)], k_star = kappa a H."""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

jax.config.update('jax_enable_x64', True)

from fkptjax import mg_jax, MG_kernels, MG_kernels_table
from fkptjax.ode import ModelDerivatives

OM = 0.3153
XNOW = -3.912023
GRID = np.linspace(XNOW - 0.2, 0.0, 512)


def _constants(strength, kappa, scale=1.0):
    def e2(eta):
        return OM * np.exp(-3.0 * eta) + 1.0 - OM

    def alpha(eta):
        return strength * (1.0 - OM) / e2(eta)

    source = dict(eftde_h1_interp=lambda eta: 1.0 / (1.0 + 0.02 * alpha(eta)),
                  eftde_d0_interp=lambda eta: (kappa * np.exp(eta) * np.sqrt(e2(eta)) / 2997.92458)**2,
                  eftde_n3_interp=lambda eta: 1.0 + 0.0 * eta, eftde_n5_interp=lambda eta: 1.0 + alpha(eta))
    derivs = ModelDerivatives(om=OM, ol=1 - OM, model='HDKI', mg_variant='EFT_DE', eftde_scale_dependent=True, **source)
    grids = derivs.eftde_grids(GRID)
    pivot = float(np.sqrt(grids['eftde_d0_grid'][-1] / grids['eftde_n3_grid'][-1]))
    if scale != 1.0:
        grids = dict(grids, eftde_n5_grid=1.0 + scale * (np.asarray(grids['eftde_n5_grid']) - 1.0))
    return mg_jax.pack_constants_jnp(om=OM, ol=1 - OM, kind=mg_jax.EFT_DE, **grids), pivot


def _triangles(n=4000, seed=3):
    """Legs of a bispectrum with a 30% AP distortion: 0.002 to 0.7 h/Mpc, every shape, squeezed and folded included."""
    rng = np.random.default_rng(seed)
    k1 = np.exp(rng.uniform(np.log(0.01), np.log(0.4), n))
    k2 = k1 * np.exp(rng.uniform(-0.5, 0.5, n))
    x = np.concatenate([rng.uniform(-1.0, 1.0, n - 200), rng.choice([-0.9999, -0.99, 0.99, 0.9999], 200)])
    kf = np.sqrt(k1**2 + k2**2 + 2.0 * k1 * k2 * x)
    # the three cyclic terms of the bispectrum: each leg in turn is the output leg
    return (np.concatenate([kf, k1, k2]), np.concatenate([k1, k2, kf]), np.concatenate([k2, kf, k1]))


@pytest.mark.parametrize('strength, kappa, z', [(10.0, 600.0, 0.295), (10.0, 600.0, 1.32), (2.4, 30.0, 0.295), (1.0, 150.0, 0.51)])
def test_table_reproduces_one_ode_a_triangle(strength, kappa, z):
    P, pivot = _constants(strength, kappa)
    xstop = -np.log1p(z)
    kf, k1, k2 = (jnp.asarray(k) for k in _triangles())
    direct = np.array(MG_kernels.A_B_grid(kf, k1, k2, P, XNOW, xstop, solver='rk4', n_steps=64))
    assert np.all(np.isfinite(direct))
    assert np.abs(direct[0] - 1.0).max() > 0.01          # the model does move the kernels at these triangles
    errors = {}
    for n in (6, 8, 10, 12):
        table = np.array(MG_kernels_table.A_B_grid_table(kf, k1, k2, P, XNOW, xstop, pivot, n=n, n_steps=64))
        errors[n] = np.abs(table - direct).max()
    # geometric convergence: a factor of about 25 for two more nodes an axis (the worst case here is the strongest
    # source at low redshift: 1e-3, 4e-5, 1.5e-6, 2e-7)
    assert errors[8] < 1e-4 and errors[10] < 5e-6 and errors[12] < 5e-7, errors
    assert errors[12] < errors[8] < errors[6], errors


def test_gr_is_exact_at_any_order():
    """Without a k-dependence the reduced functions are constants: the table is exact whatever n."""
    P, pivot = _constants(0.0, 150.0)
    kf, k1, k2 = (jnp.asarray(k) for k in _triangles(500))
    direct = np.array(MG_kernels.A_B_grid(kf, k1, k2, P, XNOW, -0.4, solver='rk4', n_steps=64))
    table = np.array(MG_kernels_table.A_B_grid_table(kf, k1, k2, P, XNOW, -0.4, pivot, n=3, n_steps=64))
    assert np.abs(table - direct).max() < 1e-10


def test_shape_and_split():
    """Broadcast shapes pass through, and the table built once serves several calls."""
    P, pivot = _constants(3.0, 300.0)
    k = jnp.asarray(np.geomspace(0.02, 0.2, 5))
    kf, k1, k2 = 1.2 * k[:, None, None], k[:, None, None] * jnp.ones((1, 4, 1)), k[:, None, None] * jnp.asarray([0.6, 1.0, 1.5])[None, None, :]
    coeffs = MG_kernels_table.A_B_table(P, XNOW, -0.3, pivot, n=10, n_steps=64)
    assert coeffs.shape == (10, 10, 10, 6)
    out = MG_kernels_table.A_B_from_table(coeffs, pivot, kf, k1, k2)
    direct = MG_kernels.A_B_grid(kf, k1, k2, P, XNOW, -0.3, solver='rk4', n_steps=64)
    assert all(o.shape == (5, 4, 3) for o in out)
    assert max(float(jnp.abs(o - d).max()) for o, d in zip(out, direct)) < 3e-6


def test_legs_of_different_shapes_and_chunks():
    """The legs of a bispectrum's cyclic term: one of shape (pairs, 1, angles, 1), two in full. Evaluated without
    broadcasting them first, in chunks of the leading axis or not: the same numbers as with every leg in full."""
    P, pivot = _constants(6.0, 300.0)
    rng = np.random.default_rng(5)
    small = jnp.asarray(np.exp(rng.uniform(np.log(0.01), np.log(0.3), (23, 1, 4, 1))))
    full1 = small * jnp.asarray(np.exp(rng.uniform(-0.3, 0.3, (23, 16, 4, 4))))
    full2 = small * jnp.asarray(np.exp(rng.uniform(-0.3, 0.3, (23, 16, 4, 4))))
    coeffs = MG_kernels_table.A_B_table(P, XNOW, -0.3, pivot, n=10, n_steps=64)
    for legs in ((full1, small, full2), (small, full1, full2), (full1, full2, small)):       # the small leg in each place
        reference = MG_kernels_table.A_B_from_table(coeffs, pivot, *(jnp.broadcast_to(k, (23, 16, 4, 4)).reshape(-1) for k in legs))
        direct = MG_kernels.A_B_grid(*legs, P, XNOW, -0.3, solver='rk4', n_steps=64)
        for chunk in (None, 5, 23, 100):
            out = MG_kernels_table.A_B_from_table(coeffs, pivot, *legs, chunk=chunk)
            assert all(o.shape == (23, 16, 4, 4) for o in out)
            assert max(float(jnp.abs(o.reshape(-1) - r).max()) for o, r in zip(out, reference)) < 1e-12, chunk
        assert max(float(jnp.abs(o - d).max()) for o, d in zip(out, direct)) < 5e-6


def test_gradient_through_the_table():
    """jax.grad through the table (with respect to the strength of the source) is that of the direct solve."""
    kf, k1, k2 = (jnp.asarray(k[::40]) for k in _triangles(400))
    base, pivot = _constants(4.0, 300.0)
    n5 = base.eftde_n5_grid

    def total(scale, table):
        P = base._replace(eftde_n5_grid=1.0 + scale * (n5 - 1.0)) if hasattr(base, '_replace') else \
            __import__('dataclasses').replace(base, eftde_n5_grid=1.0 + scale * (n5 - 1.0))
        if table:
            out = MG_kernels_table.A_B_grid_table(kf, k1, k2, P, XNOW, -0.3, pivot, n=10, n_steps=64)
        else:
            out = MG_kernels.A_B_grid(kf, k1, k2, P, XNOW, -0.3, solver='rk4', n_steps=64)
        return sum(jnp.sum(o) for o in out)

    g_table, g_direct = float(jax.grad(total)(1.0, True)), float(jax.grad(total)(1.0, False))
    assert np.isfinite(g_table) and abs(g_direct) > 1e-3
    assert abs(g_table - g_direct) < 1e-4 * abs(g_direct), (g_table, g_direct)
