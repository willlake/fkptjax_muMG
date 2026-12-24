"""The HDKI/EFT_DE quasi-static source (2026-10-22): the finite coefficients (h1, D0, N3, N5) in the numpy and jax
paths, their equivalence with the legacy h1/h3/h5 inputs, the analytic no-slip / GR branch, the refusal of a missing
source (issue_eftde_full_kernels.md: it used to fall back to GR silently), the eager full-kernel branch handing
the sampled source to mg_jax, and the pole guard (2026-10-27): mu is never evaluated between the squeezed limit and
the source's largest pole scale."""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

jax.config.update('jax_enable_x64', True)

from fkptjax import mg_jax
from fkptjax.ode import DP, ModelDerivatives, ODESolver, eftde_source_from_h, kernel_constants

ETA = np.linspace(-4.2, 0.0, 64)
A = np.exp(ETA)
H1, H3, H5 = 1.0 + 0.1 * A**2, 50.0 * A, 80.0 * A       # the issue's test functions (h3 > 0: no pole)
OM = 0.3212


def _interp(values):
    return lambda eta: np.interp(eta, ETA, values)


LEGACY = eftde_source_from_h(_interp(H1), _interp(H3), _interp(H5))         # the h-function form, converted
FINITE = dict(eftde_h1_interp=_interp(H1), eftde_d0_interp=lambda eta: 1.0,
              eftde_n3_interp=_interp(H3), eftde_n5_interp=_interp(H5))
KS = np.geomspace(1e-4, 0.5, 25)
ETAS = np.linspace(-4.0, 0.0, 17)


def _derivs(**source):
    return ModelDerivatives(om=OM, ol=1 - OM, model='HDKI', mg_variant='EFT_DE', **source)


def test_finite_coefficients_reproduce_the_h_form():
    legacy, finite = _derivs(**LEGACY), _derivs(**FINITE)
    assert legacy.is_EFTDE_scale_dependent and finite.is_EFTDE_scale_dependent
    for eta in ETAS:
        assert np.allclose(finite.mu_mg(eta, KS), legacy.mu_mg(eta, KS), rtol=1e-14, atol=0)


def test_finite_form_is_regular_through_the_crossing():
    """D0 through zero (where h3 = N3 / D0, h5 = N5 / D0 have their pole): mu stays finite and equals
    h1 N5 / N3 at the crossing for every k; below the crossing the pole of the expression sits at
    k^2 = -D0 / N3 and is left non-finite rather than regularised. The expression itself: mu_mg refuses every
    k here (the pole guard, see test_pole_guard_*)."""
    d0 = lambda eta: eta + 2.0                      # zero at eta = -2
    d = _derivs(eftde_h1_interp=lambda eta: 1.1, eftde_d0_interp=d0,
                eftde_n3_interp=lambda eta: 0.5, eftde_n5_interp=lambda eta: 0.8)
    mu = lambda eta, k: d._eftde_mu(*d._eftde_coefficients(eta), np.square(k))
    assert np.allclose(mu(-2.0, KS), 1.1 * 0.8 / 0.5)
    assert np.all(np.isfinite(mu(-1.0, KS)))
    k_pole = np.sqrt(-d0(-2.5) / 0.5)
    assert not np.isfinite(mu(-2.5, np.array([k_pole]))).all()
    assert d.eftde_k_pole_max == pytest.approx(np.sqrt(-d0(ModelDerivatives._EFTDE_POLE_ETA_MIN) / 0.5), rel=1e-12)
    with pytest.raises(RuntimeError, match='pole'):
        d.mu_mg(-1.0, KS)


# A source of the kind the gate admits: m_QS^2 < 0 before eta = -0.5 (z = 0.65), with a pole that sweeps down from
# k_pole_max = sqrt(5e-6 (4.112 - 0.5)) = 4.25e-3 h/Mpc at the start of the range to 0 at the crossing.
POLE = dict(eftde_h1_interp=lambda eta: 1.05, eftde_d0_interp=lambda eta: 5e-6 * (eta + 0.5),
            eftde_n3_interp=lambda eta: 1.0, eftde_n5_interp=lambda eta: 1.3)
POLE_KMAX = np.sqrt(-5e-6 * (ModelDerivatives._EFTDE_POLE_ETA_MIN + 0.5))


def test_pole_guard_numpy():
    """mu_mg raises at _EFTDE_K_SQUEEZED < k <= k_pole_max, at every eta (the pole scale is a property of the source
    over the whole range), in both branches; the squeezed limit, k above the pole and no-slip pass."""
    d = _derivs(**POLE)
    assert d.eftde_k_pole_max == pytest.approx(POLE_KMAX, rel=1e-12)
    d.is_EFTDE_scale_dependent = True
    for eta in (-3.0, -0.5, 0.0):
        for k in (2e-4, 1e-3, 0.99 * POLE_KMAX):
            with pytest.raises(RuntimeError, match='pole'):
                d.mu_mg(eta, k)
        with pytest.raises(RuntimeError, match='pole'):
            d.mu_mg(eta, np.array([1e-8, 1e-3, 0.1]))      # one offending k in the vector is enough
        assert np.all(np.isfinite(d.mu_mg(eta, np.array([1e-8, np.sqrt(2.0) * 1e-8, 1e-7, 1.01 * POLE_KMAX, 0.1]))))
    # the pivot branch evaluates k = 0.1 only: refused only if the pole reaches it
    d.is_EFTDE_scale_dependent = False
    assert np.all(np.isfinite(d.mu_mg(-1.0, KS)))
    far = _derivs(eftde_h1_interp=lambda eta: 1.1, eftde_d0_interp=lambda eta: eta + 2.0,
                  eftde_n3_interp=lambda eta: 0.5, eftde_n5_interp=lambda eta: 0.8)     # k_pole_max = 2.06
    far.is_EFTDE_scale_dependent = False
    with pytest.raises(RuntimeError, match='pole'):
        far.mu_mg(-1.0, KS)
    # no-slip: N5 IS N3, the pole cancels, no guard
    ns = _derivs(**dict(POLE, eftde_n5_interp=POLE['eftde_n3_interp']))
    ns.is_EFTDE_scale_dependent = True
    assert ns.eftde_k_pole_max == 0.0
    assert np.all(ns.mu_mg(-1.0, KS) == 1.05)
    # other models carry the attribute, 0
    assert ModelDerivatives(om=OM, ol=1 - OM, model='LCDM').eftde_k_pole_max == 0.0


def test_pole_guard_in_the_odes():
    """The production squeezed-limit kernel constants (k = p = 1e-8) still run through the crossing; the growth ODE
    at finite k (growth_source='ode') is refused at once instead of integrating through the pole."""
    d = _derivs(**POLE)
    d.is_EFTDE_scale_dependent = True
    solver = ODESolver(zout=0.3, xnow=-3.912023)                   # the crossing (z = 0.65) inside the range
    assert np.all(np.isfinite(kernel_constants(f0=0.8, derivs=d, solver=solver)))
    with pytest.raises(RuntimeError, match='pole'):
        DP(np.array([1e-3, 0.1]), d, solver)
    assert np.all(np.isfinite(DP(np.array([5e-3, 0.1]), d, solver)))


def test_pole_guard_jax():
    """mg_jax mirrors the guard as NaN on the sampled grids, at the same k as the numpy path."""
    assert mg_jax.EFTDE_K_SQUEEZED == ModelDerivatives._EFTDE_K_SQUEEZED
    d = _derivs(**POLE)
    d.is_EFTDE_scale_dependent = True
    P = mg_jax.pack_constants_jnp(om=OM, ol=1 - OM, kind=mg_jax.EFT_DE,
                                  **d.eftde_grids(np.linspace(ModelDerivatives._EFTDE_POLE_ETA_MIN, 0.0, 512)))
    mu_jax = jax.jit(lambda eta, k: mg_jax.mu(eta, k, P))
    ks = np.array([1e-8, 1e-7, 2e-4, 1e-3, 0.99 * POLE_KMAX, 1.01 * POLE_KMAX, 0.1])
    for eta in (-3.0, -0.5, 0.0):
        out = np.asarray(mu_jax(eta, jnp.asarray(ks)))
        for k, value in zip(ks, out):
            try:
                expected = float(d.mu_mg(eta, k))
            except RuntimeError:
                assert np.isnan(value), (eta, k)
            else:
                assert np.isfinite(value) and value == pytest.approx(expected, rel=1e-6), (eta, k)
    d.is_EFTDE_scale_dependent = False
    P_pivot = mg_jax.pack_constants_jnp(om=OM, ol=1 - OM, kind=mg_jax.EFT_DE,
                                        **d.eftde_grids(np.linspace(ModelDerivatives._EFTDE_POLE_ETA_MIN, 0.0, 512)))
    assert np.all(np.isfinite(np.asarray(mg_jax.mu(-1.0, jnp.asarray(KS), P_pivot))))


def test_noslip_and_gr_take_the_analytic_branch():
    """N5 == N3 (exact no-slip; exact GR with D0 = N3 = N5 = 0): mu = h1 bit for bit, no ratio formed."""
    n3 = _interp(H3)
    d = _derivs(eftde_h1_interp=_interp(H1), eftde_d0_interp=lambda eta: 0.0, eftde_n3_interp=n3, eftde_n5_interp=n3)
    assert not d.is_EFTDE_scale_dependent
    d.is_EFTDE_scale_dependent = True
    for eta in ETAS:
        assert np.all(d.mu_mg(eta, KS) == np.interp(eta, ETA, H1))
    gr = _derivs(eftde_h1_interp=lambda eta: 1.0, eftde_d0_interp=lambda eta: 0.0,
                 eftde_n3_interp=lambda eta: 0.0, eftde_n5_interp=lambda eta: 0.0)
    assert np.all(gr.mu_mg(-1.0, KS) == 1.0)


def test_missing_source_is_refused_not_gr():
    with pytest.raises(ValueError):
        _derivs()
    with pytest.raises(ValueError):
        _derivs(eftde_h1_interp=_interp(H1), eftde_n3_interp=_interp(H3))             # incomplete
    with pytest.raises(ValueError):
        mg_jax.pack_constants_jnp(om=OM, ol=1 - OM, kind=mg_jax.EFT_DE)
    with pytest.raises(ValueError):
        mg_jax.pack_constants_jnp(om=OM, ol=1 - OM, kind=mg_jax.EFT_DE, eftde_eta_grid=ETA, eftde_h1_grid=H1)


def test_jax_source_matches_numpy_on_the_sampled_grids():
    d = _derivs(**LEGACY)
    grids = d.eftde_grids(ETA)
    assert set(grids) >= {'eftde_eta_grid', 'eftde_h1_grid', 'eftde_d0_grid', 'eftde_n3_grid', 'eftde_n5_grid', 'eftde_scale_dependent'}
    P = mg_jax.pack_constants_jnp(om=OM, ol=1 - OM, kind=mg_jax.EFT_DE, **grids)
    mu_jax = jax.jit(lambda eta, k: mg_jax.mu(eta, k, P))
    for eta in ETAS:
        # the callables are linear interpolants on ETA itself, so jnp.interp on the same nodes reproduces them
        assert np.allclose(np.asarray(mu_jax(eta, jnp.asarray(KS))), d.mu_mg(eta, KS), rtol=1e-12, atol=0)
    # the h-form sampled as D0 = 1 grids is the same source
    P_legacy = mg_jax.pack_constants_jnp(om=OM, ol=1 - OM, kind=mg_jax.EFT_DE, eftde_eta_grid=ETA, eftde_h1_grid=H1,
                                         eftde_d0_grid=np.ones_like(ETA), eftde_n3_grid=H3, eftde_n5_grid=H5, eftde_scale_dependent=True)
    for eta in ETAS:   # both eager: bit for bit (the jitted version differs from eager by XLA's fusion, 2e-16)
        assert np.array_equal(np.asarray(mg_jax.mu(eta, jnp.asarray(KS), P_legacy)), np.asarray(mg_jax.mu(eta, jnp.asarray(KS), P)))
    # the no-slip identity survives interpolation: identical grids give mu == h1
    P_ns = mg_jax.pack_constants_jnp(om=OM, ol=1 - OM, kind=mg_jax.EFT_DE, eftde_eta_grid=ETA, eftde_h1_grid=H1,
                                     eftde_d0_grid=np.zeros_like(ETA), eftde_n3_grid=H3, eftde_n5_grid=H3, eftde_scale_dependent=True)
    for eta in ETAS:
        h1 = jnp.interp(eta, jnp.asarray(ETA), jnp.asarray(H1))
        assert np.all(np.asarray(mg_jax.mu(eta, jnp.asarray(KS), P_ns)) == float(h1))


def test_eager_full_kernel_branch_hands_the_sampled_source_to_mg_jax(monkeypatch):
    """issue_eftde_full_kernels.md: the eager builder's full-kernel branch called pack_constants_jnp without any
    eftde_* input, so mg_jax used GR. Now it samples the source (with the numpy path's scale-dependence verdict);
    intercept the call to check what it receives, without running the kernels."""
    pytest.importorskip('diffrax')
    from fkptjax.kfuncs_to_tables import Kfuncs_to_tables

    class Captured(Exception):
        pass

    received = {}

    def fake_pack(*args, **kwargs):
        received.update(kwargs)
        raise Captured()

    monkeypatch.setattr(mg_jax, 'pack_constants_jnp', fake_pack)
    k = np.geomspace(1e-4, 10.0, 200)
    pk = 1e4 * (k / 0.02) / (1.0 + (k / 0.02)**2)**1.6
    with pytest.raises(Captured):
        Kfuncs_to_tables(k=k, pk=pk, pk_now=pk, z=0.5, Om=OM, kmin=1e-3, kmax=0.5, Nk_kernel=8, nquadSteps=20,
                         NQ=3, NR=3, beyond_eds=True, fkpt_approximation=False, model='HDKI', mg_variant='EFT_DE',
                         fk=np.full_like(k, 0.5), f0=0.5, **LEGACY)
    assert received['kind'] == mg_jax.EFT_DE
    for name in ('eftde_eta_grid', 'eftde_h1_grid', 'eftde_d0_grid', 'eftde_n3_grid', 'eftde_n5_grid'):
        assert received[name] is not None and np.all(np.isfinite(received[name]))
    assert received['eftde_scale_dependent'] is True
    eta = received['eftde_eta_grid']
    assert np.allclose(received['eftde_h1_grid'], np.interp(eta, ETA, H1))
    assert np.allclose(received['eftde_n3_grid'], np.interp(eta, ETA, H3)) and np.all(received['eftde_d0_grid'] == 1.0)


def test_scale_dependent_branch_can_be_forced():
    """A weak k-dependent source (mu within 3% of its pivot value over 0.01 to 0.3 h/Mpc) takes the pivot branch by
    itself; eftde_scale_dependent=True keeps mu(k) as it is, False forces the pivot, None leaves the verdict
    (2026-12-23: a Yukawa force that reaches GR continuously would otherwise change branch inside its prior)."""
    weak = dict(eftde_h1_interp=lambda eta: 1.0, eftde_d0_interp=lambda eta: 0.05**2,
                eftde_n3_interp=lambda eta: 1.0, eftde_n5_interp=lambda eta: 1.02)        # mu - 1 = 0.02 k^2 / (k^2 + 0.05^2)
    auto, forced, pivot = _derivs(**weak), _derivs(eftde_scale_dependent=True, **weak), _derivs(eftde_scale_dependent=False, **weak)
    assert auto.is_EFTDE_scale_dependent is False and forced.is_EFTDE_scale_dependent is True and pivot.is_EFTDE_scale_dependent is False
    exact = 1.0 + 0.02 * KS**2 / (KS**2 + 0.05**2)
    at_pivot = 1.0 + 0.02 * 0.1**2 / (0.1**2 + 0.05**2)
    assert np.allclose(forced.mu_mg(-0.5, KS), exact, rtol=1e-14, atol=0)
    assert np.allclose(auto.mu_mg(-0.5, KS), at_pivot, rtol=1e-14, atol=0)
    assert np.allclose(pivot.mu_mg(-0.5, KS), at_pivot, rtol=1e-14, atol=0)
    grid = np.linspace(-4.2, 0.0, 16)
    assert forced.eftde_grids(grid)['eftde_scale_dependent'] is True and auto.eftde_grids(grid)['eftde_scale_dependent'] is False
    # a strong source is k-dependent by itself, and can still be pinned to the pivot
    strong = dict(weak, eftde_n5_interp=lambda eta: 1.5)
    assert _derivs(**strong).is_EFTDE_scale_dependent is True and _derivs(eftde_scale_dependent=False, **strong).is_EFTDE_scale_dependent is False
    # the switch belongs to the EFT_DE source: another model ignores it
    assert ModelDerivatives(om=OM, ol=1 - OM, model='HDKI', mg_variant='mu_OmDE', mu0=0.1, eftde_scale_dependent=True).is_EFTDE_scale_dependent is False
