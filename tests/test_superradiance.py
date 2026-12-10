"""Tests of superradiance.py against analytical results."""

import numpy as np
from scipy.special import comb

import superradiance as sr

T = np.linspace(0, 4, 41)


def inverted(N):
    """Density matrix of the fully inverted state |e>^N = |D_N>."""
    psi = sr.dicke_state(N, N)
    return np.outer(psi, psi.conj())


# --- I.2 Collective operators and Dicke states --------------------------------

def test_su2_algebra():
    # Eq. (5.3): [J+, J-] = 2 Jz
    Jm, Jp, Jz, _ = sr.collective_ops(3)
    assert np.allclose((Jp @ Jm - Jm @ Jp).toarray(), 2 * Jz.toarray())


def test_dicke_lowering():
    # Eq. (5.6): J- |D_m> = sqrt(m (N-m+1)) |D_{m-1}>
    N, m = 4, 3
    Jm = sr.collective_ops(N)[0]
    assert np.allclose(Jm @ sr.dicke_state(N, m),
                       np.sqrt(m * (N - m + 1)) * sr.dicke_state(N, m - 1))


# --- I.3 Geometry ---------------------------------------------------------------

def test_small_distance_limit():
    # Eq. (3.13): Gamma_12 = Gamma (1 - x^2/5) for alpha = pi/2
    d = 0.01
    x = 2 * np.pi * d
    G = sr.gamma_matrix(sr.positions_chain(2, d))
    assert np.isclose(G[0, 1], 1 - x**2 / 5, atol=1e-6)


def test_channel_sum_rule():
    # Eq. (3.9): sum_nu Gamma_nu = N Gamma
    rates, _ = sr.collective_channels(sr.gamma_matrix(sr.positions_ring(6, 0.2)))
    assert np.isclose(rates.sum(), 6 * sr.GAMMA)
    assert np.all(rates > -1e-12)                     # Eq. (3.8): positive semidefinite


def test_ring_spacing():
    r = sr.positions_ring(5, 0.3)
    assert np.isclose(np.linalg.norm(r[1] - r[0]), 0.3)


# --- I.4 Master equation and observables ----------------------------------------

def test_lehmberg_dicke_limit_N3():
    # Eq. (3.7) with Gamma_ij = Gamma reproduces Eq. (5.13)
    G = np.ones((3, 3))
    rho = sr.evolve(sr.liouvillian_lehmberg(G, np.zeros((3, 3))), inverted(3), T)
    assert np.allclose(sr.emission_rate(rho, G), sr.intensity_N3(T))


def test_lehmberg_independent_limit():
    # Eq. (4.3): I_ind = N Gamma e^{-Gamma t}
    N = 3
    G = np.eye(N)
    rho = sr.evolve(sr.liouvillian_lehmberg(G, np.zeros((N, N))), inverted(N), T)
    assert np.allclose(sr.emission_rate(rho, G), N * np.exp(-T))


def test_dicke_correlations():
    # Eq. (5.10): <D_m| s+_i s-_j |D_m> = m (N-m) / (N (N-1))
    N, m = 4, 2
    psi = sr.dicke_state(N, m)
    C = sr.pair_correlations(np.outer(psi, psi.conj()))
    assert np.isclose(C[0, 1].real, m * (N - m) / (N * (N - 1)))


# --- I.5 Population ladders -----------------------------------------------------

def test_correlations_from_ladder():
    # Eq. (5.10) weighted with the ladder populations equals the master-equation correlation
    N = 4
    G = np.ones((N, N))
    rho = sr.evolve(sr.liouvillian_lehmberg(G, np.zeros((N, N))), inverted(N), T)
    p0 = np.zeros(N + 1)
    p0[-1] = 1
    m = np.arange(N + 1)
    p = sr.evolve_ladder(sr.rates_dicke(N), p0, T)
    assert np.allclose(sr.pair_correlations(rho)[:, 0, 1].real, p @ (m * (N - m) / (N * (N - 1))))


def test_trapped_energy():
    # Sec. 6.4: from |J, J> the block ladder radiates 2J photons and traps N/2 - J
    N, J = 6, 2
    r = sr.rates_dicke(N, J)
    p0 = np.zeros(len(r))
    p0[-1] = 1
    t = np.linspace(0, 30, 30001)
    R = sr.evolve_ladder(r, p0, t) @ r
    assert np.isclose(np.trapezoid(R, t), 2 * J, rtol=1e-4)


def test_ladder_N2():
    # Eq. (5.12)
    p = sr.evolve_ladder(sr.rates_dicke(2), np.array([0, 0, 1.0]), T)
    assert np.allclose(p @ sr.rates_dicke(2), sr.intensity_N2(T))


def test_ladder_independent_binomial():
    # Eq. (4.4): the independent ladder gives the binomial law
    N = 5
    p0 = np.zeros(N + 1)
    p0[-1] = 1
    assert np.allclose(sr.evolve_ladder(sr.rates_independent(N), p0, T), sr.p_binomial(N, T))


def test_initial_slope():
    # Eq. (5.11): dR/dt(0) = r_N (r_{N-1} - r_N)
    N = 7
    r = sr.rates_dicke(N)
    assert np.isclose(r[N] * (r[N - 1] - r[N]), sr.initial_slope(N))


def test_multiplicities():
    # Eq. (5.5): sum_J (2J+1) d_J = 2^N
    for N in (4, 5):
        Js = np.arange(N / 2, -0.1, -1)
        assert sum((2 * J + 1) * sr.multiplicity(N, J) for J in Js) == 2**N


def test_sum_rule_table():
    # Eq. (6.3) and table of Sec. 6.4: N = 4, m = 2 (M = 0) gives m Gamma C(N, m)
    N, m = 4, 2
    total = sum(sr.rates_dicke(N, J)[int(J)] * sr.multiplicity(N, J) for J in (2, 1, 0))
    assert np.isclose(total, m * comb(N, m))


# --- I.6 Mean-field pulse -------------------------------------------------------

def test_meanfield_energy_and_width():
    # Eq. (5.17): area N hbar omega_0 and FWHM 4 ln(1+sqrt 2)/(N Gamma)
    N = 50
    tD = sr.delay_meanfield(N)
    t = np.linspace(tD - 1, tD + 1, 20001)            # area is over all t, so centre on t_D
    m = sr.pulse_metrics(t, sr.intensity_meanfield(t, N))
    assert np.isclose(m["energy"], N, rtol=1e-3)
    assert np.isclose(m["fwhm"], sr.fwhm_meanfield(N), rtol=1e-3)


# --- I.7 Quantum-jump trajectories ----------------------------------------------

def test_delay_statistics():
    # Eq. (5.14): sample mean and variance of T
    N = 20
    T_s = sr.delay_samples(N, 200_000, np.random.default_rng(1))
    mean, var = sr.delay_mean_var(N)
    assert np.isclose(T_s.mean(), mean, rtol=1e-2)
    assert np.isclose(T_s.var(), var, rtol=2e-2)
    assert np.isclose(mean, sum(1 / k for k in range(1, N + 1)) / (N + 1))


def test_trajectory_emits_N_photons():
    times = sr.ladder_trajectory(sr.rates_dicke(6), np.random.default_rng(0))
    assert len(times) == 6 and np.all(np.diff(times) > 0)


# --- I.8 Single-excitation sector -----------------------------------------------

def test_dicke_single_excitation_modes():
    # Sec. 6.3: in the Dicke limit, one bright mode N Gamma and N-1 dark modes
    N = 4
    rates, _, _ = sr.heff_modes(np.ones((N, N)), np.zeros((N, N)))
    assert np.allclose(rates, [0, 0, 0, N])


def test_two_atoms():
    # Eq. (6.2) from Eq. (6.1) with c = (1, +-1)/sqrt(2)
    G = sr.gamma_matrix(sr.positions_chain(2, 0.15))
    plus = sr.emission_rate_single(np.array([1, 1]) / np.sqrt(2), G)
    minus = sr.emission_rate_single(np.array([1, -1]) / np.sqrt(2), G)
    assert np.allclose((plus, minus), sr.two_atom_rates(G[0, 1]))


# --- I.9 Local decay and dephasing ----------------------------------------------

def test_piqs_matches_full_lindblad():
    # Eq. (7.2) built by hand on the 2^N space versus PIQS
    N, g, gp = 3, 0.7, 0.4
    Jm, _, Jz, _ = sr.collective_ops(N)
    sm, _, sz = sr.local_ops(N)
    L = (sr.GAMMA * sr.dissipator(Jm) + sum(g * sr.dissipator(s) for s in sm)
         + sum(gp / 2 * sr.dissipator(s) for s in sz))
    jz_full = np.einsum("ab,tba->t", Jz.toarray(), sr.evolve(L.tocsr(), inverted(N), T)).real
    Lp, rho0, Jzp, _ = sr.piqs_model(N, sr.GAMMA, g, gp)
    jz_piqs = np.einsum("ab,tba->t", Jzp, sr.evolve(Lp, rho0, T)).real
    assert np.allclose(jz_full, jz_piqs, atol=1e-6)


def test_noise_channels_sum():
    # Eqs. (3.16)-(3.17) with Eq. (7.2): -d<N_e>/dt = Gamma <J+J-> + gamma <N_e>
    N, g, gp = 6, 0.7, 0.4
    L, rho0, Jz, JpJm = sr.piqs_model(N, sr.GAMMA, g, gp)
    rho = sr.evolve(L, rho0, np.array([0, 0.1, 0.2]))[-1]
    d = rho.shape[0]
    drho = (L @ rho.flatten(order="F")).reshape(d, d, order="F")
    Ne = Jz + N / 2 * np.eye(d)
    lhs = -np.trace(Ne @ drho).real
    rhs = sr.GAMMA * np.trace(JpJm @ rho).real + g * np.trace(Ne @ rho).real
    assert np.isclose(lhs, rhs)


def test_piqs_symmetric_block_first():
    # Without local noise J^2 is conserved: all population stays in the first N+1 states
    N = 6
    L, rho0, Jz, _ = sr.piqs_model(N)
    assert np.allclose(np.diag(Jz)[:N + 1], np.arange(N / 2, -N / 2 - 1, -1))
    rho = sr.evolve(L, rho0, T)
    assert np.allclose(np.trace(rho[:, :N + 1, :N + 1], axis1=1, axis2=2), 1)


def test_burst_slope_limits():
    # Eq. (7.1): -N Gamma^2 for independent atoms, N (N-2) Gamma^2 in the Dicke limit
    N = 5
    assert np.isclose(sr.burst_slope(np.eye(N)), -N)
    assert np.isclose(sr.burst_slope(np.ones((N, N))), sr.initial_slope(N))


def test_burst_slope_matches_master_equation():
    # Eq. (7.1) against a finite difference of R(t) from Eq. (3.7)
    r = sr.positions_chain(3, 0.2)
    G, O = sr.gamma_matrix(r), sr.omega_matrix(r)
    h = 1e-3
    t = np.array([0, h, 2 * h])
    R = sr.emission_rate(sr.evolve(sr.liouvillian_lehmberg(G, O), inverted(3), t), G)
    slope = (-3 * R[0] + 4 * R[1] - R[2]) / (2 * h)  # second-order forward difference
    assert np.isclose(slope, sr.burst_slope(G), rtol=1e-4, atol=1e-5)


def test_threshold():
    # Eq. (7.4)
    assert sr.threshold_heuristic(4, 1.0, 1.0, 1.0) > 0
    assert sr.threshold_heuristic(2, 1.0, 1.0, 1.0) < 0


# --- I.10 Pulse analysis --------------------------------------------------------

def test_pulse_metrics_exponential():
    # Eq. (4.3): peak N at t = 0, energy N, half-width ln 2
    t = np.linspace(0, 20, 200001)
    m = sr.pulse_metrics(t, 3 * np.exp(-t))
    assert np.isclose(m["I_max"], 3) and m["t_max"] == 0
    assert np.isclose(m["energy"], 3, rtol=1e-6)
    assert np.isclose(m["fwhm"], np.log(2), rtol=1e-4)
