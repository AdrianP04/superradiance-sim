"""Superradiance and subradiance: mathematical setup.

Functions for N two-level emitters coupled to a common electromagnetic bath,
in the Lehmberg-Agarwal (Markov, Born) description of collective emission.
Units: times in 1/Gamma, power in hbar*omega_0*Gamma (Gamma = 1, hbar*omega_0 = 1),
lengths in units of the wavelength lambda_0.
Basis of each emitter: |e> = (1, 0), |g> = (0, 1).
Imported by superradiance.ipynb, which runs the simulations and plots.
"""

import numpy as np                                    # arrays and linear algebra
from scipy.sparse import csr_matrix, identity, kron   # sparse operators on 2^N spaces
from scipy.sparse.linalg import expm_multiply         # exp(L t) @ v without forming exp(L t)
from scipy.special import comb                        # binomial coefficients
from qutip import piqs                                # permutation-invariant solver (local noise)


# =============================================================================
# I.1 Parameters and units
# =============================================================================

GAMMA = 1.0          # single-atom decay rate: sets the time unit 1/Gamma
HBAR = 1.0           # reduced Planck constant, kept explicit in the formulas
HBAR_OMEGA0 = 1.0    # photon energy: sets the power unit hbar*omega_0*Gamma


# =============================================================================
# I.2 Collective operators and Dicke states
# =============================================================================

def local_ops(N):
    """Local operators of each emitter on the full 2^N space.

    Args: N, number of emitters.
    Returns: lists sm, sp, sz with the N sparse matrices sigma^-_i, sigma^+_i, sigma^z_i.
    """
    sm1 = csr_matrix([[0, 0], [1, 0]])     # sigma^- = |g><e|
    sz1 = csr_matrix([[1, 0], [0, -1]])    # sigma^z = |e><e| - |g><g|

    def embed(op, i):
        # 1 x ... x op (position i) x ... x 1
        return kron(kron(identity(2**i), op), identity(2**(N - i - 1)), format="csr")

    sm = [embed(sm1, i) for i in range(N)]
    sp = [s.conj().T.tocsr() for s in sm]
    sz = [embed(sz1, i) for i in range(N)]
    return sm, sp, sz


def collective_ops(N):
    """Collective operators J_-, J_+, J_z and the excitation number N_e.

    Args: N, number of emitters.
    Returns: Jm, Jp, Jz, Ne as sparse 2^N x 2^N matrices.
    """
    sm, sp, sz = local_ops(N)
    # Collective spin: J_pm = sum_i sigma^pm_i, J_z = (1/2) sum_i sigma^z_i = N_e - N/2
    Jm = sum(sm)
    Jp = sum(sp)
    Jz = 0.5 * sum(sz)
    Ne = Jz + 0.5 * N * identity(2**N)
    return Jm, Jp, Jz, Ne.tocsr()


def dicke_state(N, m):
    """Symmetric Dicke state |D_m> with m excitations in the 2^N space.

    Args: N, number of emitters; m, number of excitations (0..N).
    Returns: normalised state vector (numpy array of length 2^N).
    """
    # Each basis index k is a bit string: bit 0 = |e>, bit 1 = |g>
    n_exc = np.array([N - bin(k).count("1") for k in range(2**N)])
    # Dicke state: uniform superposition of the C(N, m) configurations
    psi = (n_exc == m).astype(complex)
    return psi / np.sqrt(comb(N, m))


# =============================================================================
# I.3 Geometry: collective decay rates and dipole-dipole shifts
# =============================================================================

def positions_chain(N, d):
    """Positions of N emitters on a line along x with spacing d.

    Args: N, number of emitters; d, spacing (units of lambda_0).
    Returns: array (N, 3) of positions (units of lambda_0).
    """
    r = np.zeros((N, 3))
    r[:, 0] = d * np.arange(N)
    return r


def positions_ring(N, d):
    """Positions of N emitters on a ring in the xy plane, nearest-neighbour distance d.

    Args: N, number of emitters (N >= 2); d, nearest-neighbour distance (units of lambda_0).
    Returns: array (N, 3) of positions (units of lambda_0).
    """
    R = d / (2 * np.sin(np.pi / N))     # chord of angle 2*pi/N equals d
    phi = 2 * np.pi * np.arange(N) / N
    return np.column_stack([R * np.cos(phi), R * np.sin(phi), np.zeros(N)])


def _pair_geometry(r, d_hat):
    """x = k0 r_ij and cos^2(alpha) for every pair (diagonal set to x = 1, unused)."""
    rij = r[:, None, :] - r[None, :, :]
    dist = np.linalg.norm(rij, axis=-1)
    np.fill_diagonal(dist, 1.0 / (2 * np.pi))          # avoid 0/0 on the diagonal
    x = 2 * np.pi * dist                               # k0 = 2*pi / lambda_0
    cos2 = (rij @ d_hat / dist) ** 2                   # angle between d (unit vector) and r_ij
    return x, cos2


def gamma_matrix(r, d_hat=(0, 0, 1)):
    """Matrix of collective decay rates Gamma_ij.

    Args: r, positions (N, 3) in units of lambda_0; d_hat, unit dipole direction.
    Returns: real symmetric (N, N) array, units of Gamma (diagonal = Gamma).
    """
    x, cos2 = _pair_geometry(r, d_hat)
    # Dipolar collective decay rate Gamma_ij(r_ij, alpha)
    G = 1.5 * GAMMA * ((1 - cos2) * np.sin(x) / x
                       + (1 - 3 * cos2) * (np.cos(x) / x**2 - np.sin(x) / x**3))
    np.fill_diagonal(G, GAMMA)
    return G


def omega_matrix(r, d_hat=(0, 0, 1)):
    """Matrix of dipole-dipole shifts Omega_ij.

    Args: r, positions (N, 3) in units of lambda_0; d_hat, unit dipole direction.
    Returns: real symmetric (N, N) array, units of Gamma (diagonal = 0).
    """
    x, cos2 = _pair_geometry(r, d_hat)
    # Dipolar coherent coupling Omega_ij(r_ij, alpha)
    W = 0.75 * GAMMA * (-(1 - cos2) * np.cos(x) / x
                        + (1 - 3 * cos2) * (np.sin(x) / x**2 + np.cos(x) / x**3))
    np.fill_diagonal(W, 0.0)
    return W


def collective_channels(Gamma):
    """Collective decay channels: diagonalisation Gamma = U diag(Gamma_nu) U^T.

    Args: Gamma, (N, N) matrix of decay rates.
    Returns: rates Gamma_nu (ascending, units of Gamma) and U, whose column nu
             defines the channel L_nu = sum_i U[i, nu] sigma^-_i.
    """
    # Collective channels: sum_nu Gamma_nu = Tr Gamma = N Gamma
    return np.linalg.eigh(Gamma)


# =============================================================================
# I.4 Master equation and observables
# =============================================================================
# Superoperators act on vec(rho), the columns of rho stacked one below the other:
# vec(A rho B) = (B^T kron A) vec(rho).

def dissipator(L):
    """Superoperator of the Lindblad dissipator D[L]rho = L rho L^dag - 1/2 {L^dag L, rho}.

    Args: L, jump operator (sparse d x d).
    Returns: sparse d^2 x d^2 matrix acting on vec(rho).
    """
    I = identity(L.shape[0])
    LdL = L.conj().T @ L
    return (kron(L.conj(), L) - 0.5 * kron(I, LdL) - 0.5 * kron(LdL.T, I)).tocsr()


def liouvillian_lehmberg(Gamma, Omega):
    """Liouvillian of the Lehmberg-Agarwal master equation.

    Args: Gamma, Omega, (N, N) matrices in units of Gamma.
    Returns: sparse 4^N x 4^N matrix, units of Gamma (d vec(rho)/dt = L vec(rho)).
    """
    N = Gamma.shape[0]
    sm, sp, _ = local_ops(N)
    I = identity(2**N)

    # Dipole-dipole Hamiltonian: H_dd = hbar sum_{i != j} Omega_ij sigma^+_i sigma^-_j
    H = sum(HBAR * Omega[i, j] * (sp[i] @ sm[j]) for i in range(N) for j in range(N) if i != j)
    L = -1j / HBAR * (kron(I, H) - kron(H.T, I))

    # Dissipative part in diagonal (GKSL) form as sum_nu Gamma_nu D[L_nu]
    rates, U = collective_channels(Gamma)
    for nu in range(N):
        if rates[nu] > 1e-12:                          # skip dark channels
            L_nu = sum(U[i, nu] * sm[i] for i in range(N))
            L = L + rates[nu] * dissipator(L_nu)
    return L.tocsr()


def evolve(L, rho0, t):
    """Solve d vec(rho)/dt = L vec(rho) on a uniform time grid.

    Args: L, sparse Liouvillian; rho0, initial density matrix (d x d);
          t, uniform time grid (units of 1/Gamma).
    Returns: array (len(t), d, d) with rho(t).
    """
    d = rho0.shape[0]
    # rho(t) = exp(L t) rho(0), evaluated directly on the grid
    v = expm_multiply(L, rho0.flatten(order="F"), start=t[0], stop=t[-1], num=len(t), endpoint=True)
    return np.array([vk.reshape(d, d, order="F") for vk in v])


def expect(A, rho):
    """Expectation value <A> = Tr(A rho).

    Args: A, operator (dense d x d array); rho, density matrix (d x d) or array (nt, d, d).
    Returns: complex number or array of length nt (take .real for Hermitian A).
    """
    # Tr(A rho) = sum_ab A_ab rho_ba, for every time at once
    return np.einsum("ab,...ba->...", A, rho)


def pair_correlations(rho):
    """Correlation matrix C_ij = <sigma^+_i sigma^-_j> = Tr(sigma^+_i sigma^-_j rho).

    Args: rho, density matrix (d x d) or array of them (nt, d, d), d = 2^N.
    Returns: complex array (N, N) or (nt, N, N); dimensionless.
    """
    N = int(np.log2(rho.shape[-1]))
    sm, sp, _ = local_ops(N)
    C = np.zeros(rho.shape[:-2] + (N, N), dtype=complex)
    for i in range(N):
        for j in range(N):
            C[..., i, j] = expect((sp[i] @ sm[j]).toarray(), rho)
    return C


def emission_rate(rho, Gamma):
    """Photon emission rate R = sum_ij Gamma_ij <sigma^+_j sigma^-_i>.

    Args: rho, density matrix (d x d) or array (nt, d, d); Gamma, (N, N) matrix.
    Returns: R (float or array of length nt), units of Gamma.
             The power is I = hbar*omega_0 * R.
    """
    C = pair_correlations(rho)
    # Emission rate: R = sum_ij Gamma_ij C_ji
    return np.einsum("ij,...ji->...", Gamma, C).real


# =============================================================================
# I.5 Population ladders
# =============================================================================

def rates_independent(N):
    """Ladder rates of independent emitters, r^ind_m = Gamma m.

    Args: N, number of emitters.
    Returns: array of length N+1 indexed by m = 0..N, units of Gamma.
    """
    # Independent decay: rate proportional to the number of excited atoms
    return GAMMA * np.arange(N + 1)


def rates_dicke(N, J=None):
    """Ladder rates of the collective (Dicke) decay in the block of total spin J.

    Args: N, number of emitters; J, total spin (default N/2, symmetric block).
    Returns: array of length 2J+1 indexed by k = M + J; for J = N/2, k = m.
             Units of Gamma.
    """
    if J is None:
        J = N / 2
    M = np.arange(-J, J + 1)
    # Dicke rates: Gamma (J+M)(J-M+1) = Gamma m (N-m+1) for J = N/2
    return GAMMA * (J + M) * (J - M + 1)


def ladder_matrix(r):
    """Rate matrix W of the ladder dp_m/dt = r_{m+1} p_{m+1} - r_m p_m.

    Args: r, rates indexed by level (r[0] = 0).
    Returns: (n, n) bidiagonal array W with dp/dt = W p, units of Gamma.
    """
    # Rate equation: -r_m on the diagonal, r_{m+1} just above it
    return -np.diag(r) + np.diag(r[1:], k=1)


def evolve_ladder(r, p0, t):
    """Populations p(t) = exp(W t) p(0) of a ladder.

    Args: r, ladder rates; p0, initial populations;
          t, uniform time grid (units of 1/Gamma).
    Returns: array (len(t), len(r)) with p_m(t).
    """
    W = ladder_matrix(r)
    # Matrix exponential (W has Jordan blocks, do not diagonalise)
    return expm_multiply(W, p0, start=t[0], stop=t[-1], num=len(t), endpoint=True)


def p_binomial(N, t):
    """Populations of independent emitters starting fully inverted.

    Args: N, number of emitters; t, times (units of 1/Gamma).
    Returns: array (len(t), N+1) with p_m(t).
    """
    m = np.arange(N + 1)
    s = np.exp(-GAMMA * t)[:, None]                   # survival probability
    # Binomial law of independent decay
    return comb(N, m) * s**m * (1 - s) ** (N - m)


def intensity_N2(t):
    """Exact Dicke power for N = 2, units of hbar*omega_0*Gamma."""
    # Exact solution of the N = 2 ladder
    return 2 * HBAR_OMEGA0 * GAMMA * np.exp(-2 * GAMMA * t) * (1 + 2 * GAMMA * t)


def intensity_N3(t):
    """Exact Dicke power for N = 3, units of hbar*omega_0*Gamma."""
    # Exact solution of the N = 3 ladder
    return HBAR_OMEGA0 * GAMMA * (24 * np.exp(-4 * GAMMA * t) - 21 * np.exp(-3 * GAMMA * t)
                                  + 36 * GAMMA * t * np.exp(-3 * GAMMA * t))


def initial_slope(N):
    """Initial slope dR/dt at t = 0 of the Dicke burst from |e>^N, units of Gamma^2."""
    # dR/dt(0) = r_N (r_{N-1} - r_N)
    return N * (N - 2) * GAMMA**2


def multiplicity(N, J):
    """Number of copies d_J of the block of total spin J.

    Args: N, number of emitters; J, total spin.
    Returns: integer d_J.
    """
    k = int(round(N / 2 - J))
    # d_J = C(N, N/2 - J) - C(N, N/2 - J - 1)
    return comb(N, k, exact=True) - comb(N, k - 1, exact=True)


# =============================================================================
# I.6 Mean-field pulse
# =============================================================================

def delay_meanfield(N):
    """Mean-field delay t_D of the burst, with tipping angle theta0 = 2/sqrt(N).

    Args: N, number of emitters.
    Returns: t_D in units of 1/Gamma.
    """
    theta0 = 2 / np.sqrt(N)                           # effective initial tipping angle from quantum fluctuations
    # Mean-field delay: t_D = 2/(N Gamma) ln cot(theta0/2)
    return 2 / (N * GAMMA) * np.log(1 / np.tan(theta0 / 2))


def intensity_meanfield(t, N):
    """Mean-field (hyperbolic-secant) superradiant pulse.

    Args: t, times (units of 1/Gamma); N, number of emitters.
    Returns: I_MF(t) in units of hbar*omega_0*Gamma.
    """
    tD = delay_meanfield(N)
    # Hyperbolic-secant pulse
    return HBAR_OMEGA0 * GAMMA * N**2 / 4 / np.cosh(N * GAMMA / 2 * (t - tD)) ** 2


def fwhm_meanfield(N):
    """Full width at half maximum of the mean-field pulse, units of 1/Gamma."""
    # FWHM of sech^2: 4 ln(1 + sqrt 2) / (N Gamma)
    return 4 * np.log(1 + np.sqrt(2)) / (N * GAMMA)


# =============================================================================
# I.7 Quantum-jump trajectories
# =============================================================================

def ladder_trajectory(r, rng):
    """One quantum-jump realisation of the ladder, starting from the top level.

    Args: r, ladder rates (r[0] = 0); rng, numpy random generator.
    Returns: array with the emission times of the photons (units of 1/Gamma).
    """
    # Waiting time at level m is exponential with mean 1/r_m
    waits = rng.exponential(1 / r[:0:-1])             # levels m = top .. 1
    return np.cumsum(waits)


def delay_samples(N, n_traj, rng):
    """Samples of the time T to reach the middle of the Dicke ladder (N even).

    Args: N, even number of emitters; n_traj, number of samples; rng, random generator.
    Returns: array of n_traj delays (units of 1/Gamma).
    """
    r = rates_dicke(N)[N // 2 + 1:]                   # levels m = N/2+1 .. N
    # T = sum of independent exponential waiting times
    return rng.exponential(1 / r, size=(n_traj, len(r))).sum(axis=1)


def delay_mean_var(N):
    """Exact mean and variance of the delay T (N even).

    Args: N, even number of emitters.
    Returns: <T> (units of 1/Gamma) and Var(T) (units of 1/Gamma^2).
    """
    r = rates_dicke(N)[N // 2 + 1:]
    # Mean and variance of a sum of independent exponentials
    return np.sum(1 / r), np.sum(1 / r**2)


# =============================================================================
# I.8 Single-excitation sector and subradiance
# =============================================================================

def heff_modes(Gamma, Omega):
    """Collective single-excitation modes of H_eff/hbar = Omega - (i/2) Gamma.

    Args: Gamma, Omega, (N, N) matrices in units of Gamma.
    Returns: decay rates (ascending, units of Gamma), frequency shifts
             (units of Gamma) and eigenvectors (columns), in the same order.
    """
    # Eigenvalue lambda = shift - (i/2) rate
    lam, vecs = np.linalg.eig(Omega - 0.5j * Gamma)
    rates, shifts = -2 * lam.imag, lam.real
    order = np.argsort(rates)
    return rates[order], shifts[order], vecs[:, order]


def two_atom_rates(Gamma12):
    """Decay rates of the symmetric |+> and antisymmetric |-> states of two atoms.

    Args: Gamma12, cross decay rate (units of Gamma).
    Returns: (Gamma + Gamma12, Gamma - Gamma12), units of Gamma.
    """
    # Symmetric (superradiant) and antisymmetric (subradiant) states
    return GAMMA + Gamma12, GAMMA - Gamma12


def emission_rate_single(c, Gamma):
    """Emission rate of the single-excitation state sum_j c_j sigma^+_j |G>.

    Args: c, normalised amplitudes (length N); Gamma, (N, N) matrix.
    Returns: R_c in units of Gamma.
    """
    # R_c = c^dag Gamma c
    return np.real(np.conj(c) @ Gamma @ c)


# =============================================================================
# I.9 Local decay and dephasing
# =============================================================================

def piqs_model(N, Gamma=GAMMA, gamma=0.0, gamma_phi=0.0):
    """Dicke model with local decay and dephasing, built with PIQS.

    Args: N, number of emitters; Gamma, collective rate; gamma, local decay rate;
          gamma_phi, local dephasing rate (all in units of Gamma).
    Returns: L, sparse Liouvillian in the Dicke basis (use it with evolve);
             rho0, fully inverted initial state; Jz and JpJm = J_+ J_-
             (dense arrays in the Dicke basis). The basis starts with the
             symmetric block J = N/2 (its first N+1 states).
    """
    # Local decay gamma D[sigma^-_i] and dephasing (gamma_phi/2) D[sigma^z_i]; PIQS writes dephasing with sigma^z/2, hence dephasing = 2 gamma_phi
    model = piqs.Dicke(N, collective_emission=Gamma, emission=gamma, dephasing=2 * gamma_phi)
    L = model.liouvillian().data_as("csr_matrix")
    rho0 = piqs.excited(N).full()
    Jz = piqs.jspin(N, "z").full()
    JpJm = (piqs.jspin(N, "+") * piqs.jspin(N, "-")).full()
    return L, rho0, Jz, JpJm


def burst_slope(Gamma):
    """Initial slope of the emission rate from the fully inverted state.

    Args: Gamma, (N, N) matrix of decay rates.
    Returns: dR/dt(0) in units of Gamma^2 (> 0 means a burst).
    """
    N = Gamma.shape[0]
    off = Gamma - np.diag(np.diag(Gamma))             # off-diagonal part
    # Burst criterion: sum_{i != j} Gamma_ij^2 - N Gamma^2
    return np.sum(off**2) - N * GAMMA**2


def threshold_heuristic(N, Gamma=GAMMA, gamma=0.0, gamma_phi=0.0):
    """Margin of the heuristic burst threshold N Gamma > gamma + 2 gamma_phi.

    Args: N, number of emitters; Gamma, gamma, gamma_phi in units of Gamma.
    Returns: N Gamma - (gamma + 2 gamma_phi), units of Gamma (> 0 means burst expected).
    """
    # Collective gain must exceed local losses
    return N * Gamma - (gamma + 2 * gamma_phi)


# =============================================================================
# I.10 Pulse analysis
# =============================================================================

def pulse_metrics(t, I):
    """Peak power, time of the peak, FWHM and radiated energy of a single-peaked pulse.

    Args: t, times (units of 1/Gamma); I, power (units of hbar*omega_0*Gamma).
    Returns: dict with I_max, t_max, fwhm (units of 1/Gamma) and energy
             (units of hbar*omega_0). If the peak is at t[0], the FWHM is
             measured from t[0]. The pulse must fall below half maximum before t[-1].
    """
    k = np.argmax(I)
    half = I[k] / 2
    above = np.where(I >= half)[0]
    a, b = above[0], above[-1]
    # Linear interpolation of the two half-maximum crossings
    t_left = t[0] if a == 0 else np.interp(half, [I[a - 1], I[a]], [t[a - 1], t[a]])
    t_right = np.interp(half, [I[b + 1], I[b]], [t[b + 1], t[b]])
    return {"I_max": I[k], "t_max": t[k], "fwhm": t_right - t_left,
            "energy": np.trapezoid(I, t)}
