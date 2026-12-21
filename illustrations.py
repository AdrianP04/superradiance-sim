"""Conceptual figures for the superradiance work (QuTiP + matplotlib).

  F1_geometry_coupling   chain geometry vs wavelength and matrix Gamma_ij / Gamma
  F2_two_atom_scheme     two-atom collective levels: superradiant / subradiant channels
  F3_dicke_populations   populations of the Dicke states |D_m>: collective vs independent (N = 10)
  F4_husimi_sphere       Husimi Q function of the collective spin on the Bloch sphere (N = 10)

F1 and F2 evaluate closed formulas (no dynamics). F3 and F4 solve the master equation
d(rho)/dt = Gamma D[J_-] rho with QuTiP (mesolve) in the symmetric block J = N/2.
Run from the project folder:  python illustrations.py   (needs superradiance.py, qutip, matplotlib)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import qutip as qt
from matplotlib.patches import FancyArrowPatch

from superradiance import evolve_ladder, gamma_matrix, p_binomial, positions_chain, rates_dicke

FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#9c9c9c"
plt.rcParams.update({
    "figure.figsize": (6.4, 4.0), "font.size": 11, "lines.linewidth": 2,
    "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.bbox": "tight", "figure.constrained_layout.use": True,
})
GAMMA = 1.0


# ----------------------------------------------------------------------------------------------
# Shared: exact evolution of the symmetric block with QuTiP
# ----------------------------------------------------------------------------------------------
def dicke_evolution(N, times):
    """Solve rho' = Gamma D[J_-] rho in the block J = N/2, from the fully inverted state.

    Returns the list of density matrices, the emitted power R(t)/Gamma = <J_+ J_->,
    and the populations p_m(t) of |D_m> (m = number of excitations, index m = 0..N).
    QuTiP orders the basis |J,M> with M = J first, so index k has M = J - k and m = N - k.
    times must start at 0 (mesolve starts at times[0]).
    """
    J = N / 2
    Jm, Jp, Jz = qt.jmat(J, "-"), qt.jmat(J, "+"), qt.jmat(J, "z")
    psi0 = qt.basis(int(2 * J + 1), 0)                      # |J, +J> = all atoms excited
    res = qt.mesolve(0 * Jz, psi0, times, c_ops=[np.sqrt(GAMMA) * Jm], e_ops=[Jp * Jm],
                     options={"store_states": True, "atol": 1e-12, "rtol": 1e-10})
    rho = res.states
    pops = np.array([np.real(np.diag(r.full()))[::-1] for r in rho])   # reorder to m = 0..N
    return rho, np.real(res.expect[0]) * GAMMA, pops


# ----------------------------------------------------------------------------------------------
# F1. Geometry versus wavelength and coupling matrix Gamma_ij
# ----------------------------------------------------------------------------------------------
def fig_geometry(N=6, spacings=(0.05, 0.3, 1.0)):
    fig, axs = plt.subplots(2, 3, figsize=(9.0, 5.0), gridspec_kw={"height_ratios": [0.6, 1.0]})
    x = np.linspace(-0.4, 5.4, 600)
    for k, d in enumerate(spacings):
        ax = axs[0, k]
        ax.plot(x, 0.35 * np.sin(2 * np.pi * x) - 0.9, color=GREY, lw=1.2)
        ax.annotate("", xy=(1.0, -1.45), xytext=(0.0, -1.45), arrowprops=dict(arrowstyle="<->", lw=1))
        ax.text(0.5, -1.75, r"$\lambda_0$", ha="center", va="top")
        pos = positions_chain(N, d)[:, 0]
        ax.plot(pos, np.zeros(N), "o", ms=7, mfc=COLORS[0], mec="k", mew=0.8, zorder=3)
        for p in pos:
            ax.annotate("", xy=(p, 0.55), xytext=(p, 0.1),
                        arrowprops=dict(arrowstyle="-|>", color=COLORS[1], lw=1.2), zorder=4)
        ax.set_xlim(-0.4, 5.4)
        ax.set_ylim(-2.1, 0.9)
        ax.set_title(rf"$d={d}\,\lambda_0$")
        ax.axis("off")
    for k, d in enumerate(spacings):
        ax = axs[1, k]
        G = gamma_matrix(positions_chain(N, d))
        im = ax.imshow(G, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(N), range(1, N + 1))
        ax.set_yticks(range(N), range(1, N + 1))
        ax.set_xlabel(r"$j$")
        if k == 0:
            ax.set_ylabel(r"$i$")
    fig.colorbar(im, ax=axs[1, :], shrink=0.85, label=r"$\Gamma_{ij}/\Gamma$")
    fig.savefig(FIG_DIR / "F1_geometry_coupling.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# F2. Two-atom collective levels
# ----------------------------------------------------------------------------------------------
def fig_two_atoms():
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 4.2))
    cases = [(r"$d\ll\lambda_0$:  $\Gamma_{12}\simeq\Gamma$", 1.0, 1.0),
             (r"$d\gg\lambda_0$:  $\Gamma_{12}\simeq0$", 0.0, 0.0)]
    xs = {"ee": 5.0, "S": 2.2, "A": 7.8, "gg": 5.0}
    for ax, (title, g12, shift) in zip(axs, cases):
        ax.set_xlim(-0.5, 10.5)
        ax.set_ylim(-0.4, 8.4)
        ax.axis("off")
        ax.set_title(title, fontsize=11)
        lv = {"ee": 7.5, "S": 4.2 + 0.9 * shift, "A": 4.2 - 0.9 * shift, "gg": 0.6}
        lab = {"ee": r"$|ee\rangle$", "S": r"$|S\rangle$", "A": r"$|A\rangle$", "gg": r"$|gg\rangle$"}
        for key in lv:
            ax.plot([xs[key] - 1.0, xs[key] + 1.0], [lv[key]] * 2, color="k", lw=2)
            side = -1 if key == "S" else 1
            ax.text(xs[key] + side * 1.15, lv[key], lab[key], ha="right" if side < 0 else "left",
                    va="center", fontsize=11)
        gp, gm = 1 + g12, 1 - g12                              # Gamma_pm / Gamma
        arrows = [("ee", (4.3, 7.4), "S", (2.9, None), gp, (-0.2, 0.15), "right"),
                  ("ee", (5.7, 7.4), "A", (7.1, None), gm, (0.2, 0.15), "left"),
                  ("S", (2.9, None), "gg", (4.3, 0.75), gp, (-0.2, -0.15), "right"),
                  ("A", (7.1, None), "gg", (5.7, 0.75), gm, (0.2, -0.15), "left")]
        for a, pa, b, pb, g, off, ha in arrows:
            ya = pa[1] if pa[1] is not None else lv[a] - 0.12
            yb = pb[1] if pb[1] is not None else lv[b] + 0.12
            col = COLORS[1] if g > 1 else (COLORS[0] if g > 0 else GREY)
            ax.add_patch(FancyArrowPatch((pa[0], ya), (pb[0], yb), arrowstyle="-|>", mutation_scale=14,
                                         lw=0.6 + 2.6 * g, color=col, ls="-" if g > 0 else (0, (3, 3))))
            ax.text((pa[0] + pb[0]) / 2 + off[0], (ya + yb) / 2 + off[1], rf"${g:g}\,\Gamma$",
                    ha=ha, va="center", fontsize=10)
        if shift:
            ax.annotate("", xy=(5.0, lv["S"]), xytext=(5.0, lv["A"]), arrowprops=dict(arrowstyle="<->", lw=1))
            ax.text(5.15, 4.2, r"$2\hbar\Omega_{12}$", ha="left", va="center", fontsize=10)
    fig.savefig(FIG_DIR / "F2_two_atom_scheme.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# F3. Populations of the Dicke states: collective versus independent emission
# ----------------------------------------------------------------------------------------------
def fig_populations(N=10, times=(0.05, 0.15, 0.22, 0.40)):
    """Populations p_m of the Dicke states, computed with the ladder functions of superradiance.py
    (rates_dicke, evolve_ladder, p_binomial); the QuTiP master equation is used only as a check."""
    t = np.round(np.arange(0.0, max(times) + 1e-9, 0.01), 10)      # uniform grid starting at 0
    p0 = np.eye(N + 1)[N]                                          # fully inverted, m = N
    p_col = evolve_ladder(rates_dicke(N), p0, t)
    p_ind = p_binomial(N, t)
    idx = [int(np.argmin(abs(t - x))) for x in times]
    _, _, pops_qt = dicke_evolution(N, t)
    assert np.allclose(p_col, pops_qt, atol=1e-6), "ladder and master equation disagree"
    m = np.arange(N + 1)
    fig, axs = plt.subplots(2, len(times), figsize=(9.0, 4.6), sharex=True, sharey=True)
    for k, (x, i) in enumerate(zip(times, idx)):
        axs[0, k].bar(m, p_ind[i], color=GREY, edgecolor="k", lw=0.4)
        axs[1, k].bar(m, p_col[i], color=COLORS[0], edgecolor="k", lw=0.4)
        axs[0, k].set_title(rf"$\Gamma t={x}$")
        axs[0, k].axvline(float(m @ p_ind[i]), color="k", lw=0.8, ls="--")
        axs[1, k].axvline(float(m @ p_col[i]), color="k", lw=0.8, ls="--")
        axs[1, k].set_xlabel(r"excitations $m$")
    axs[0, 0].set_ylabel("independent\n" + r"$p_m$ (binomial)")
    axs[1, 0].set_ylabel("collective\n" + r"$p_m=\langle D_m|\rho|D_m\rangle$")
    axs[0, 0].set_xticks(m[::2])
    fig.savefig(FIG_DIR / "F3_dicke_populations.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# F4. Husimi Q function on the collective Bloch sphere
# ----------------------------------------------------------------------------------------------
def fig_husimi(N=20):
    tl = np.linspace(0, 0.6, 301)
    rho_all, R, _ = dicke_evolution(N, tl)
    tp = tl[np.argmax(R)]                                      # time of the burst maximum
    isel = [int(np.argmin(abs(tl - t))) for t in (0.0, 0.5 * tp, tp, 2.5 * tp)]
    theta = np.linspace(0, np.pi, 91)
    phi = np.linspace(0, 2 * np.pi, 121)
    TH, PH = np.meshgrid(theta, phi, indexing="ij")
    X, Y, Z = np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)
    # Q is independent of phi (the states are mixtures of Dicke states), so one meridian is enough
    Qmer = np.array([qt.spin_q_function(r, theta, [0.0])[0][0] for r in rho_all])    # (time, theta)
    qmax = Qmer.max()
    cmap = plt.get_cmap("YlGnBu")
    cols = [COLORS[2], COLORS[0], COLORS[1], COLORS[6]]
    fig = plt.figure(figsize=(9.2, 8.2), layout="constrained")
    gs = fig.add_gridspec(3, 4, height_ratios=[1.3, 0.9, 0.7])
    for k, i in enumerate(isel):
        ax = fig.add_subplot(gs[0, k], projection="3d")
        Qs = np.tile(Qmer[i][:, None], (1, len(phi)))          # extend to the whole sphere
        ax.plot_surface(X, Y, Z, facecolors=cmap(Qs / qmax), rstride=1, cstride=1,
                        linewidth=0, antialiased=False, shade=False)
        eq = np.linspace(0, 2 * np.pi, 200)
        ax.plot(np.cos(eq), np.sin(eq), 0 * eq, color="k", lw=0.6, alpha=0.6)
        ax.plot([0, 0], [0, 0], [-1.3, 1.3], color="k", lw=0.7)
        ax.text(0, 0, 1.4, r"$|e\rangle^{\otimes N}$", ha="center", fontsize=9)
        ax.text(0, 0, -1.6, r"$|g\rangle^{\otimes N}$", ha="center", fontsize=9)
        ax.set_axis_off()
        ax.set_box_aspect((1, 1, 1), zoom=1.5)
        ax.view_init(elev=22, azim=-55)
        ax.set_title(rf"$\Gamma t={tl[i]:.3f}$", color=cols[k], fontsize=11, pad=-2)
    ax2 = fig.add_subplot(gs[1, :])
    im = ax2.imshow(Qmer.T / qmax, origin="upper", aspect="auto", cmap=cmap, vmin=0, vmax=1,
                    extent=[tl[0], tl[-1], -1, 1])                     # y axis: cos(theta) from +1 (top) to -1
    ax2.set_ylim(-1, 1)
    ax2.set_ylabel(r"$\cos\theta$")
    for i, c in zip(isel, cols):
        ax2.axvline(tl[i], color=c, lw=2)
    ax2.tick_params(labelbottom=False)
    fig.colorbar(im, ax=ax2, pad=0.01, label=r"$Q/Q_{\max}$")
    ax3 = fig.add_subplot(gs[2, :], sharex=ax2)
    ax3.plot(tl, R, color="k")
    for i, c in zip(isel, cols):
        ax3.plot([tl[i]], [R[i]], "o", color=c, ms=9, mec="k", zorder=5)
    ax3.set_xlabel(r"$\Gamma t$")
    ax3.set_ylabel(r"$R/(\Gamma\hbar\omega_0)$")
    ax3.set_xlim(tl[0], tl[-1])
    fig.savefig(FIG_DIR / "F4_husimi_sphere.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# F5. Collective Bloch sphere with QuTiP (mean-field vector of the collective spin)
# ----------------------------------------------------------------------------------------------
def fig_bloch_qutip(J=3, theta0=0.3):
    """Mean-field collective Bloch vector at three stages of the burst, drawn with qutip.Bloch.

    Poles: |e>^N (north) and |g>^N (south). Grey circles: latitudes M/J of the Dicke states |J,M>
    (J = N/2 = 3 as an example). Red arrow: <J>/J. Black line: mean-field trajectory.
    The emitted power is proportional to sin^2(theta).
    """
    stages = [(theta0, r"start: $\theta\simeq0$"), (np.pi / 2, r"burst: $\theta=\pi/2$"),
              (np.pi - theta0, r"end: $\theta\simeq\pi$")]
    fig = plt.figure(figsize=(9.6, 3.8), layout="constrained")
    th = np.linspace(theta0, np.pi - theta0, 120)
    phi = np.linspace(0, 2 * np.pi, 120)
    for k, (t, title) in enumerate(stages):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        b = qt.Bloch(fig=fig, axes=ax)
        b.view = [-90, 14]
        b.sphere_alpha = 0.10
        b.frame_alpha = 0.06
        b.font_size = 11
        b.xlabel, b.ylabel = ["", ""], ["", ""]
        b.xlpos = b.ylpos = [0, 0]
        b.zlabel = [r"$|e\rangle^{\otimes N}$", r"$|g\rangle^{\otimes N}$"]
        b.zlpos = [1.28, -1.42]
        b.vector_color = ["#ec4647"]
        b.vector_width = 5
        b.point_marker = ["o"]
        b.point_size = [3]
        for M in range(-J, J + 1):                              # latitude of |J, M>
            zc = M / J
            r = np.sqrt(max(1 - zc**2, 0.0))
            b.add_points([r * np.cos(phi), r * np.sin(phi), zc * np.ones_like(phi)], meth="l", colors=[GREY], alpha=0.8)
        b.add_points([0 * th, np.sin(th), np.cos(th)], meth="l", colors=["k"])   # mean-field trajectory
        b.add_vectors([0.0, np.sin(t), np.cos(t)])
        b.render()
        ax.set_title(title + "\n" + rf"power $\propto\sin^2\theta={np.sin(t)**2:.2f}$", fontsize=11, pad=16)
    fig.savefig(FIG_DIR / "F5_bloch_qutip.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_geometry()
    fig_two_atoms()
    fig_populations()
    fig_husimi()
    fig_bloch_qutip()
    print("saved to", FIG_DIR.resolve())
