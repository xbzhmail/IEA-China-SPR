"""Solve the SPR games on the 50-million-barrel grid (Section 3.4).

    python solve_equilibria.py
    python solve_equilibria.py p10_case2 --restart-low-risk
    python solve_equilibria.py p10_case2_second

Solutions are written to a separate directory, rebuilt/. The archived
equilibria/ remain unchanged. Set SPR_WORKERS to limit parallel solves.
The evaluation programs read the full conditional strategies (x and rho).

A solution gives the probability of each IEA action in every state (x) and the
probability of each Chinese action after every IEA action (rho). In almost all
states one action has probability one. A planner is the special case of a
leader-follower game in which both players minimize the joint cost.

Method
  1. Every player chooses each action with a logit probability that falls with
     the action's expected cost; eta (USD million) measures the smoothing. The
     smoothed game has the unknowns W_k(S1', S2'), the expected cost of player k
     next year for every pair of next stocks, and, with simultaneous moves, the
     expected cost of each Chinese action.
  2. Starting from eta = 60, eta is lowered with Newton's method, and with damped
     best responses where Newton's method fails, as long as this succeeds.
  3. If eta is not yet close to zero, the path of smoothed equilibria is followed
     by pseudo-arclength continuation until it is.
  4. The actions used at the end of the path define a system of exact optimality
     and indifference conditions, which is solved by Newton's method. The result
     is accepted only if no player can gain in any state.
  5. If the path of a simultaneous-move game has not come close to zero after
     MAXSTEPS steps, step 4 starts from the point with the smallest eta. While some
     states violate the conditions, the actions used in a random part of them are
     replaced by an equilibrium of the one-period game in that state (search).
     The random search uses a fixed seed.
  6. If continuation stalls in low-risk Case II, use the action supports
     of the reported equilibrium to initialize the unsmoothed Newton step.
     The alternative equilibrium in footnote 5 always starts from parameters.
     --restart-low-risk selects that step directly for this configuration.
"""

import os
import sys

# Use one BLAS thread per worker for the many small linear systems.
for thread_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[thread_var] = "1"
import time
from itertools import combinations

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from numba import njit
from model import experiments, NASH, PLANNER
from second_equilibrium import alternative

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "rebuilt")
N1, N2 = 33, 13  # stock levels of the IEA and China
C, NS = N1 * N2, 2 * N1 * N2  # stock pairs, states
MAXSTEPS = 600  # of the path of a simultaneous-move game

# Each policy is computed once. The evaluator tests every reuse separately.
GAMES = {spec.name: spec for spec in experiments() if spec.reuse is None}
# Section 3.4, footnote 5. Only the numerical continuation settings differ.
GAMES["p10_case2_second"] = alternative(GAMES["p10_case2"])


# ------------------------------------------------------------------ model --
def build(spec):
    """Costs and feasible actions; the same as spr_params and spr_build_model.
    States: IEA stock fastest, then China's stock, then the market state."""
    P = dict(
        q=37300.0,
        Pb=70.0,
        eps=-2 * spec.elasticity,
        delta=0.95,
        lam=0.10,
        p=spec.p,
        theta=(0.16, 0.125),
        h=(spec.h1, 2.5),
        cap=(1600, 600),
        acq=(300, 100),
        rel=(1000, 500),
        rho=100,
        step=50,
    )
    a = P["q"] / 2
    b = (P["q"] - a) * P["Pb"] ** P["eps"]
    U, W = P["step"] * np.arange(N1), P["step"] * np.arange(N2)
    S1, S2 = np.tile(U, 2 * N2), np.tile(np.repeat(W, N1), 2)
    dis = np.repeat([False, True], C)
    lo1, hi1 = np.maximum(0, S1 - P["rel"][0]), np.minimum(P["cap"][0], S1 + P["acq"][0])
    if spec.target is not None:
        floor = np.minimum(spec.target, S1 + P["rho"])
        lo1 = np.where(dis, lo1, np.maximum(lo1, floor))
    if spec.min_release is not None:
        ceiling = np.maximum(0, S1 - spec.min_release)
        hi1 = np.where(dis, np.minimum(hi1, ceiling), hi1)
    lo2, hi2 = np.maximum(0, S2 - P["rel"][1]), np.minimum(P["cap"][1], S2 + P["acq"][1])
    B = np.stack([lo1, hi1, lo2, hi2], 1) // P["step"]
    s1, s2 = U[None, :, None] - S1[:, None, None], W[None, None, :] - S2[:, None, None]
    net = P["q"] * (1 - P["lam"] * dis)[:, None, None] - s1 - s2 - a
    if net.min() <= 0:
        raise ValueError("Undefined price on the transaction grid")
    price = (net / b) ** (-1 / P["eps"])
    loss = a * (price - P["Pb"]) + b / (1 - P["eps"]) * (
        price ** (1 - P["eps"]) - P["Pb"] ** (1 - P["eps"])
    )
    C1 = P["theta"][0] * loss + s1 * price + P["h"][0] * U[None, :, None]
    C2 = P["theta"][1] * loss + s2 * price + P["h"][1] * W[None, None, :]
    return dict(C1=C1, C2=C2, B=B.astype(np.int64), p=P["p"], d=P["delta"], S1=S1, S2=S2)


def args(M):
    return M["C1"], M["C2"], M["B"], M["p"], M["d"]


def next_cost(V1, V2, p):
    return np.r_[(1 - p) * V1[:C] + p * V1[C:], (1 - p) * V2[:C] + p * V2[C:]]


K = np.arange(N1)[:, None] + N1 * np.arange(N2)[None, :]


def shifted(M, V1, V2):
    """The same game with costs measured relative to V1, V2 (less rounding error)."""
    X = next_cost(V1, V2, M["p"])
    N = dict(M)
    N["C1"] = M["C1"] + M["d"] * X[:C][K][None] - V1[:, None, None]
    N["C2"] = M["C2"] + M["d"] * X[C:][K][None] - V2[:, None, None]
    return N, X


# ------------------------------------------- smoothed game, IEA moves first --
@njit(cache=True)
def leader_system(W, C1, C2, B, p, d, eta, I_, J_, X_):
    """Smoothed expected costs F(W), dF/dlog(eta), triplets of dF/dW and strategies."""
    F = np.zeros(2 * C)
    G = np.zeros(2 * C)
    nz = 0
    V1 = np.zeros(NS)
    V2 = np.zeros(NS)
    PP = np.zeros((NS, N1))
    RR = np.zeros((NS, N1, N2))
    Q1 = np.empty((N1, N2))
    Q2 = np.empty((N1, N2))
    L1 = np.empty(N1)
    L2 = np.empty(N1)
    D1 = np.empty(N1)
    D2 = np.empty(N1)
    for s in range(NS):
        a0, a1, b0, b1 = B[s]
        row = s % C
        wt = (1 - p) if s < C else p
        R = RR[s]
        P = PP[s]
        for u in range(a0, a1 + 1):  # China's reply to u
            mn = 1e300
            for w in range(b0, b1 + 1):
                Q2[u, w] = C2[s, u, w] + d * W[C + u + N1 * w]
                mn = min(mn, Q2[u, w])
            z = 0.0
            for w in range(b0, b1 + 1):
                t = (Q2[u, w] - mn) / eta
                if t < 36:
                    R[u, w] = np.exp(-t)
                    z += R[u, w]
            x = 0.0
            y = 0.0
            for w in range(b0, b1 + 1):
                if R[u, w] > 0:
                    R[u, w] /= z
                    Q1[u, w] = C1[s, u, w] + d * W[u + N1 * w]
                    x += R[u, w] * Q1[u, w]
                    y += R[u, w] * (Q2[u, w] - mn)
            y += mn
            L1[u] = x
            L2[u] = y
            dx = 0.0
            dy = 0.0
            for w in range(b0, b1 + 1):
                if R[u, w] > 0:
                    t = R[u, w] * (Q2[u, w] - y) / eta
                    dx += t * (Q1[u, w] - x)
                    dy += t * (Q2[u, w] - y)
            D1[u] = dx
            D2[u] = dy
        mn = L1[a0 : a1 + 1].min()
        z = 0.0  # the IEA's choice
        for u in range(a0, a1 + 1):
            t = (L1[u] - mn) / eta
            if t < 36:
                P[u] = np.exp(-t)
                z += P[u]
        v1 = 0.0
        v2 = 0.0
        m1 = 0.0
        for u in range(a0, a1 + 1):
            if P[u] > 0:
                P[u] /= z
                v1 += P[u] * (L1[u] - mn)
                v2 += P[u] * L2[u]
                m1 += P[u] * D1[u]
        v1 += mn
        g1 = 0.0
        g2 = 0.0
        V1[s] = v1
        V2[s] = v2
        h = wt * d
        for u in range(a0, a1 + 1):
            if P[u] == 0:
                continue
            t = P[u] * ((L1[u] - v1) - (D1[u] - m1)) / eta
            g1 += t * (L1[u] - v1) + P[u] * D1[u]
            g2 += t * (L2[u] - v2) + P[u] * D2[u]
            d11 = P[u] - P[u] * (L1[u] - v1) / eta
            d21 = -P[u] * (L2[u] - v2) / eta
            d22 = P[u]
            for w in range(b0, b1 + 1):
                r = R[u, w]
                if P[u] * r > 1e-17:
                    k = u + N1 * w
                    a = -r * (Q1[u, w] - L1[u]) / eta
                    b = r - r * (Q2[u, w] - L2[u]) / eta
                    I_[nz] = row
                    J_[nz] = k
                    X_[nz] = h * d11 * r
                    I_[nz + 1] = row
                    J_[nz + 1] = C + k
                    X_[nz + 1] = h * d11 * a
                    I_[nz + 2] = C + row
                    J_[nz + 2] = k
                    X_[nz + 2] = h * d21 * r
                    I_[nz + 3] = C + row
                    J_[nz + 3] = C + k
                    X_[nz + 3] = h * (d21 * a + d22 * b)
                    nz += 4
        F[row] += wt * v1
        F[C + row] += wt * v2
        G[row] += wt * g1
        G[C + row] += wt * g2
    return F, G, nz, V1, V2, PP, RR


@njit(cache=True)
def logit(c, i0, i1, eta, out):
    """out[i0..i1] = choice probabilities for the costs c."""
    mn = 1e300
    z = 0.0
    for i in range(i0, i1 + 1):
        mn = min(mn, c[i])
    for i in range(i0, i1 + 1):
        t = (c[i] - mn) / eta
        out[i] = np.exp(-t) if t < 40 else 0.0
        z += out[i]
    for i in range(i0, i1 + 1):
        out[i] /= z


@njit(cache=True)
def leader_damped(W, P, R, C1, C2, B, p, d, eta, f1, f2, T):
    """T rounds in which strategies move by the fractions f1, f2 towards smoothed replies."""
    L = np.empty(N1)
    q = np.empty(N2)
    t1 = np.empty(N1)
    t2 = np.empty(N2)
    for _ in range(T):
        F = np.zeros(2 * C)
        for s in range(NS):
            a0, a1, b0, b1 = B[s]
            row = s % C
            wt = (1 - p) if s < C else p
            v1 = 0.0
            v2 = 0.0
            for u in range(a0, a1 + 1):
                for w in range(b0, b1 + 1):
                    q[w] = C2[s, u, w] + d * W[C + u + N1 * w]
                logit(q, b0, b1, eta, t2)
                x = 0.0
                y = 0.0
                for w in range(b0, b1 + 1):
                    R[s, u, w] += f2 * (t2[w] - R[s, u, w])
                    x += R[s, u, w] * (C1[s, u, w] + d * W[u + N1 * w])
                    y += R[s, u, w] * q[w]
                L[u] = x
                v1 += P[s, u] * x
                v2 += P[s, u] * y
            logit(L, a0, a1, eta, t1)
            for u in range(a0, a1 + 1):
                P[s, u] += f1 * (t1[u] - P[s, u])
            F[row] += wt * v1
            F[C + row] += wt * v2
        W[:] = F


# ---------------------------------------- smoothed game, simultaneous moves --
@njit(cache=True)
def nash_system(Z, off, C1, C2, B, p, d, eta, I_, J_, X_):
    """Residuals in (W, e), their derivative in log(eta), Jacobian triplets and
    strategies; e holds China's expected cost of every action in every state."""
    H = np.zeros(2 * C + off[NS])
    G = np.zeros(2 * C + off[NS])
    nz = 0
    e = Z[2 * C :]
    V1 = np.zeros(NS)
    V2 = np.zeros(NS)
    XX = np.zeros((NS, N1))
    YY = np.zeros((NS, N2))
    Q1 = np.empty((N1, N2))
    Q2 = np.empty((N1, N2))
    m = np.empty(N2)
    L = np.empty(N1)
    dL = np.empty(N1)
    dx = np.empty(N1)
    dm = np.empty(N2)
    ax = np.empty(N1, np.int64)
    ay = np.empty(N2, np.int64)
    for s in range(NS):
        a0, a1, b0, b1 = B[s]
        row = s % C
        wt = (1 - p) if s < C else p
        o = 2 * C + off[s]
        oe = off[s] - b0
        x = XX[s]
        y = YY[s]
        mn = 1e300
        z = 0.0
        nb = 0
        na = 0
        for b in range(b0, b1 + 1):
            mn = min(mn, e[oe + b])
        for b in range(b0, b1 + 1):
            t = (e[oe + b] - mn) / eta
            if t < 36:
                y[b] = np.exp(-t)
                z += y[b]
                ay[nb] = b
                nb += 1
        for i in range(nb):
            y[ay[i]] /= z
        lm = 1e300
        for a in range(a0, a1 + 1):
            t = 0.0
            for i in range(nb):
                b = ay[i]
                Q1[a, b] = C1[s, a, b] + d * Z[a + N1 * b]
                t += y[b] * Q1[a, b]
            L[a] = t
            lm = min(lm, t)
        z = 0.0
        v1 = 0.0
        for a in range(a0, a1 + 1):
            t = (L[a] - lm) / eta
            if t < 36:
                x[a] = np.exp(-t)
                z += x[a]
                ax[na] = a
                na += 1
        for i in range(na):
            a = ax[i]
            x[a] /= z
            v1 += x[a] * (L[a] - lm)
        v1 += lm
        v2 = 0.0
        eb = 0.0
        for b in range(b0, b1 + 1):
            t = 0.0
            for i in range(na):
                a = ax[i]
                Q2[a, b] = C2[s, a, b] + d * Z[C + a + N1 * b]
                t += x[a] * Q2[a, b]
            m[b] = t
            H[o + b - b0] = t - e[oe + b]
        for i in range(nb):
            b = ay[i]
            v2 += y[b] * m[b]
            eb += y[b] * e[oe + b]
        V1[s] = v1
        V2[s] = v2
        H[row] += wt * v1
        H[C + row] += wt * v2
        for b in range(b0, b1 + 1):
            I_[nz] = o + b - b0
            J_[nz] = o + b - b0
            X_[nz] = -1.0
            nz += 1
        for jj in range(nb + 1):  # derivatives in e (jj < nb) and log(eta)
            xd = 0.0
            g1 = 0.0
            g2 = 0.0
            for i in range(na):
                a = ax[i]
                t = 0.0
                if jj < nb:
                    b = ay[jj]
                    t = -y[b] * (Q1[a, b] - L[a]) / eta
                else:
                    for i2 in range(nb):
                        b = ay[i2]
                        t += (Q1[a, b] - L[a]) * y[b] * (e[oe + b] - eb) / eta
                dL[a] = t
                xd += x[a] * t
            for i in range(na):
                a = ax[i]
                t = -x[a] * (dL[a] - xd) / eta
                if jj == nb:
                    t += x[a] * (L[a] - v1) / eta
                dx[a] = t
                g1 += t * (L[a] - v1) + x[a] * dL[a]
            for b in range(b0, b1 + 1):
                t = 0.0
                for i in range(na):
                    a = ax[i]
                    t += dx[a] * (Q2[a, b] - m[b])
                dm[b] = t
            for i in range(nb):
                g2 += y[ay[i]] * dm[ay[i]]
            if jj < nb:
                b = ay[jj]
                g2 -= y[b] * (m[b] - v2) / eta
                j = o + b - b0
                I_[nz] = row
                J_[nz] = j
                X_[nz] = wt * g1
                I_[nz + 1] = C + row
                J_[nz + 1] = j
                X_[nz + 1] = wt * g2
                nz += 2
                for b2 in range(b0, b1 + 1):
                    if dm[b2] != 0:
                        I_[nz] = o + b2 - b0
                        J_[nz] = j
                        X_[nz] = dm[b2]
                        nz += 1
            else:
                for i in range(nb):
                    b = ay[i]
                    g2 += (m[b] - v2) * y[b] * (e[oe + b] - eb) / eta
                G[row] += wt * g1
                G[C + row] += wt * g2
                for b in range(b0, b1 + 1):
                    G[o + b - b0] = dm[b]
        for i in range(na):  # derivatives in W
            a = ax[i]
            yq = 0.0
            for i2 in range(nb):
                yq += y[ay[i2]] * Q2[a, ay[i2]]
            for i2 in range(nb):
                b = ay[i2]
                h = x[a] * y[b] * d
                k = a + N1 * b
                if h < 1e-17:
                    continue
                I_[nz] = row
                J_[nz] = k
                X_[nz] = wt * h * (1 - (L[a] - v1) / eta)
                I_[nz + 1] = C + row
                J_[nz + 1] = k
                X_[nz + 1] = -wt * h * (yq - v2) / eta
                I_[nz + 2] = C + row
                J_[nz + 2] = C + k
                X_[nz + 2] = wt * h
                nz += 3
                for b2 in range(b0, b1 + 1):
                    t = -h * (Q2[a, b2] - m[b2]) / eta
                    if t != 0:
                        I_[nz] = o + b2 - b0
                        J_[nz] = k
                        X_[nz] = t
                        nz += 1
            for b in range(b0, b1 + 1):
                I_[nz] = o + b - b0
                J_[nz] = C + a + N1 * b
                X_[nz] = x[a] * d
                nz += 1
    for k in range(2 * C):
        H[k] -= Z[k]
    return H, G, nz, V1, V2, XX, YY


@njit(cache=True)
def nash_damped(W, X, Y, C1, C2, B, p, d, eta, f1, f2, T, e):
    L = np.empty(N1)
    m = np.empty(N2)
    t1 = np.empty(N1)
    t2 = np.empty(N2)
    for _ in range(T):
        F = np.zeros(2 * C)
        for s in range(NS):
            a0, a1, b0, b1 = B[s]
            row = s % C
            wt = (1 - p) if s < C else p
            L[:] = 0.0
            m[:] = 0.0
            v1 = 0.0
            v2 = 0.0
            for a in range(a0, a1 + 1):
                for b in range(b0, b1 + 1):
                    k = a + N1 * b
                    L[a] += Y[s, b] * (C1[s, a, b] + d * W[k])
                    m[b] += X[s, a] * (C2[s, a, b] + d * W[C + k])
                v1 += X[s, a] * L[a]
            for b in range(b0, b1 + 1):
                v2 += Y[s, b] * m[b]
                e[s, b] = m[b]
            logit(L, a0, a1, eta, t1)
            logit(m, b0, b1, eta, t2)
            for a in range(a0, a1 + 1):
                X[s, a] += f1 * (t1[a] - X[s, a])
            for b in range(b0, b1 + 1):
                Y[s, b] += f2 * (t2[b] - Y[s, b])
            F[row] += wt * v1
            F[C + row] += wt * v2
        W[:] = F


# --------------------------------------------------- common interface, paths --
class Game:
    """Residuals and factorised Jacobians of a smoothed game. With simultaneous
    moves only the costs e of actions in use enter the factorisation."""

    def __init__(self, M, sequential):
        self.seq, self.B = sequential, M["B"]
        self.off = np.r_[0, np.cumsum(self.B[:, 3] - self.B[:, 2] + 1)]
        self.n = 2 * C if sequential else 2 * C + self.off[-1]
        self.I, self.J, self.X = (
            np.empty(6000000, np.int64),
            np.empty(6000000, np.int64),
            np.empty(6000000),
        )
        self.use(M, np.zeros(NS), np.zeros(NS))

    def use(self, M, V1, V2):
        self.M, self.V1, self.V2 = M, V1, V2
        self.N, self.shift = shifted(M, V1, V2)

    def recentre(self, z, eta):
        """Measure costs relative to the current solution."""
        r = self.raw(z, eta)
        V1, V2, old = self.V1 + r[3], self.V2 + r[4], self.shift
        self.use(self.M, V1, V2)
        z = z.copy()
        z[: 2 * C] += old - self.shift
        if not self.seq:
            z[2 * C :] -= np.repeat(r[4], np.diff(self.off))
        return z

    def raw(self, z, eta):
        if self.seq:
            return leader_system(z, *args(self.N), eta, self.I, self.J, self.X)
        return nash_system(z, self.off, *args(self.N), eta, self.I, self.J, self.X)

    def ev(self, z, l):
        self.z, self.eta = z, np.exp(l)
        r = self.raw(z, self.eta)
        self.G, self.nz = r[1], r[2]
        return r[0] - z if self.seq else r[0]

    def strategies(self, z, eta):
        r = self.raw(z, eta)
        return r[5].copy(), r[6].copy()

    def factor(self, t, scale):
        """Solver for [J G/scale; t'] with t zero outside W and log(eta)."""
        n, act = self.n, np.ones(self.n, bool)
        if not self.seq:
            e = self.z[2 * C :]
            mn = np.minimum.reduceat(e, self.off[:-1])
            act[2 * C :] = e - np.repeat(mn, np.diff(self.off)) < 36.5 * self.eta
        na = act.sum()
        mp = np.full(n, -1)
        mp[act] = np.arange(na)
        I, J, X, G = self.I[: self.nz], self.J[: self.nz], self.X[: self.nz], self.G / scale
        k, w, r = act[I] & act[J], np.arange(2 * C), np.arange(na)
        i = np.concatenate([mp[I[k]], w, r, np.full(2 * C + 1, na)])
        j = np.concatenate([mp[J[k]], w, np.full(na, na), w, [na]])
        x = np.concatenate([X[k], -np.ones(2 * C), G[act], t[: 2 * C], [t[n]]])
        LU = sla.splu(sp.csc_matrix((x, (i, j)), shape=(na + 1, na + 1)), diag_pivot_thresh=0.1)
        k = ~act[I] & act[J]
        I, J, X = I[k].copy(), J[k].copy(), X[k].copy()

        def solve(b):
            y = LU.solve(np.r_[b[:n][act], b[n]])
            z = np.zeros(n + 1)
            z[:n][act], z[n] = y[:na], y[na]
            if na < n:
                z[:n][~act] = (np.bincount(I, X * z[J], n) + G * z[n] - b[:n])[~act]
            return z

        return solve


def newton(g, z, eta, maxit):
    """Solve the smoothed game at a given eta; returns (z, converged)."""
    l, t = np.log(eta), np.zeros(g.n + 1)
    t[g.n] = 1
    h = g.ev(z, l)
    r = abs(h).max()
    for _ in range(maxit):
        if r < 1e-6:
            return z, True
        try:
            dz = g.factor(t, 1.0)(np.r_[-h, 0.0])[:-1]
        except RuntimeError:
            return z, False
        a = 1.0
        while True:
            zn = z + a * dz
            h = g.ev(zn, l)
            rn = abs(h).max()
            if rn < (1 - 0.1 * a) * r:
                break
            a /= 2
            if a < 0.05:
                return z, False
        z, r = zn, rn
    return z, r < 1e-6


def descend(M, g, log, eta0=60.0, eta1=0.02):
    """Steps 1-2: from hold-stock strategies to a smoothed equilibrium with small eta."""
    B, s = M["B"], np.arange(NS)
    dis = s >= C
    u = np.clip(np.where(dis, 0, s % N1), B[:, 0], B[:, 1])
    w = np.clip(np.where(dis, 0, s % C // N1), B[:, 2], B[:, 3])
    P1 = np.zeros((NS, N1))
    P1[s, u] = 1
    P2 = np.zeros((NS, N1, N2) if g.seq else (NS, N2))
    if g.seq:
        P2[s, :, w] = 1
    else:
        P2[s, w] = 1
    damp = ((0.3, 0.3, 300), (0.1, 0.1, 600), (0.02, 0.1, 1500), (0.03, 0.03, 1500), (0.005, 0.03, 3000))
    t0 = time.time()
    W, z, eta, target, f = np.full(2 * C, 5e5), None, None, eta0, 0.7
    g.use(M, np.zeros(NS), np.zeros(NS))
    while True:
        done = False
        if z is not None:
            zn, done = newton(g, z, target, 12)
            if done:
                f = max(0.5, f * f)
        if not done:
            for f1, f2, T in damp:
                e = np.zeros((NS, N2))
                if g.seq:
                    leader_damped(W, P1, P2, *args(M), target, f1, f2, T)
                    zn = W.copy()
                else:
                    nash_damped(W, P1, P2, *args(M), target, f1, f2, T, e)
                    zn = np.r_[W, np.concatenate([e[q, B[q, 2] : B[q, 3] + 1] for q in range(NS)])]
                zn, done = newton(g, zn, target, 20)
                if done:
                    break
        if not done:
            if z is None:
                raise RuntimeError("no smoothed equilibrium at the first eta")
            f **= 0.5
            if f > 0.9:
                break
            target = eta * f
            continue
        z, eta = zn, target
        W = z[: 2 * C].copy()
        P1, P2 = g.strategies(z, eta)
        log("eta %.4g solved, %.0f s" % (eta, time.time() - t0))
        if eta <= eta1:
            break
        target = max(eta * f, eta1)
    return g.recentre(z, eta), eta


def follow(g, z, eta, eta_end, log, maxsteps, attempt=0):
    """Step 3: pseudo-arclength continuation in (W, log eta) down to eta_end. If
    the path runs to a large eta, it is followed in the other direction, and then
    again with smaller steps (which rules out jumps between two parts of the path)."""
    back, dmax, tmin = ((False, 20.0, 0.8), (True, 20.0, 0.8), (False, 3.0, 0.97), (True, 3.0, 0.97))[
        attempt
    ]
    start = low = z, eta, g.V1, g.V2
    n, t0, l, scale = g.n, time.time(), np.log(eta), 10.0 * eta
    unit = np.zeros(n + 1)
    unit[n] = 1
    norm = lambda t: np.sqrt(t[: 2 * C] @ t[: 2 * C] + t[n] ** 2)
    g.ev(z, l)
    t = g.factor(-unit, scale)(unit)
    t /= -norm(t) if back else norm(t)
    ds, k, last, centre, wait = 0.05, 0, time.time(), l, 0
    while l > np.log(eta_end):
        if k >= maxsteps:
            z, eta, V1, V2 = low
            log("%d steps, smallest eta %.4g" % (k, eta))
            g.use(g.M, V1, V2)
            return z, eta
        zn, ln, good, rp = z + ds * t[:n] * scale, l + ds * t[n], False, 1e99
        for it in range(8):
            if abs(ln) > 30:
                break
            h = g.ev(zn, ln)
            r = abs(h).max()
            if not np.isfinite(r):
                break
            try:
                solve = g.factor(t, scale)
            except RuntimeError:
                break
            if r < 1e-9 * max(1, np.exp(ln)) or (it > 1 and r < 1e-7 and r > 0.2 * rp):
                good = True
                break
            if it > 1 and r > rp:
                break
            rp, q = r, solve(np.r_[-h / scale, 0.0])
            zn, ln = zn + q[:n] * scale, ln + q[n]
        if good:
            tn = solve(unit)
            tn /= norm(tn)
            good = tn[: 2 * C] @ t[: 2 * C] + tn[n] * t[n] > tmin
        if not good:
            ds, wait = ds / 3, 3
            if ds < 1e-11:
                log("step length underflow at eta %.4g" % np.exp(l))
                return z, np.exp(l)
            continue
        z, l, k, wait = zn, ln, k + 1, wait - 1
        ds = ds * 0.7 if it > 5 else ds if wait > 0 else min(ds * (2 if it <= 3 else 1.3), dmax)
        new = 10.0 * np.exp(l)
        tn[:n] *= scale / new
        s = norm(tn)
        t, ds, scale = tn / s, ds * min(s, 1.0) if s > 1 else ds, new
        if np.exp(l) < low[1]:
            low = z, np.exp(l), g.V1, g.V2
        if l > np.log(1000.0) and attempt < 3:
            log("eta above 1000: attempt %d" % (attempt + 2))
            z, eta, V1, V2 = start
            g.use(g.M, V1, V2)
            return follow(g, z, eta, eta_end, log, maxsteps, attempt + 1)
        if l < centre - 1.0:
            z, centre = g.recentre(z, np.exp(l)), l
        if time.time() - last > 30:
            last = time.time()
            log("step %d, eta %.5g, %.0f s" % (k, np.exp(l), last - t0))
    log("eta %.3g reached after %d steps" % (np.exp(l), k))
    return z, np.exp(l)


# --------------------------------------------------------- step 4: exact solution --
def deviation(M, P1, P2, sequential):
    """Costs and largest one-period gains (all states) of given strategies."""
    p, d = M["p"], M["d"]
    R = P2 if sequential else np.repeat(P2[:, None, :], N1, 1)
    q = (P1[:, :, None] * R).reshape(NS, -1)
    T = sp.csr_matrix(
        np.repeat(P1, N2, 1).reshape(NS, N1, N2).transpose(0, 2, 1).reshape(NS, C)
        * R.transpose(0, 2, 1).reshape(NS, C)
    )
    A = sp.identity(NS) - d * sp.hstack([(1 - p) * T, p * T])
    V = sla.spsolve(
        A.tocsc(), np.c_[(q * M["C1"].reshape(NS, -1)).sum(1), (q * M["C2"].reshape(NS, -1)).sum(1)]
    )
    W = next_cost(V[:, 0], V[:, 1], p)
    Q1, Q2 = M["C1"] + d * W[:C][K][None], M["C2"] + d * W[C:][K][None]
    a, b = np.arange(N1)[None], np.arange(N2)[None]
    f1 = (a >= M["B"][:, :1]) & (a <= M["B"][:, 1:2])
    f2 = (b >= M["B"][:, 2:3]) & (b <= M["B"][:, 3:4])
    L1 = (R * Q1).sum(2)
    g1 = (P1 * L1).sum(1) - np.where(f1, L1, np.inf).min(1)
    if sequential:
        g2 = np.where(f1, (R * Q2).sum(2) - np.where(f2[:, None, :], Q2, np.inf).min(2), 0)
    else:
        m = np.einsum("sa,sab->sb", P1, Q2)
        g2 = (P2 * m).sum(1) - np.where(f2, m, np.inf).min(1)
    return V, g1, g2, Q1, Q2, f1, f2


def exact(g, z, eta, log, initial=None):
    """Newton's method on the optimality and indifference conditions."""
    N, seq, wt = g.N, g.seq, np.where(np.arange(NS) < C, 1 - g.N["p"], g.N["p"])
    d, row = N["d"], np.arange(NS) % C
    P1s, P2s = g.strategies(z, eta) if initial is None else initial
    for cut, flip in [
        (c, f) for c in (0.01, 0.002, 0.005, 0.02, 0.03, 0.05, 0.1) for f in ((0, 1) if seq else (0,))
    ]:
        P1, P2 = np.where(P1s > cut, P1s, 0), np.where(P2s > cut, P2s, 0)
        P1 /= P1.sum(1, keepdims=True)
        P2 /= np.maximum(P2.sum(-1, keepdims=True), 1e-300)
        W = z[: 2 * C].copy()
        if seq:  # two replies cannot both pin the same cost difference
            groups = {}
            for s, u in zip(*np.nonzero(((P2 > 0).sum(2) > 1) & (P1 > 0))):
                groups.setdefault((u,) + tuple(np.flatnonzero(P2[s, u])), []).append((s, u))
            for G in groups.values():
                G.sort(key=lambda q: ((P1[q[0]] > 0).sum() > 1, P2[q[0], q[1]].min()), reverse=True)
                for s, u in G[1:]:
                    w = int(P2[s, u].argmax())
                    if flip:
                        q = np.where(P2[s, u] > 0, P2[s, u], 9)
                        w = int(q.argmin())
                    P2[s, u] = 0
                    P2[s, u, w] = 1
        for attempt in range(40):
            mix1 = [(s, np.flatnonzero(P1[s])) for s in np.flatnonzero((P1 > 0).sum(1) > 1)]
            if seq:
                mix2 = [
                    ((s, u), np.flatnonzero(P2[s, u]))
                    for s, u in zip(*np.nonzero(((P2 > 0).sum(2) > 1) & (P1 > 0)))
                ]
            else:
                mix2 = [((s,), np.flatnonzero(P2[s])) for s in np.flatnonzero((P2 > 0).sum(1) > 1)]
            n = 2 * C + sum(len(a) for _, a in mix1) + sum(len(b) for _, b in mix2)
            at1, at2, j = {}, {}, 2 * C
            for s, a in mix1:
                at1[s] = j + np.arange(len(a))
                j += len(a)
            for i, b in mix2:
                at2[i] = j + np.arange(len(b))
                j += len(b)
            r = np.inf
            for it in range(40):
                R = P2 if seq else np.repeat(P2[:, None, :], N1, 1)
                Q1, Q2 = N["C1"] + d * W[:C][K][None], N["C2"] + d * W[C:][K][None]
                L1, L2 = (R * Q1).sum(2), (R * Q2).sum(2)
                F, D = np.zeros(n), np.zeros((n, n))
                F[: 2 * C] = (
                    W
                    - np.r_[
                        np.bincount(row, wt * (P1 * L1).sum(1), C),
                        np.bincount(row, wt * (P1 * L2).sum(1), C),
                    ]
                )
                D[np.arange(2 * C), np.arange(2 * C)] = 1
                Pk = P1[:, :, None] * R
                s, a, b = np.nonzero(Pk)
                v, k = d * wt[s] * Pk[s, a, b], a + N1 * b
                np.add.at(D, (row[s], k), -v)
                np.add.at(D, (C + row[s], C + k), -v)
                for s, a in mix1:
                    j = at1[s]
                    D[row[s], j] -= wt[s] * L1[s, a]
                    D[C + row[s], j] -= wt[s] * L2[s, a]
                    F[j[0]], D[j[0], j] = (P1[s, a].sum() - 1) * 1e2, 1e2
                    for i in range(1, len(a)):  # the IEA is indifferent
                        F[j[i]] = L1[s, a[i]] - L1[s, a[0]]
                        for sign, u in ((1, a[i]), (-1, a[0])):
                            b = np.flatnonzero(R[s, u])
                            D[j[i], u + N1 * b] += sign * d * R[s, u, b]
                            key = (s, u) if seq else (s,)
                            if key in at2:
                                D[j[i], at2[key]] += sign * Q1[s, u, np.flatnonzero(P2[key])]
                for key, b in mix2:
                    s, j = key[0], at2[key]
                    F[j[0]], D[j[0], j] = (P2[key][b].sum() - 1) * 1e2, 1e2
                    acts = [key[1]] if seq else np.flatnonzero(P1[s])
                    for u in acts:
                        D[row[s], j] -= wt[s] * P1[s, u] * Q1[s, u, b]
                        D[C + row[s], j] -= wt[s] * P1[s, u] * Q2[s, u, b]
                    for i in range(1, len(b)):  # China is indifferent
                        for u in acts:
                            pu = 1.0 if seq else P1[s, u]
                            F[j[i]] += pu * (Q2[s, u, b[i]] - Q2[s, u, b[0]])
                            D[j[i], C + u + N1 * b[i]] += pu * d
                            D[j[i], C + u + N1 * b[0]] -= pu * d
                        if not seq and s in at1:
                            D[j[i], at1[s]] += Q2[s, acts, b[i]] - Q2[s, acts, b[0]]
                rp, r = r, abs(F).max()
                if r < 1e-8 or (it > 4 and r < 1e-6 and r > 0.3 * rp):
                    break
                try:
                    x = np.linalg.solve(D, -F)
                except np.linalg.LinAlgError:
                    break
                big = abs(x[2 * C :]).max(initial=0)
                if not np.isfinite(big):
                    break
                x *= min(1.0, 0.15 / big) if big > 0.15 else 1.0
                W = W + x[: 2 * C]
                for s, a in mix1:
                    P1[s, a] += x[at1[s]]
                for key, b in mix2:
                    P2[key + (b,)] += x[at2[key]]
            if not r < 1e-6:
                break
            low = [(P1[s, u], 0, (s, u)) for s, a in mix1 for u in a if P1[s, u] < 0] + [
                (P2[key + (w,)], 1, key + (w,)) for key, b in mix2 for w in b if P2[key + (w,)] < 0
            ]
            if low:  # an action with a negative probability is dropped
                _, who, i = min(low)
                (P2 if who else P1)[i] = 0
                P1 = np.clip(P1, 0, None)
                P1 /= P1.sum(1, keepdims=True)
                P2 = np.clip(P2, 0, None)
                P2 /= np.maximum(P2.sum(-1, keepdims=True), 1e-300)
                continue
            if seq:  # best replies after IEA actions that are not used
                b = np.arange(N2)[None]
                f2 = (b >= g.B[:, 2:3]) & (b <= g.B[:, 3:4])
                best = np.where(f2[:, None, :], Q2, np.inf)
                gap = L2 - best.min(2)
                a = np.arange(N1)[None]
                f1 = (a >= g.B[:, :1]) & (a <= g.B[:, 1:2])
                for s, u in zip(*np.nonzero(f1 & (P1 == 0) & (gap > 1e-7))):
                    P2[s, u] = 0
                    P2[s, u, best[s, u].argmin()] = 1
            V, g1, g2, *_ = deviation(g.N, P1, P2, seq)
            if max(g1.max(), g2.max()) < 1e-6:
                return P1, P2
            break
    return None


# ---------------------------------------------------------- step 5: search (Nash) --
def newton_supports(N, P1, P2, W):
    """Exact conditions for given supports (of equal size in every state). Returns
    strategies, which may contain negative numbers if a support is wrong, W, success."""
    d, row, wt = N["d"], np.arange(NS) % C, np.where(np.arange(NS) < C, 1 - N["p"], N["p"])
    for _ in range(8):
        Q1, Q2 = N["C1"] + d * W[:C][K][None], N["C2"] + d * W[C:][K][None]
        L1, L2 = np.einsum("sb,sab->sa", P2, Q1), np.einsum("sb,sab->sa", P2, Q2)
        m1, m2 = np.einsum("sa,sab->sb", P1, Q1), np.einsum("sa,sab->sb", P1, Q2)
        F = [
            W
            - np.r_[
                np.bincount(row, wt * (P1 * L1).sum(1), C), np.bincount(row, wt * (P1 * L2).sum(1), C)
            ]
        ]
        I, J, X, n, mixed = [np.arange(2 * C)], [np.arange(2 * C)], [np.ones(2 * C)], 2 * C, []

        def add(i, j, x):
            for lst, q in zip((I, J, X), np.broadcast_arrays(i, j, x)):
                lst.append(q.ravel())

        q = P1[:, :, None] * P2[:, None, :]
        s, a, b = np.nonzero(q)
        for i in (0, C):
            add(i + row[s], i + a + N1 * b, -d * wt[s] * q[s, a, b])
        for s in np.flatnonzero(((P1 != 0).sum(1) > 1) | ((P2 != 0).sum(1) > 1)):
            a, b = np.flatnonzero(P1[s]), np.flatnonzero(P2[s])
            ja, jb = n + np.arange(len(a)), n + len(a) + np.arange(len(b))
            n += len(a) + len(b)
            mixed.append((s, a, b, ja, jb))
            add(row[s], ja, -wt[s] * L1[s, a])
            add(C + row[s], ja, -wt[s] * L2[s, a])
            add(row[s], jb, -wt[s] * m1[s, b])
            add(C + row[s], jb, -wt[s] * m2[s, b])
            add(ja[0], ja, 1e2)
            add(jb[0], jb, 1e2)
            fa, fb = np.zeros(len(a)), np.zeros(len(b))
            fa[0], fb[0] = 1e2 * (P1[s, a].sum() - 1), 1e2 * (P2[s, b].sum() - 1)
            for i in range(1, len(b)):  # China is indifferent
                fa[i] = m2[s, b[i]] - m2[s, b[0]]
                add(ja[i], C + a + N1 * b[i], d * P1[s, a])
                add(ja[i], C + a + N1 * b[0], -d * P1[s, a])
                add(ja[i], ja, Q2[s, a, b[i]] - Q2[s, a, b[0]])
            for i in range(1, len(a)):  # the IEA is indifferent
                fb[i] = L1[s, a[i]] - L1[s, a[0]]
                add(jb[i], a[i] + N1 * b, d * P2[s, b])
                add(jb[i], a[0] + N1 * b, -d * P2[s, b])
                add(jb[i], jb, Q1[s, a[i], b] - Q1[s, a[0], b])
            F += [fa, fb]
        F = np.concatenate(F)
        if abs(F).max() < 1e-7:
            return P1, P2, W, True
        A = sp.csc_matrix((np.concatenate(X), (np.concatenate(I), np.concatenate(J))), shape=(n, n))
        try:
            x = sla.splu(A).solve(-F)
        except RuntimeError:
            break
        if not abs(x[2 * C :]).max(initial=0) < 50 or not np.isfinite(x).all():
            break
        W, P1, P2 = W + x[: 2 * C], P1.copy(), P2.copy()
        for s, a, b, ja, jb in mixed:
            P1[s, a] += x[ja]
            P2[s, b] += x[jb]
    return P1, P2, W, False


def one_period(q1, q2, u, rng):
    """An equilibrium (actions and probabilities) of the one-period game with costs q1
    and q2, inf where infeasible; supports of up to three actions, near the replies to u."""
    A, B, seen = {u}, set(), []
    for _ in range(12):
        w = int(q2[u].argmin())
        if (u, w) in seen:
            break
        seen.append((u, w))
        A.add(u)
        B.add(w)
        u = int(q1[:, w].argmin())
    for _ in range(6):
        for k in (1, 2, 3):
            for a in map(list, combinations(sorted(A), k)):
                for b in map(list, combinations(sorted(B), k)):
                    x, y, e = q2[np.ix_(a, b)], q1[np.ix_(a, b)], np.r_[np.zeros(k - 1), 1]
                    try:
                        X = np.linalg.solve(np.vstack([(x[:, 1:] - x[:, :1]).T, np.ones(k)]), e)
                        Y = np.linalg.solve(np.vstack([y[1:] - y[:1], np.ones(k)]), e)
                    except np.linalg.LinAlgError:
                        continue
                    if (
                        min(X.min(), Y.min()) > 0
                        and (q1[:, b] @ Y).min() >= y[0] @ Y - 1e-7
                        and (X @ q2[a]).min() >= X @ x[:, 0] - 1e-7
                    ):
                        return a, b, X, Y
        a, b, size = sorted(A), sorted(B), len(A) + len(B)
        for _ in range(12):  # add replies to mixtures
            B.add(int((rng.dirichlet(np.ones(len(a))) @ q2[a]).argmin()))
            A.add(int((q1[:, b] @ rng.dirichlet(np.ones(len(b)))).argmin()))
        if len(A) + len(B) == size:
            return None
    return None


def search(M, P1s, P2s, log, seed=1, tries=60):
    """Exact equilibrium of a simultaneous-move game near the strategies P1s, P2s."""
    rng, B = np.random.default_rng(seed), M["B"]
    a, b = np.arange(N1)[None], np.arange(N2)[None]
    f1 = (a >= B[:, :1]) & (a <= B[:, 1:2])
    f2 = (b >= B[:, 2:3]) & (b <= B[:, 3:4])
    ff = f1[:, :, None] & f2[:, None, :]
    for t in range(tries):
        cut, share = (0.1, 0.3, 0.05, 0.2, 0.02)[t % 5], (0.3, 0.6, 0.15)[t % 3]
        P1, P2 = np.where(P1s > cut, P1s, 0), np.where(P2s > cut, P2s, 0)
        for s in range(NS):  # at most two actions, equal sizes
            k = min((P1[s] > 0).sum(), (P2[s] > 0).sum(), 2)
            for P in (P1, P2):
                P[s, np.argsort(-P[s])[k:]] = 0
                P[s] /= P[s].sum()
        V, *_ = deviation(M, P1, P2, False)
        N, _ = shifted(M, V[:, 0], V[:, 1])
        W, fails = np.zeros(2 * C), 0
        for it in range(400):
            X, Y, Wn, ok = newton_supports(N, P1, P2, W)
            if ok:
                W, fails = Wn, 0
            else:  # evaluate the last strategies instead
                fails += 1
                if fails > 6:
                    break
                X, Y = P1, P2
                V, *_ = deviation(N, X, Y, False)
                W = next_cost(V[:, 0], V[:, 1], M["p"])
            Q1 = np.where(ff, N["C1"] + M["d"] * W[:C][K][None], np.inf)
            Q2 = np.where(ff, N["C2"] + M["d"] * W[C:][K][None], np.inf)
            L = np.where(f1, np.einsum("sb,sab->sa", Y, np.where(ff, Q1, 0)), np.inf)
            m = np.where(f2, np.einsum("sa,sab->sb", X, np.where(ff, Q2, 0)), np.inf)
            gain = np.maximum(
                (X * np.where(f1, L, 0)).sum(1) - L.min(1), (Y * np.where(f2, m, 0)).sum(1) - m.min(1)
            )
            neg = (X.min(1) < 0) | (Y.min(1) < 0)
            bad = np.flatnonzero((gain > 1e-6) | neg)
            if ok and len(bad) == 0:
                log("search: try %d, %d iterations" % (t + 1, it + 1))
                return X, Y
            P1, P2 = X.copy(), Y.copy()
            change = bad[rng.random(len(bad)) < share]
            for s in change if len(change) else rng.choice(bad, min(1, len(bad))):
                u = (
                    int(abs(P1[s]).argmax())
                    if rng.random() < 0.7
                    else int(rng.choice(np.flatnonzero(f1[s])))
                )
                r = one_period(Q1[s], Q2[s], u, rng)
                if r is not None:
                    P1[s], P2[s] = 0, 0
                    P1[s, r[0]], P2[s, r[1]] = r[2], r[3]
            for s in np.flatnonzero((P1.min(1) < 0) | (P2.min(1) < 0)):
                for P in (P1, P2):  # back to the most likely actions
                    k = P[s].argmax()
                    P[s] = 0
                    P[s, k] = 1
    return None


def solve_on_support(name, M, log):
    """Restart the unsmoothed Newton step with the archived action supports.

    Retain only the indices of positive entries. Recompute the probabilities
    and continuation values, starting with uniform weights on each support.
    """
    raw = sio.loadmat(os.path.join(HERE, "equilibria", name + ".mat"))
    x = raw["x"].toarray()
    rho = raw["rho"].toarray().reshape((NS, N1, N2), order="F")
    start = []
    for a in (x, rho):
        support = (a > 0).astype(float)
        start.append(support / np.maximum(1, support.sum(-1, keepdims=True)))
    V, *_ = deviation(M, *start, True)
    game = Game(M, True)
    game.use(M, V[:, 0], V[:, 1])
    log("Restarting Newton on archived supports with uniform initial probabilities")
    return exact(game, np.zeros(2 * C), None, log, initial=start)


def solve(name, restart=False):
    t0 = time.time()
    spec = GAMES[name]
    kind = spec.game
    # Equal logit smoothing leads back to large eta in baseline Case I and stalls
    # before an exact solution in low-risk Case II. China's eta is eta / kappa.
    kappa = {"p20_case1": 0.5, "p10_case2": 0.25, "p10_case2_second": 0.5}.get(name, 1.0)
    seq = kind != NASH
    step_limit = 2500 if name == "p10_case2_second" else (50000 if seq else MAXSTEPS)
    fh = open(os.path.join(OUT, name + ".log"), "w")

    def log(s):
        fh.write(s + "\n")
        fh.flush()

    log(f"Configuration {name}, kappa={kappa}, continuation step limit={step_limit}")
    M = build(spec)
    if kind == PLANNER:  # both transactions minimize the joint cost
        M["C1"] = M["C2"] = M["C1"] + M["C2"]
    if restart and name == "p10_case2":
        r = solve_on_support(name, M, log)
    else:
        scaled = dict(M, C2=M["C2"] * kappa)  # the same game with China's eta divided by kappa
        g = Game(scaled, seq)
        z, eta = descend(scaled, g, log)
        r = None
        for end in (0.02, 0.005, 0.001, 0.0003):  # stop as soon as the exact step succeeds
            z, eta = follow(g, z, eta, end, log, step_limit)
            z = g.recentre(z, eta)
            if eta > 1:
                break
            r = exact(g, z, eta, log)
            if r is not None:
                break
        if r is None and name == "p10_case2":
            log("No solution returned by continuation. Using archived supports.")
            r = solve_on_support(name, M, log)
        if r is None and not seq:
            r = search(M, *g.strategies(z, eta), log)
    if r is None:
        log("no exact solution")
        fh.close()
        raise RuntimeError(name + ": no equilibrium returned")
    P1, P2 = r
    V, g1, g2, *_ = deviation(M, P1, P2, seq)
    R = P2 if seq else np.repeat(P2[:, None, :], N1, 1)
    sio.savemat(
        os.path.join(OUT, name + ".mat"),
        dict(x=sp.csc_matrix(P1), rho=sp.csc_matrix(R.reshape(NS, -1, order="F"))),
        do_compression=True,
    )
    s0 = 1200 // 50 + N1 * (350 // 50)
    cost = (
        "joint %.4f" % (V[s0, 0] / 1e3)
        if kind == PLANNER
        else "IEA %.4f, China %.4f" % tuple(V[s0] / 1e3)
    )
    msg = "%s: %s (USD billion); largest gain %.1e USD million; %.0f s" % (
        name,
        cost,
        max(g1.max(), g2.max()),
        time.time() - t0,
    )
    log(msg)
    fh.close()
    return msg


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    restart = "--restart-low-risk" in sys.argv
    names = [s for s in sys.argv[1:] if s != "--restart-low-risk"] or list(GAMES)
    if set(names) - set(GAMES):
        raise SystemExit("Unknown configuration. Valid names: " + ", ".join(GAMES))
    if len(set(names)) != len(names):
        raise SystemExit("Duplicate configurations")
    workers = min(len(names), max(1, int(os.environ.get("SPR_WORKERS", "4"))))
    if workers == 1:
        for name in names:
            print(solve(name, restart), flush=True)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        priority = [
            "p10_case2",
            "p10_case2_second",
            "p10_case1",
            "p10h250_case2",
            "p20_SR1200_case3",
            "p20_case2",
            "p20_case1",
            "he_case2",
            "he_case1",
        ]
        names.sort(key=lambda name: priority.index(name) if name in priority else len(priority))
        with ProcessPoolExecutor(workers) as pool:
            jobs = [pool.submit(solve, name, restart) for name in names]
            for job in as_completed(jobs):
                print(job.result(), flush=True)
