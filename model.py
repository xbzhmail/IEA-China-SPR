"""Experiments in Section 4, policy evaluation and equilibrium checks."""

from pathlib import Path
from dataclasses import dataclass
from scipy import sparse
from scipy.sparse.linalg import spsolve
import numpy as np
import scipy.io as sio
from scipy.integrate import quad


# Section 3. Scenario name, annual disruption probability and demand elasticity.
SCENARIOS = {
    "p20": ("Baseline", 0.20, -0.14),
    "p10": ("Low-risk", 0.10, -0.14),
    "he": ("High-elasticity", 0.20, -0.20),
}
TARGETS = range(0, 1601, 200)
NASH, LEADER, PLANNER = "nash", "leader", "planner"


@dataclass(frozen=True)
class Experiment:
    """An omitted rule leaves only physical limits in that market state."""

    name: str
    game: str
    p: float
    elasticity: float
    h1: float = 1.50
    target: int | None = None
    min_release: int | None = None
    reuse: str | None = None

    @property
    def policy(self):
        return self.reuse or self.name


def experiments():
    """Each distinct strategy is solved once and checked under every applicable rule."""
    for key, (_, p, elasticity) in SCENARIOS.items():

        def case(suffix, game, **settings):
            return Experiment(key + suffix, game, p, elasticity, **settings)

        # Sections 4.1–4.2. In the baseline scenario the Case II strategy
        # satisfies the commitment in every state, including after a disruption.
        baseline = key == "p20"
        unconstrained = key + "_case2"
        same_as_ii = unconstrained if baseline else None
        yield case("_case1", NASH)
        yield case("_case2", LEADER)
        yield case("_case3", LEADER, target=1000, min_release=300, reuse=same_as_ii)
        yield case("_case4", PLANNER)
        yield case("_case5", PLANNER, target=1000, min_release=300)

        # Section 4.2. Equal annual holding costs in the low-risk scenario.
        if key == "p10":
            yield case("h250_case2", LEADER, h1=2.50)
            yield case("h250_case3", LEADER, h1=2.50, target=1000, min_release=300)

        # Section 4.3. Apply each component separately.
        yield case("_target_case3", LEADER, target=1000, reuse=same_as_ii)
        yield case("_release", LEADER, min_release=300, reuse=unconstrained)

        # Figure 3. Even at a zero target the minimum release remains in force.
        if baseline:
            for t in TARGETS:
                yield case(
                    f"_SR{t}_case3",
                    LEADER,
                    target=t,
                    min_release=300,
                    reuse=unconstrained if t <= 1000 else None,
                )
                yield case(
                    f"_SR{t}_case5",
                    PLANNER,
                    target=t,
                    min_release=300,
                    reuse="p20_case5" if t == 1000 else None,
                )

        # Section 4.4. Simultaneous decisions with the commitment.
        if key in ("p20", "p10"):
            yield case(
                "_simultaneous",
                NASH,
                target=1000,
                min_release=300,
                reuse="p20_case1" if baseline else None,
            )


S1, S2 = np.arange(0, 1601, 50), np.arange(0, 601, 50)  # stock grids
X = [(i, a, b) for i in (0, 1) for b in S2 for a in S1]  # states: normal 0, disruption 1
N, K1, K2 = len(X), len(S1), len(S2)
START = X.index((0, 1200, 350))
DELTA = 0.95


class Game:
    """Costs TC_k of eq. (5) for every state and every pair of next stocks."""

    def __init__(self, p, elasticity, h1, target, rmin):
        q, Pb = 37300.0, 70.0  # Table 2
        a = q / 2
        eps = -elasticity / (1 - a / q)
        b = (q - a) * Pb**eps  # eq. (17)
        theta, h = (0.16, 0.125), (h1, 2.5)  # Table 3
        self.p = p
        price, integral = {}, {}
        for i, supply in enumerate((q, 0.9 * q)):  # eq. (2)
            for net in range(-1500, 401, 50):  # s1 + s2
                P = ((supply - net - a) / b) ** (-1 / eps)  # eq. (4)
                price[i, net] = P
                integral[i, net] = quad(lambda z: a + b * z**-eps, Pb, P, epsabs=1e-9, epsrel=1e-12)[0]
        i, A, B = np.asarray(X).T[:, :, None, None]
        s1, s2 = S1[None, :, None] - A, S2[None, None, :] - B
        # Next stocks lie on the two grids, so stocks and capacity bounds hold.
        self.F = (s1 >= -1000) & (s1 <= 300) & (s2 >= -500) & (s2 <= 100)
        if target is not None:
            self.F &= (i == 1) | (s1 >= np.minimum(target - A, 100))
        if rmin is not None:
            self.F &= (i == 0) | (s1 <= -np.minimum(rmin, A))
        self.price = np.zeros_like(self.F, dtype=float)
        self.h1 = h1
        self.C = np.full((2, N, K1, K2), np.inf)
        n, u, w = np.nonzero(self.F)
        trades = [s1[n, u, 0], s2[n, 0, w]]
        net = (trades[0] + trades[1] + 1500) // 50

        def lookup(table):
            arr = np.array([[table[m, j] for j in range(-1500, 401, 50)] for m in (0, 1)])
            return arr[i[n, 0, 0], net]

        P, D = lookup(price), lookup(integral)
        self.price[n, u, w] = P
        for k, stocks in enumerate([S1[u], S2[w]]):
            self.C[k, n, u, w] = theta[k] * D + trades[k] * P + h[k] * stocks

    def total(self, C, V):
        """Eq. (11): current cost plus discounted expected cost."""
        W = ((1 - self.p) * V[: N // 2] + self.p * V[N // 2 :]).reshape(K2, K1).T
        return C + DELTA * W[None]

    def costs(self, q):
        """Expected discounted costs of the action probabilities q(state, u, w)."""
        assert abs(q.sum((1, 2)) - 1).max() < 1e-9 and q[~self.F].sum() == 0
        r = q.transpose(0, 2, 1).reshape(N, -1)
        self.T = sparse.csr_matrix(np.hstack([(1 - self.p) * r, self.p * r]))
        c = np.stack([(q * np.where(self.F, C, 0)).sum((1, 2)) for C in self.C], 1)
        return spsolve(sparse.eye(N, format="csc") - DELTA * self.T.tocsc(), c)

    def gains(self, x, rho, leader):
        """Largest gains of the IEA and of China from any other strategy, over all states."""
        n, V = np.arange(N), self.costs(x[:, :, None] * rho)
        F1, F2, C = self.F.any(2), self.F.any(1), np.where(self.F, self.C, 0)
        best = V[:, 0]
        for iteration in range(500):  # the IEA, given China's strategy
            L = np.where(F1, (rho * self.total(C[0], best)).sum(2), np.inf)
            y = np.zeros((N, K1))
            y[n, L.argmin(1)] = 1
            new = np.minimum(best, self.costs(y[:, :, None] * rho)[:, 0])
            diff = (best - new).max()
            best = new
            if diff < 1e-9:
                break
        else:
            raise RuntimeError("Policy iteration failed")
        gain1, best = (V[:, 0] - best).max(), V[:, 1]
        for iteration in range(500):  # China, given the IEA's strategy
            Q = np.where(self.F, self.total(C[1], best), np.inf)
            r = np.zeros((N, K1, K2))
            if leader:  # China observes the IEA's action
                np.put_along_axis(r, Q.argmin(2)[:, :, None], 1, 2)
                r *= F1[:, :, None]
            else:
                m = np.where(F2, (x[:, :, None] * np.where(self.F, Q, 0)).sum(1), np.inf)
                r[n, :, m.argmin(1)] = 1
            new = np.minimum(best, self.costs(x[:, :, None] * r)[:, 1])
            diff = (best - new).max()
            best = new
            if diff < 1e-9:
                break
        else:
            raise RuntimeError("Policy iteration failed")
        gain2 = (V[:, 1] - best).max()
        if leader:  # also after IEA actions that are not used
            Q = np.where(self.F, self.total(C[1], V[:, 1]), np.inf)
            loss = (rho * np.where(self.F, Q, 0)).sum(2) - np.where(F1, Q.min(2), 0)
            gain2 = max(gain2, loss[F1].max())
        return V[START], gain1, gain2

    def check_planner(self, V):
        """Independent value iteration over all feasible pairs, starting at zero."""
        i, u, w = np.nonzero(self.F)
        stage = (self.C[0] + self.C[1])[i, u, w]
        dest = u + K1 * w
        first = np.searchsorted(i, np.arange(N))
        v = np.zeros(N)
        for _ in range(1200):
            expected = (1 - self.p) * v[: N // 2] + self.p * v[N // 2 :]
            updated = np.minimum.reduceat(stage + DELTA * expected[dest], first)
            if np.max(abs(v - updated)) < 1e-7:
                np.testing.assert_allclose(updated, V.sum(1), atol=3e-6, rtol=0)
                return
            v = updated
        raise RuntimeError("Planner value iteration failed")

    def parts(self, q):
        """Expected discounted components at the common initial state, USD billion."""
        i, u, w = np.nonzero(q)
        f = (i, u, w)

        def expect(z):
            return np.bincount(i, weights=q[f] * z, minlength=N)

        transactions = self.price[f]
        c = []
        for k, stocks, h in [(0, S1[u], self.h1), (1, S2[w], 2.5)]:
            expense = (stocks - STOCKS[i, k]) * transactions
            holding = h * stocks
            c.extend(map(expect, [self.C[k][f] - expense - holding, expense, holding]))
        A = sparse.eye(N, format="csc") - DELTA * self.T.tocsc()
        return spsolve(A, np.column_stack(c))[START] / 1000


STOCKS = np.array([x[1:] for x in X])


def limiting_stocks(T):
    """Distribution reached from the common initial state in Table 3."""
    d = np.zeros(T.shape[0])
    d[START] = 1
    for _ in range(20000):
        new = d @ T
        if np.max(abs(new - d)) < 1e-14:
            np.testing.assert_allclose(new.sum(), 1, atol=1e-10, rtol=0)
            if len(new) == N // 2:
                assert new.max() > 1 - 1e-9, "No unique normal-year stock pair"
            return new @ STOCKS[: len(new)]
        d = new
    raise RuntimeError("Stationary distribution failed to converge")


def trajectory(q, shock):
    """Beginning-of-year stocks. An action in 2035 first changes stocks in 2036."""
    u, w = 1200 // 50, 350 // 50
    result = []
    for year in range(2026, 2047):
        result.append((S1[u], S2[w]))
        n = u + K1 * w + (N // 2 if shock and year == 2035 else 0)
        assert q[n].max() > 1 - 1e-9, "Non-deterministic illustrated path"
        u, w = np.unravel_index(q[n].argmax(), (K1, K2))
    return np.array(result)


@dataclass
class Outcome:
    cost: np.ndarray
    parts: np.ndarray
    normal: np.ndarray
    mean: np.ndarray
    paths: object
    gain: float


def evaluate(spec, folder):
    g = Game(spec.p, spec.elasticity, spec.h1, spec.target, spec.min_release)
    z = sio.loadmat(Path(folder) / (spec.policy + ".mat"))
    x = z["x"].toarray()
    rho = z["rho"].toarray().reshape((N, K1, K2), order="F")
    active = g.F.any(2)
    assert x.min() >= 0 and rho.min() >= 0
    np.testing.assert_allclose(x.sum(1), 1, atol=1e-10, rtol=0)
    np.testing.assert_allclose(rho.sum(2)[active], 1, atol=1e-10, rtol=0)
    assert not np.any((rho > 0) & active[:, :, None] & ~g.F)
    if spec.game == NASH:
        assert np.all(rho == rho[:, :1, :])
    q = x[:, :, None] * rho
    gain = 0.0
    if spec.game != PLANNER:
        _, g1, g2 = g.gains(x, rho, spec.game == LEADER)
        gain = max(g1, g2) * 1e6  # convert USD million to USD
        assert gain < 0.01, (spec.name, gain)
    V = g.costs(q)  # restore the original transition matrix after policy iteration
    if spec.game == PLANNER:
        g.check_planner(V)
    parts = g.parts(q)
    costs = V[START] / 1000
    np.testing.assert_allclose(parts.reshape(2, 3).sum(1), costs, atol=1e-9, rtol=0)
    mean = limiting_stocks(g.T)
    normal = limiting_stocks(g.T[: N // 2, : N // 2] / (1 - g.p))
    illustrated = spec.name.startswith(("p10_case", "p20_case"))
    paths = np.array([trajectory(q, s) for s in (False, True)]) if illustrated else None
    return Outcome(costs, parts, normal, mean, paths, gain)
