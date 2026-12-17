"""Numerical stress tests for PC-90227; not a checker for the infinite problem."""

from fractions import Fraction
from math import log2
import numpy as np

rng = np.random.default_rng(90227)
identity = np.eye
kron = np.kron


def adj(x):
    return x.conj().T


def random_matrix(n, m):
    return rng.normal(size=(n, m)) + 1j * rng.normal(size=(n, m))


def state(n, k):
    x = random_matrix(n, k)
    g = x @ adj(x)
    return g / np.trace(g)


def near(x, y):
    assert np.max(np.abs(x - y)) < 4e-8


def power(x, z):
    s, u = np.linalg.eigh(x)
    assert min(s) > -1e-10
    p = s > 1e-12
    return (u[:, p] * s[p] ** z) @ adj(u[:, p])


def entropy(x):
    s = np.linalg.eigvalsh(x)
    assert min(s) > -1e-9
    s = s[s > 1e-12]
    return -s @ np.log2(s)


def dist(x, y):
    return np.abs(np.linalg.eigvalsh(x - y)).sum() / 2


def drop(x, dims, i):
    d = list(dims)
    d.pop(i)
    return np.trace(x.reshape(dims + dims), axis1=i, axis2=i + len(dims)).reshape(
        np.prod(d), -1
    )


def blocksum(mats):
    return np.einsum("kij,kl->kilj", np.array(mats), identity(len(mats))).reshape(
        len(mats) * len(mats[0]), -1
    )


def rank(x):
    return np.linalg.matrix_rank(x, tol=1e-9)


def cont(a, t):
    return 2 * t * log2(a) + (1 + t) * log2(1 + t) - (t * log2(t) if t else 0)


def cmi(x, a, b, d):
    return (
        entropy(drop(x, [a, b, d], 1))
        + entropy(drop(x, [a, b, d], 0))
        - entropy(drop(x, [a * b, d], 0))
        - entropy(x)
    )


def check_walk(a, b, d, k):
    w = state(a * b * d, k)
    ab = drop(w, [a * b, d], 1)
    t = drop(w, [a, b, d], 1)
    sig = drop(t, [a, d], 0)
    sm = power(sig, -0.5)
    q = power(t, 0.5).reshape(a, d, a, d)
    cs = [q[:, :, j, :].reshape(a * d, d) @ sm for j in range(a)]
    near(sum(adj(c) @ c for c in cs), identity(d))

    def chan(x):
        return sum(c @ x @ adj(c) for c in cs)

    near(chan(sig), t)
    weight, u = np.linalg.eigh(sig)
    ens = [p * np.outer(v, v.conj()) for p, v in zip(weight, u.T)]
    base = cmi(w, a, b, d)
    inc = 0
    for step in (1, 2, 3):
        joint = [chan(x) for x in ens]
        marg = [drop(y, [a, d], 0) for y in joint]
        near(sum(joint), t)
        near(sum(marg), sig)
        delta = (
            entropy(t)
            - entropy(sig)
            - sum(entropy(y) - entropy(x) for y, x in zip(joint, marg))
        )
        gain = sum(entropy(y) - entropy(x) for x, y in zip(ens, marg))
        assert -1e-8 <= delta <= gain + 1e-8
        inc += gain

        def strip(z):
            return sum(
                np.trace(
                    power(y, 1 - z)
                    @ kron(identity(a), power(x, z) @ power(sig, -z))
                    @ power(t, z)
                )
                for x, y in zip(marg, joint)
            )

        near(strip(0), 1)
        h = 1e-5
        near((strip(h) - strip(-h)) / (2 * h), -delta * np.log(2))
        best = max((abs(strip(0.5 + 1j * v)), v) for v in np.linspace(-1, 1, 25))
        assert best[0] ** 2 >= 2 ** (-delta) - 1e-8
        z = 0.5 + 1j * best[1]
        ops = [power(x, z) @ power(sig, -z) for x in marg]
        near(sum(adj(x) @ x for x in ops), identity(d))
        assert max(rank(x) for x in ops) <= a ** (2 * step)
        out = [
            kron(identity(a * b), x) @ w @ kron(identity(a * b), adj(x)) for x in ops
        ]
        near(drop(sum(out), [a * b, d], 1), ab)
        dif = sum(dist(drop(y, [a, b, d], 1), s) for y, s in zip(out, joint))
        assert dif <= np.sqrt(max(0, 1 - best[0] ** 2)) + 1e-7
        assert sum(cmi(x, a, b, d) for x in out) <= base + cont(a, dif) - delta + 1e-7
        # Check entropy cancellation on an explicit flagged state (E before J).
        if step == 1 and d <= 4:
            flagged = sum(kron(y, np.diag(identity(d)[i])) for i, y in enumerate(out))
            near(cmi(flagged, a, b, d * d), sum(cmi(y, a, b, d) for y in out))
        if step == 1 and d > 4:
            # Reversing order of the two noncommuting factors loses trace preservation.
            bad = [sm @ power(x, 0.5) for x in marg]
            assert np.linalg.norm(sum(adj(x) @ x for x in bad) - identity(d)) > 1e-4
        ens = marg
    near(inc, sum(entropy(y) for y in ens) - entropy(sig))


def orbit():
    for d in (5, 8, 19, 73):
        x = np.roll(identity(d), 1, axis=0)
        z = np.diag(np.exp(2j * np.pi * np.arange(d) / d))
        v = np.diag(identity(d)[0])
        for k in range(1, 10):
            v = v / 2 + sum(u @ v @ adj(u) for u in (x, z, adj(x), adj(z))) / 8
            near(np.trace(v), 1)
            assert rank(v) == min(d, 2 * k + 1)
            assert entropy(v) <= log2(2 * k + 1) + 1e-9


def support_test(d):
    x = np.roll(identity(d), 1, axis=0).astype(complex)
    z = np.diag(np.exp(2j * np.pi * np.arange(d) / d))
    us = [x, 1j * x @ z, z] if d == 2 else [x, z, adj(x), adj(z)]
    m = len(us)
    superop = sum(kron(u.conj(), u) for u in us) / m
    near(superop, adj(superop))
    eye = identity(d).ravel()
    lam = np.linalg.norm(superop - np.outer(eye, eye) / d, ord=2)
    assert lam < 0.6
    # Direct purification versus the two compression isometries
    psi = np.zeros((2 * m, d, m * d), complex)
    for j, u in enumerate(us):
        psi[2 * j : 2 * j + 2, :, j * d : j * d + d] = np.stack([u, identity(d)])
    psi /= np.sqrt(2 * m * d)
    pure = np.outer(psi.ravel(), psi.ravel().conj())
    p = blocksum([np.block([[identity(d), u], [adj(u), identity(d)]]) / 2 for u in us])
    w = np.vstack(
        [
            kron(identity(m)[:, j, None], y)
            for j, u in enumerate(us)
            for y in (u.T, identity(d))
        ]
    ) / np.sqrt(2 * m)
    q = w @ adj(w)
    near(adj(w) @ w, identity(d))
    near(drop(pure, [2 * m, d, m * d], 2), p / (m * d))
    near(drop(pure, [2 * m, d, m * d], 1), q / d)
    if d == 2:
        bad = np.vstack(
            [
                kron(identity(m)[:, j, None], y)
                for j, u in enumerate(us)
                for y in (u, identity(d))
            ]
        ) / np.sqrt(2 * m)
        assert np.linalg.norm(q - bad @ adj(bad)) > 0.5
    near(drop(p, [2 * m, d], 1), identity(2 * m) * d / 2)
    # Compute both the direct support measurement and the block trace bound.
    count = 0
    for left, proj, size in [(True, p, d), (False, q, m * d)]:
        for r in range(1, d):
            cap = 1 - (1 - lam) * (1 - r / d) / 2
            for _ in range(5):
                v = np.linalg.qr(random_matrix(size, size))[0]
                ks = [
                    np.linalg.qr(random_matrix(size, min(r, size - j)))[0]
                    @ adj(v[:, j : j + r])
                    for j in range(0, size, r)
                ]
                near(sum(adj(k) @ k for k in ks), identity(size))
                total = 0
                for k in ks:
                    direct = np.linalg.norm(
                        proj @ kron(identity(2 * m), k) @ proj
                    ) ** 2 / rank(proj)
                    if left:
                        rhs = sum(
                            np.linalg.norm((k + adj(u) @ k @ u) / 2) ** 2 for u in us
                        ) / (m * d)
                    else:
                        blocks = [
                            k[j * d : j * d + d, j * d : j * d + d] for j in range(m)
                        ]
                        rhs = (
                            np.linalg.norm(
                                sum(h + u.conj() @ h @ u.T for h, u in zip(blocks, us))
                                / (2 * m)
                            )
                            ** 2
                            / d
                        )
                    near(direct, rhs)
                    assert direct <= cap * np.linalg.norm(k) ** 2 / size + 1e-9
                    total += direct
                assert total <= cap + 1e-9
                count += 1
            # The unrestricted identity channel cannot satisfy the low-rank cap.
            near(proj @ proj, proj)
            assert cap < 1
    return count


def flags():
    # Coordinates (trace, Bloch vector) inside a fixed rank-two support.
    # Four pure projectors and a duplicate convex center state as fifth flag.
    q = Fraction
    cols = [(1, 1, 0, 0), (1, 0, 1, 0), (1, 0, 0, 1), (1, -1, 0, 0)]
    center = tuple(q(sum(v), 4) for v in zip(*cols))
    cols.append(center)
    costs = (4, 3, 2, 3, 5)

    def avg(p):
        return tuple(sum(u * v for u, v in zip(p, col)) for col in [*zip(*cols), costs])

    before = [q(1, 5)] * 5
    after = [q(1, 4)] * 4 + [q(0)]
    assert avg(before)[:4] == avg(after)[:4] and avg(after)[4] < avg(before)[4]
    assert np.linalg.matrix_rank(np.array(cols[:4])) == 4
    assert avg([q(1, 3)] * 3 + [q(0)] * 2)[:4] != avg(before)[:4]
    # Geometric remainder of the entropy polynomial, exact rational tests.
    for x in (q(0), q(1, 1000), q(1, 7), q(1, 2), q(99, 100), q(1)):
        for m in (1, 3, 8, 32):
            extra = sum(x * (1 - x) ** j / j for j in range(m + 1, 4 * m + 1))
            assert 0 <= extra <= (1 - x) ** (m + 1) / (m + 1)
    return 24


if __name__ == "__main__":
    cases = [
        (2, 2, 3, 1),
        (2, 3, 8, 4),
        (3, 2, 4, 24),
        (2, 2, 5, 2),
        (3, 2, 7, 6),
        (2, 3, 4, 2),
    ]
    for p in cases:
        check_walk(*p)
    print("Channel steps, strip derivatives, flagged CMI checks:", 3 * len(cases))
    orbit()
    print("Shift-clock orbit checks:", 36)
    print(
        "Direct and complementary support tests:", sum(support_test(d) for d in (2, 3))
    )
    print("Flag reduction passed; rational series checks:", flags())
    print(
        "Controls: order, transpose, unrestricted Kraus rank, naive flag deletion rejected."
    )
