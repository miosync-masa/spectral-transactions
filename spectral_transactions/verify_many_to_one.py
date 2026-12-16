"""Exact many-to-one AE recovery. Run python3 -B verify_many_to_one.py.
Python >=3.10, NumPy. No external data or symbolic package.
Root-of-unity counts and graph inverses use integers. Tests of the optional
quadratic matrix pencils use complex128 and do not prove genericity.
"""
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, product
from math import comb, lcm, prod, isqrt
from functools import lru_cache
import numpy as np


def check(ok, *detail):
    if not ok:
        raise AssertionError(detail)


def graph(n, m):
    labels = [sum(1 << t for t in p) for p in combinations(range(n), m)]
    h, d = n - 2*m, comb(n-m, m)
    check(h > 0)
    # Check the entire contraction from the old p to the new z by
    # independent integer matrix multiplication, without assuming p=z.
    a = [Fraction((-1)**i*comb(h+i-1, i), d*comb(m, i)) for i in range(m+1)]
    den = lcm(*(c.denominator for c in a))
    vals = [int(c*den) for c in a]
    M = np.array([[int(x & y == 0) for y in labels] for x in labels], dtype=object)
    V = np.array([[vals[(x & y).bit_count()] for y in labels] for x in labels],
                 dtype=object)
    check(np.array_equal(V @ M, den*np.eye(len(M), dtype=object)))
    adj = [[j for j, v in enumerate(row) if v] for row in M]
    check(all(len(g) == d for g in adj))
    return adj, V.astype(float)/den


def divpoly(a, b):
    a = list(a)
    check(b[-1] == 1)
    q = [0]*max(0, len(a)+1-len(b))
    for k in reversed(range(len(q))):
        q[k] = a[k+len(b)-1]
        for i, v in enumerate(b):
            a[k+i] -= v*q[k]
    return q, a[:len(b)-1]


@lru_cache(None)
def phi(n):
    f = [-1] + [0]*(n-1) + [1]
    for k in range(1, n):
        if n % k == 0:
            f, r = divpoly(f, phi(k))
            check(not any(r))
    return tuple(f)


def grid(dims):
    return product(*(range(a) for a in dims))


def code(j, widths):
    out = []
    for w in widths:
        out.append(j % w)
        j //= w
    check(j == 0)
    return tuple(out)


def decode(v, widths):
    out = 0
    for x, w in reversed(list(zip(v, widths))):
        out = out*w+x
    return out


def dot(v, w):
    return sum(a*b for a, b in zip(v, w))


def add(v, w, sign=1):
    return tuple(a+sign*b for a, b in zip(v, w))


def polynomial(t, weights):
    a, tail = t[0], t[1:]
    return a**3 + a*sum(c*x*x for c, x in zip(weights, tail))


def gradient(t, weights):
    a, tail = t[0], t[1:]
    return (3*a*a+sum(c*x*x for c, x in zip(weights, tail)),) + tuple(
        2*a*c*x for c, x in zip(weights, tail))


def parameters(n, m, H, T, weights):
    L, N, d = 2**(n+1), comb(n, m), comb(n-m, m)
    V = prod(H)
    K = 1 + dot((3,)+weights, tuple((h-1)**2 for h in H))
    capacity = tuple(w+h-1 for w, h in zip((K,)+T, H))
    J = min(N//(d*K), prod(T)//d)
    check(len(H) == len(T)+1 == len(weights)+1 and min(weights) > 0)
    check(prod(capacity) <= L and L % V == 0 and J > 0 and K > 1)
    return L, N, d, V, K, J, capacity


def block(n, m, H, T, weights):
    L, N, d, V, K, J, capacity = parameters(n, m, H, T, weights)
    adj, _ = graph(n, m)
    M = lcm(K, d)
    # Characters are formal powers of a primitive M-th root. Each
    # coefficient below carries the common denominator K*d.
    primitive = phi(M)
    check(sum(len(u) for u in adj) == N*d)
    zsig = set()
    tests = 0
    # Different label batches with equal length differ only by the x names
    # and local orders of their d neighbours. Wire blocks just relabel i,e.
    for size in sorted({J, N % J}-{0}):
        tags = {}
        for x, rho, a in grid((size, d, K)):
            z = (x*d+rho)*K+a
            check(z < N)
            tau = (a,)+code(x*d+rho, T)
            tags[z] = x, rho, tau, gradient(tau, weights)
        check(len(tags) == size*d*K)
        # Build C from u,v alone. It does not receive x, rho or a.
        def central(u, v):
            w = add(u, v, -1)
            guess = decode(w[1:], T) % (size*d)
            return (*divmod(guess, d), polynomial(w, weights))
        for i, e in product(grid(H), repeat=2):
            delta = add(i, e, -1)
            freq = dot((3,)+weights, tuple(v*v for v in delta))
            zsig.add(freq)
            rows = []
            for z, (x, rho, tau, g) in tags.items():
                u = add(i, tau)
                check(all(0 <= s < t for s, t in zip(u, capacity)))
                # A, E and C phases computed separately.
                pa = -polynomial(tau, weights)-dot(g, i)
                pe = dot(g, e)
                x2, rho2, pc = central(u, e)
                phase = pa + pe + pc
                a = tau[0]
                t0 = (0,)+tau[1:]
                residual = (polynomial(add(t0, delta), weights)
                            -polynomial(t0, weights)-dot(gradient(t0, weights), delta))
                check(phase == a*freq+residual)
                rows.append((x, x2, rho, rho2, phase))
            # BC and CD use the same j, preserved on B and D. Check
            # every residue since the Fourier vectors use j modulo d.
            for j in range(d):
                observed = defaultdict(lambda: [0]*M)
                off = defaultdict(lambda: [0]*M)
                for x, x2, rho, rho2, phase in rows:
                    for s, r in grid((d, d)):
                        key = x, adj[x][s], x2, adj[x2][r]
                        f = ((rho+j)*s-(rho2+j)*r)*(M//d)
                        observed[key][(phase*(M//K)+f) % M] += 1
                        off[key][f % M] += 1
                if i == e:
                    for x in range(size):
                        for y in adj[x]:
                            observed[x, y, x, y][0] -= d*K
                for key, counts in observed.items():
                    check(not any(divpoly(counts, primitive)[1]), (n, i, e, key, counts))
                    tests += 1
                # With phases removed the wrong AE outputs have norm^2
                # size*d, after normalization, even if B,C still interfere.
                if i != e:
                    norm = [0]*M
                    for counts in off.values():
                        nz = [(s, val) for s, val in enumerate(counts) if val]
                        for s, val in nz:
                            for r, other in nz:
                                norm[(s-r) % M] += val*other
                    norm[0] -= size*d*(K*d)**2
                    check(not any(divpoly(norm, primitive)[1]))
    check(zsig == set(range(K)))
    branches = ((N+J-1)//J)*(L//V)
    print(f"n={n} m={m} N={N} d={d} L={L} K={K} V={V} J={J} "
          f"k={branches} z/x={K*d} energy={Fraction(V,K)} "
          f"phase_off_squared_relative_error={V-1} coefficients={tests}")


def rectangles(n, m, H, T, weights):
    L, N, d, V, K, _, capacity = parameters(n, m, H, T, weights)
    adj, _ = graph(n, m)
    edges = {(x, y) for x, ns in enumerate(adj) for y in ns}
    labels = [sum(1 << a for a in p) for p in combinations(range(n), m)]
    def rect(mask):
        X = [x for x, word in enumerate(labels) if word & mask == word]
        Y = [y for y, word in enumerate(labels) if word & mask == 0]
        return [(x, y) for y in Y for x in X]  # h = a + |X| b
    rs = [rect(sum(1 << s for s in p)) for p in combinations(range(n), n//2)]
    R = comb(n//2, m)
    S = R*comb(n-n//2, m)
    J = min(N//K, prod(T))//S
    # In these two fixtures there is exactly one rectangle per branch.
    check(J == 1 and all(len(r) == S for r in rs))
    left = set(edges)
    counts = defaultdict(int)
    selected = []
    rr = [set(r) for r in rs]
    while left:
        pos = max(range(len(rs)), key=lambda a: len(rr[a] & left))
        check(bool(rr[pos] & left))
        selected.append(rs[pos])
        for e in rs[pos]:
            counts[e] += 1
        left -= rr[pos]
    check(set(counts) == edges)
    # Exact product Fourier block times the AE filter. A and B are
    # evaluated separately. All j residues are equivalent by the common
    # change of phase exp(2 pi i j (out-centre)/S).
    M = lcm(S, K)
    primitive = phi(M)
    for i, e in product(grid(H), repeat=2):
        phases = []
        for rho, a in grid((S, K)):
            tag = (a,)+code(rho, T)
            u = add(tag, i)
            check(all(0 <= s < t for s, t in zip(u, capacity)))
            w = add(u, e, -1)
            rho2 = decode(w[1:], T) % S
            g = gradient(tag, weights)
            p = -polynomial(tag, weights)-dot(g,i)+dot(g,e)+polynomial(w, weights)
            phases.append((rho, rho2, p))
        for out, centre in grid((S, S)):
            counts_phase = [0]*M
            for rho, rho2, p in phases:
                phase_a = rho*(out % R)
                phase_b = rho*R*(out // R)
                phase_c = -rho2*centre
                counts_phase[((phase_a+phase_b+phase_c)*(M//S)+p*(M//K)) % M] += 1
            if out == centre and i == e:
                counts_phase[0] -= S*K
            check(not any(divpoly(counts_phase, primitive)[1]))
    # The centre's diagonal weights are independent of the phase sum.
    aggregate = defaultdict(Fraction)
    for r in selected:
        for edge in r:
            aggregate[edge] += Fraction(1, counts[edge])
    check(aggregate == dict.fromkeys(edges, Fraction(1)))
    print(f"rectangles n={n} m={m} size={R}x{S//R} cover={len(selected)} "
          f"multiplicity_max={max(counts.values())} edges={len(aggregate)} "
          f"k={len(selected)*(L//V)} z/edge/rectangle={K*S}")


def scaling():
    # Conservative explicit asymptotic choices. No search for optimal widths.
    for n in (256, 1024, 4096, 16384):
        b = isqrt(n)
        h, r = 2**b, b+3
        D = (n+1-5*b)//(b+1)
        m = 15*n//32
        H = (h,)*(D+1)+(2,)*r
        T = (h,)*D+(1,)*r
        weights = (1,)*D+tuple(2**i for i in range(r))
        L, N, d, V, K, J, capacity = parameters(n, m, H, T, weights)
        check(2**r >= 3*(2*h-3))
        k = ((N+J-1)//J)*(L//V)
        print(f"n={n} D={D} ceil_log2(k/d)={((k-1)//d).bit_length()} "
              f"AC_capacity_ok={prod(capacity)<=L}")


def incidence_minors():
    # Exhaustive charts over a small alphabet, independently of the pencils.
    total = 0
    for d in range(3, 7):
        for r in range(1, d-1):
            labels = np.arange(1, d+1)
            lo = labels[:r]
            hi = labels[r:, None]
            for X in product(list(grid((2,)*r))[1:], repeat=d-r):
                X = np.array(X)
                Y = (hi-lo)*X
                gain = np.linalg.matrix_rank(np.c_[Y, hi*Y])
                A = np.vstack([np.eye(r), X])
                D = labels[:, None]
                check(np.linalg.matrix_rank(np.c_[A, D*A, D**2*A]) == r+gain)
                check(gain >= 2 and gain*d <= (gain-1)*(2*d))
                total += 1
    print("incidence charts", total)


def pencil_test():
    n, m = 7, 3
    adj, _ = graph(n, m)
    N, L, d = len(adj), 2**(n+1), len(adj[0])
    rng = np.random.default_rng(80341)

    def rand(shape):
        return (rng.normal(size=shape)+1j*rng.normal(size=shape))/(2*L)**0.5

    def family(rotation):
        P = [np.eye(L)+0.07*rand((L, L)), 0.19*rand((L, L)), 0.17*rand((L, L))]
        vals = np.exp(2j*np.pi*np.arange(N)/N)
        F = np.ones((N, L), complex)
        if rotation:
            for z in range(24):
                tau = (z%6,)+code(z//6, (2, 2))
                g = gradient(tau, (1, 1))
                for j in range(L):
                    F[z,j] = np.exp(2j*np.pi*dot(g, code(j%8, (2, 2, 2)))/6)
        W = [F[z,:,None]*np.linalg.inv(P[0]+t*P[1]+t**2*P[2])
             for z, t in enumerate(vals)]
        return P, vals, F, W

    D, alpha, F, W = family(False)
    E, beta, G, Y = family(True)
    # C acts on the two halves of the maximally entangled vectors.
    # Contract a superposition of outer products; test the nine terms explicitly.
    err = 0.
    vectors = [(rand(L), rand(L)) for _ in range(2)]
    for z, neigh in enumerate(adj):
        for p in neigh:
            total = np.zeros((L, L), complex)
            goal = sum(np.outer(F[p]*v, G[z]*w) for v, w in vectors)
            for v, w in vectors:
                left = [alpha[p]**a*(W[p]@(D[a]@v)) for a in range(3)]
                right = [beta[z]**b*(Y[z]@(E[b]@w)) for b in range(3)]
                for l, r in product(left, right):
                    total += np.outer(l, r)
            err = max(err, np.linalg.norm(total-goal)/np.linalg.norm(goal))
    check(err < 1e-11)
    # Check the rank at a deliberately chosen exceptional direction,
    # not just at generic random unit vectors. Use rows, not adjoints.
    worst = d
    for maps in (W, Y):
        for neigh in adj:
            row = rand(L)
            check(np.linalg.matrix_rank(np.stack([row@maps[z] for z in neigh])) == d)
        ids = adj[0]
        a, b = (maps[z] for z in ids[:2])
        _, eig = np.linalg.eig(np.linalg.solve(b.T, a.T))
        row = eig[:,0]
        sv = np.linalg.svd(np.stack([row@maps[z] for z in ids]), compute_uv=False)
        check(sv[-1] < 1e-9 and sv[-2] > 1e-7, sv)
        worst = min(worst, int(np.sum(sv > 1e-7)))
    print(f"pencils complex128: edges={N*d} max_relative_error={err:.3g} "
          f"selected_eigenrow_rank={worst} d={d}")


if __name__ == "__main__":
    block(5, 2, (1, 2, 2), (3, 1), (1, 1))
    block(7, 3, (2, 2, 2), (2, 2), (1, 1))
    block(9, 4, (2, 2, 2), (5, 4), (1, 1))
    rectangles(8, 3, (1, 2, 2), (4, 4), (1, 1))
    rectangles(10, 4, (2, 2, 2), (5, 5), (1, 1))
    scaling()
    incidence_minors()
    pencil_test()
    print("PASS")
