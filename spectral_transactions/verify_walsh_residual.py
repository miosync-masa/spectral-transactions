"""Check full-input five-site Walsh filtering and the grouped leakage estimates.

Run with Python 3 and numpy. Integer and Fraction checks cover the entire
operator on each tested input, using the independent BD identity factor.
The random complex tests of the projection inequalities are only diagnostics.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations
from math import comb, log2, lcm
import numpy as np


def require(test, detail):
    if not test:
        raise ArithmeticError(detail)


def words(n, m):
    return [sum(1 << i for i in s) for s in combinations(range(n), m)]


def sign(a, b):
    return (-1) ** ((a & b).bit_count())


def filters(n, ell):
    # Multiply the local operators explicitly in the Walsh group algebra.
    a = {0: F(1)}
    yield a
    for r in range(ell, 0, -1):
        b = defaultdict(F)
        for j, val in a.items():
            b[j] += val * (1 - F(n, 4*r))
            for i in range(n):
                b[j ^ (1 << i)] += val / (4*r)
        a = {j: v for j, v in b.items() if v}
        require(max(j.bit_count() for j in a) <= ell-r+1, "degree")
        yield a


def ap_set(size):
    # Greedy finite test only. For the asymptotic bound use a Behrend sphere.
    chosen = []
    used = set()
    for a in range(size):
        if all(2*b-a not in used for b in chosen):
            chosen.append(a)
            used.add(a)
    require(all(x+y != 2*z or x == y == z
                for x in chosen for y in chosen for z in chosen), "AP")
    return chosen


def finite(n, m):
    ell = n-2*m
    H = 2**n
    L = 2*H
    X = words(n, m)
    edges = [(p, z) for p in X for z in X if not p & z]
    d = comb(n-m, m)
    require(len(edges) == len(X)*d, "edge count")
    stages = list(filters(n, ell))
    # Evaluate every expanded Walsh polynomial on the whole binary cube,
    # including points not hit by the decoder. Check the order of elimination.
    table = []
    for a in stages:
        table.append([sum(v*sign(j, u) for j, v in a.items()) for u in range(H)])
    for u in range(H):
        if u.bit_count() % 2 or u.bit_count() > 2*ell:
            continue
        h = u.bit_count()//2
        w = F(1)
        for l, r in enumerate(range(ell, 0, -1), start=1):
            old = w
            w *= 1-F(h, r)
            require(table[l][u] == w and 0 <= w <= old, (r, u))
            require((w-old) == -F(h, r)*(old-int(not h)), "error update")
        require(w == int(h == 0), "last step")
    S = ap_set(H)
    hist = Counter()
    blocks = 0
    n_target = len(edges)*L
    # All i-blocks of equal length are literal translates on both output
    # wires. Contract each length once and count its multiplicity exactly.
    sizes = Counter(min(L-start, len(S)) for start in range(0, L, len(S)))
    for size, copies in sizes.items():
        V = S[:size]
        blocks += copies
        K = max(V)
        # Program at C, independent of input words. BC=CD=j is external.
        C = defaultdict(list)
        for x, y in edges:
            for w in V:
                u, e = x+w, H-1-y+K-w
                require(0 <= min(u, e) <= max(u, e) < L, "C port")
                C[u, e].append((x, y))
        for p, z in edges:
            out = Counter()
            seen = set()
            # AC port u and CE port e determine the two local output indices.
            for i, s in enumerate(V):
                for l, a in enumerate(V):
                    u, e = p+s, H-1-z+K-a
                    require(0 <= min(u, e) <= max(u, e) < L, "AE ports")
                    for x, y in C[u, e]:
                        key = (x, y, i, l)
                        require(key not in seen, "coincident route")
                        seen.add(key)
                        u0 = p ^ z ^ x ^ y
                        require(u0.bit_count() % 2 == 0, "distance")
                        h = u0.bit_count()//2
                        hist[h] += copies
                        if n <= 6:
                            # Independent local contraction at A, B, C.
                            for s_id, a0 in enumerate(stages):
                                val = sum(c*sign(mask, p)*sign(mask, z)*sign(mask, x ^ y)
                                          for mask, c in a0.items())
                                require(val == table[s_id][u0], "local signs")
                        if table[-1][u0]:
                            out[key] += table[-1][u0]
            require(out == Counter({(p,z,i,i): 1 for i in range(len(V))}),
                    ("target", p, z))
    require(hist[0] == n_target and hist[1] > 0, "nontrivial error")
    # Each input z is visible at B. All distinct paths inside a branch
    # have different basis coordinates. The BD factor L cancels in energy.
    E = F(sum(hist.values()), n_target)*sum(c*c for c in stages[-1].values())
    k = blocks*len(stages[-1])
    require(k >= d and comb(n, ell) <= len(stages[-1]), "rank")
    kE = k*E
    if ell*2 <= n:
        t = F(ell, n)
        g = float(t)+(1-float(t))*entropy(float(t)/(2*(1-float(t))))
        require(log2(float(kE)) >= log2(d)-n*g-1.e-12, "R31")
    losses = [sum(hist[h]*v[(1 << (2*h))-1]**2
                  for h in range(1, ell+1)) for v in table]
    require(all(a >= b for a, b in zip(losses, losses[1:])) and not losses[-1], "loss")
    print(f"n={n} m={m} d={d} blocks={blocks} frequencies={[len(v) for v in stages]}"
          f" layer_counts/BD={dict(sorted(hist.items()))} squared_leak/BD={list(map(str,losses))}"
          f" target={n_target*L} k={k} E={E} kE={kE}")


def entropy(x):
    return -x*log2(x)-(1-x)*log2(1-x) if 0 < x < 1 else 0.


def complex_test(seed):
    # Axes: A=(x,i), D=j, B=(y,j'), C=g, E=i'.  Test arbitrary subsets
    # of the target, not only the uniform vector. No real-only transpose.
    rng = np.random.default_rng(seed)
    n, m, L = 4, 1, 2
    N, d = comb(n, m), comb(n-m, m)
    edges = [(x,y) for x in range(N) for y in range(N) if x != y]
    U, V, G = N*L*L, N*L, len(edges)

    def rand(*shape):
        return rng.normal(size=shape)+1j*rng.normal(size=shape)

    def basis(dim, rank):
        mat = rand(dim, rank)
        if seed % 3 == 0:
            mat = mat * np.geomspace(50, 0.02, dim)[:,None]
        return np.linalg.qr(mat)[0]

    def sq(a):
        return float(np.vdot(a, a).real)

    def check(a, b, msg):
        require(a <= b+1.e-8*max(1., b), (seed, msg, a, b))

    A = basis(N*L, d*L)
    AD = np.kron(A, np.eye(L)) @ basis(d*L*L, L*L)
    B = basis(V, L)
    P = AD @ AD.conj().T
    Q = B @ B.conj().T
    s = np.diag(A @ A.conj().T).real.reshape(N, L).mean(axis=1)
    a = np.diag(P).real.reshape(N, L, L).mean(axis=(1,2))
    b = np.diag(Q).real.reshape(N, L).mean(axis=1)
    M0 = L*L*sum(min(a[x], s[x]*b[y]) for x,y in edges)
    Y = np.einsum("ap,bq,pqgi->abgi", AD, B, rand(L*L,L,G,L), optimize=True)
    T = np.zeros((U,V,G,L), dtype=complex)
    heavy = np.zeros_like(T)
    R = np.zeros_like(T)
    for g,(x,y) in enumerate(edges):
        for i in range(L):
            for j in range(L):
                u, v = (x*L+i)*L+j, y*L+j
                T[u,v,g,i] = 1
                if min(P[u,u].real, Q[v,v].real) > .5:
                    heavy[u,v,g,i] = 1
                elif rng.random() < .8:
                    R[u,v,g,i] = rng.choice([1,1j,-1,-1j])
    D = Y*T
    O = Y-D
    Z = np.einsum("ap,bq,pqgi->abgi", P,Q,R, optimize=True)
    check(sq(Z), M0, "product projection")
    check(sq(heavy), 4*M0, "heavy count")
    check(sq(D*(T-heavy)), 4*sq(O), "light norm")
    check(abs(np.vdot(Z, D*heavy))**2, sq(heavy)*sq(O), "heavy leakage")
    check(abs(np.vdot(R,Y))**2, (5**.5+2)**2*M0*sq(O), "light overlap")
    return sq(heavy), abs(np.vdot(Z, D*heavy))


def ranks_and_energy():
    # Take k=1 as a diagnostic of the lower bound, not as a feasible recovery.
    for a in (8, 16, 32, 64, 128):
        t = 2.**-a
        # Stable evaluation for very small t.
        from math import log1p, log
        def h(x):
            return -x*log2(x)-(1-x)*log1p(-x)/log(2)
        c = (1+t)*h(2*t/(1+t))/2
        def rate(s):
            return (c-s*h(t/(2*s))-(1-s)*h(t/(2*(1-s))))/(a*t)
        print(f"t=2^-{a} normalized c-g, sigma=3t {rate(3*t):.8f}, "
              f"sigma=sqrt(t) {rate(t**.5):.8f}")


def fwht(x):
    v = x.copy()
    b = 1
    while b < len(v):
        rows = v.reshape((-1, 2*b))
        left = rows[:, :b].copy()
        rows[:, :b] += rows[:, b:]
        rows[:, b:] = left - rows[:, b:]
        b *= 2
    return v


def rank_lower_mod_prime(rows, prime=1000003):
    # Rank over F_p is a certified lower bound for rational rank.
    a = rows.copy() % prime
    r = 0
    for j in range(a.shape[1]):
        nz = np.flatnonzero(a[r:,j])
        if not len(nz):
            continue
        q = nz[0]+r
        a[[r,q]] = a[[q,r]]
        pivot = (a[r]*pow(int(a[r,j]), -1, prime)) % prime
        a[r+1:] = (a[r+1:] - a[r+1:,j:j+1]*pivot) % prime
        r += 1
    return r


def local(n, m):
    # A and D keep p, E ignores z, B applies the entire Walsh convolution.
    X = words(n, m)
    N, d, ell, L = len(X), comb(n-m, m), n-2*m, 2**(n+1)
    I = np.eye(N, dtype=np.int64)
    jmat = np.array([[(y&z).bit_count() for z in X] for y in X])
    M = (jmat == 0).astype(np.int64)
    shells = [(jmat == j).astype(np.int64) for j in range(m+1)]
    rmat = m-jmat
    coeff = []
    # Solve the triangular system without the closed form.
    for j in range(m+1):
        H = shells[j] @ M
        expected = np.array([comb(r,j)*comb(m+ell-r,m-j)
                             for r in range(m+1)])
        require(np.array_equal(H,expected[rmat]), "intersection numbers")
        t0 = sum(c*comb(j,a)*comb(m+ell-j,m-a) for a,c in enumerate(coeff))
        v = (F(int(j == 0))-t0)/comb(m+ell-j,m-j)
        require(v == F((-1)**j*comb(ell+j-1,j), d*comb(m,j)) and abs(v)<1,
                ("inverse", n,m,j))
        coeff.append(v)
    den = lcm(*(c.denominator for c in coeff))
    # H diag(H f) H / 2^n with zero extension, tested on every basis vector.
    idx = np.array(X)
    bits = np.array([i.bit_count() for i in range(2**n)])
    old = None
    profile = []
    for stage in range(m+1):
        values = [int(c*den) if j <= stage else den for j,c in enumerate(coeff)]
        kernel = sum(v*(bits == 2*(m-j)) for j,v in enumerate(values))
        require(den*2**(3*n) < 2**62, "FWHT overflow")
        spectrum = fwht(kernel.astype(np.int64))
        Z = sum(v*shells[j] for j,v in enumerate(values))
        for j,z in enumerate(X):
            f = np.zeros(2**n,dtype=np.int64)
            f[z] = 1
            act = fwht(fwht(f)*spectrum)[idx]
            require(np.array_equal(act, 2**n * Z[:,j]), "Walsh")
        R = Z @ M - den*I
        require(np.all(R >= 0) and np.array_equal(R > 0,rmat > stage), "support")
        if old is not None:
            require(np.all(old >= R), "reactivated")
        old = R
        profile.append(int(np.count_nonzero(R)))
    # Designated BD block. Balanced ternary realizes every required offset.
    V = [0]
    w0 = 1
    while max(V)<N-1:
        V += [s+w0 for s in V]
        w0 *= 3
    K = max(V)
    require(N+K <= L and len(set(V)) == len(V), "ports")
    diff = {s-a:(s,a) for s in V for a in V}
    require(set(range(1-N,N)) <= diff.keys(), "differences")
    require(all((u+v)%2 or (u+v)//2 not in set(V) or u==v for u in V for v in V), "AP2")
    # For w=p, y!=p, the displayed off-target output row has j_D offset a
    # and j_B offset s. Its coefficients over z are M[p,z]*Z[y,z].
    rows = []
    for p in range(N):
        for y in range(N):
            if p == y:
                continue
            s,a = diff[p-y]
            require(y+s == p+a and s!=a, "witness")
            rows.append(M[p]*Z[y])
    rows = np.array(rows)
    rank = rank_lower_mod_prime(rows)
    require(not np.any(rows.sum(axis=1)) and rank == N-1, "rank certificate")
    # On the designated block, enumerate actual C flags and B,D ports.
    # The neighbor number, and the AE identity, give independent factors.
    if n <= 7:
        C = defaultdict(list)
        for w in range(N):
            for a in V:
                C[w+a,w+K-a].append(w)
        gamma = [np.flatnonzero(M[p]) for p in range(N)]
        require(all(len(row) == d for row in gamma), "neighbor indexing")
        seen, hits = set(), 0
        for p in range(N):
            for y in range(N):
                val = int(sum(M[p,z]*Z[y,z] for z in gamma[p]))
                for s in V:
                    for a in V:
                        for w in C[y+s,p+K-a]:
                            key = (w,y,s,a)
                            require(key not in seen, "duplicated output before using A")
                            seen.add(key)
                            if p == y:
                                require(w == p and s == a and val == den, "decoder")
                                hits += 1
                            else:
                                require(val == 0 and (w != y or s != a), "leak")
        require(hits == N*len(V), "lost hit")
    # Count the legal C routes per (p,y) over all blocks. Columns are (w,a).
    # For fixed output, w, y, s_B, s_D determine a and p. There are no
    # coherent duplicates for the same z within or between branches.
    other = ap_set(2**n)
    sizes = Counter(min(L-start, len(other)) for start in range(len(V),L,len(other)))
    routes = np.zeros((N,N),dtype=np.int64)
    for S, mult in [(V,1)]+[(other[:s],r) for s,r in sizes.items()]:
        require(N+max(S)<=L, "extra port")
        aa = np.tile(S,N)
        ww = np.repeat(np.arange(N),len(S))
        idx0 = np.arange(N)[:,None]
        bports = np.isin(ww+aa-idx0,S).astype(np.int64)
        dports = np.isin(idx0-ww+aa,S).astype(np.int64)
        routes += mult*(dports @ bports.T)
    require(np.all(np.diag(routes)==L) and np.all(routes>0), "full routes")
    masses = routes * (M @ (Z*Z).T)
    E = F(int(masses.sum()),N*L*den*den)
    leak = F(int(masses.sum()-np.trace(masses)),N*L*den*den)
    k = d*(1+sum(sizes.values()))
    t = ell/n
    g = t+(1-t)*entropy(t/(2*(1-t)))
    require(E-leak == F(1,d) and log2(float(k*E))>=log2(d)-n*g-1.e-12,"energy")
    print(f"local n={n} m={m} N={N} d={d} off_pairs={profile} leakage_rank={rank} "
          f"k={k} E={E} post_sum_off_energy={leak} kE={k*E}")


if __name__ == "__main__":
    for pair in [(4,1),(5,2),(6,2),(7,2),(8,3),(9,3)]:
        finite(*pair)
        local(*pair)
    tests = [complex_test(s) for s in range(96)]
    nonempty = sum(h>0 for h,_ in tests)
    nonzero = sum(v>1.e-12 for _,v in tests)
    require(nonzero>0, "vacuous test")
    print(f"complex projection tests={len(tests)}, heavy={nonempty}, nonzero cross={nonzero}")
    ranks_and_energy()
    print("PASS")
