"""Check the finite steps in SGTT Proposition 4 over C. Python 3.11+, standard library.
Run with python3 verify_proposition4.py (without -O). No spectral oracle is used.
Liu, https://hexagonmath.org/pdf/2611.00994v2, Lemma 3.1 and Theorem 3.2.
Tomar, https://hexagonmath.org/pdf/2612.00226v4, Proposition 3.2.
"""
from collections import Counter
from decimal import Decimal, localcontext
from itertools import product
from math import comb, factorial, isqrt


def type_of(word):
    return tuple(word.count(i) for i in range(3))


def cycle(w):
    return w[1:] + w[:1]


def check_blocks(n):
    # Each word gives the recipient of each excitation. Distinct words give
    # distinct basis triples, so Counter equality checks coefficients as well.
    groups = {}
    for word in product(range(3), repeat=n):
        groups.setdefault(type_of(word), []).append(word)
    assert len(groups) == comb(n+2, 2)
    assert sum(map(len, groups.values())) == 3**n
    for w, words in groups.items():
        rotations = {tuple((i-1) % 3 for i in x) for x in words}
        assert rotations == set(groups[cycle(w)])
        a, b, c = w
        assert len(words) == factorial(n)//(factorial(a)*factorial(b)*factorial(c))
        assert all(sum(v) == n for v in zip(w, cycle(w), cycle(cycle(w))))
    if n > 4:
        print("types only", n, len(groups))
        return
    projected = Counter()
    total = 0
    for word in product(range(3), repeat=3*n):
        if type_of(word) != (n, n, n):
            continue
        total += 1
        w = type_of(word[:n])
        if (type_of(word[n:2*n]) == cycle(w)
                and type_of(word[2*n:]) == cycle(cycle(w))):
            projected[word] += 1
    expected = Counter(a+b+c for w in groups for a in groups[w]
                       for b in groups[cycle(w)] for c in groups[cycle(cycle(w))])
    assert projected == expected and max(projected.values()) == 1
    assert total == comb(3*n, n)*comb(2*n, n)
    print("full support", n, "balanced", total, "selected", len(projected))


def check_uncrossing():
    # Shared sites 0,1. A term is indexed by (Laurent degree, u site, v site).
    # None means absent, a pair denotes two excitations of the same kind.
    for left, right in product(range(1, 6), repeat=2):
        A = {0, 1} | set(range(2, 2+left))
        B = {0, 1} | set(range(2+left, 2+left+right))
        eps = {0: 1, 1: -1}
        out = Counter()
        for x, y in product(A, B):
            if x == y:
                out[0, x, x] += 1  # local xy -> uv
                continue
            if y in eps:
                out[0, x, y] += 1
            else:
                out[2, tuple(sorted((x, y))), None] += 1
            if x in eps:
                if y in eps:
                    out[-2, None, tuple(sorted((x, y)))] += eps[x]
                else:
                    out[0, y, x] += eps[x]
        assert all(k[0] >= 0 or v == 0 for k, v in out.items())
        assert {k: v for k, v in out.items() if k[0] == 0} == {
            (0, a, s): 1 if a in A else eps[s] for s in eps for a in A | B}
    print("Liu Eq. (4): 25 overlaps checked")


def check_crossing():
    # Rows are displayed in decimal, but all decisions use exact integers.
    assert 3*15**2 < 4*13**2 and 4*32**2 < 3*37**2
    with localcontext() as ctx:
        ctx.prec = 75
        u = Decimal(2)/Decimal(3).sqrt()
        print("n D_n star threshold log2(star/threshold)")
        for n in range(1, 8):
            D = comb(3*n, n)
            assert D == factorial(3*n)//(factorial(2*n)*factorial(n))
            U = (Decimal(D).ln()*u).exp()
            K = (Decimal(27)/4)**n
            margin = (U/K).ln()/Decimal(2).ln()
            assert (D**37*4**(32*n) < 27**(32*n)) == (n <= 6)
            assert (D**15*4**(13*n) > 27**(13*n)) == (n == 7)
            print(n, D, f"{U:.9f}", K, f"{margin:+.10f}")
    first = next(n for n in range(1, 171) if 32**n > 27**n*comb(n+2, 2)**3)
    assert first == 170
    print("First sufficient index from Liu's unrefined bound:", first)


def power_ceiling(r):
    # Least integer at least 2^(32 + r/64).
    target = 1 << (32*64+r)
    lo, hi = 0, 1 << 33
    while lo+1 < hi:
        mid = (lo+hi)//2
        if mid**64 >= target:
            hi = mid
        else:
            lo = mid
    assert (hi-1)**64 < target <= hi**64
    return hi


def check_witness(n, grid):
    # Suppose F(B_n) <= (27/4)^n. Each sector has F <= (27/4)^(n/3).
    # Also bound each sector using a star with center at (i,j,k)/grid
    # in barycentric coordinates. The side length is 2/3. All steps round UP.
    assert n % 3 == 0
    L, M = 1024, 65536
    ranks = [(comb(n, a)**L-1).bit_length() for a in range(n+1)]

    def distance(j, k):
        # ceil(M * distance from vertex opposite the j,k pair)
        num = 4*M*M*(j*j+j*k+k*k)
        return isqrt(num-1)//(3*grid)+1 if num else 0

    points = [(distance(j, k), distance(i, k), distance(i, j))
              for i in range(grid+1) for j in range(grid-i+1) for k in [grid-i-j]]
    A = [power_ceiling(r) for r in range(64)]
    denom = (1 << 32)*4**(n//3)
    cap = 27**(n//3)*(1 << 32)
    total = count = 0
    for a in range(n+1):
        for b in range(n-a+1):
            c = n-a-b
            log_bound = min(u*ranks[a]+v*ranks[b]+w*ranks[c] for u, v, w in points)
            p = (64*log_bound + L*M-1)//(L*M)
            star = (A[p % 64] << (p//64))*4**(n//3)
            total += min(star, cap)
            count += 1
    target = (1 << n)*denom
    assert count == comb(n+2, 2)
    assert total*100 < 99*target
    print(f"n={n}, grid={grid}, centers={len(points)}, types={count}")
    print(f"Sum / 2^n <= {total}/{target} < 0.99")
    print("Contradiction to F(W)=2 and F(W)^n <= sum of sector values.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions by running without -O")
    for size in range(1, 8):
        check_blocks(size)
    check_uncrossing()
    check_crossing()
    check_witness(141, 6)
    check_witness(141, 12)
